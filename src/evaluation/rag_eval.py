"""Đánh giá Hallucination, Citation Precision/Recall và RAGAS (kèm xuất log Regression JSONL)."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import tempfile
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig, load_config
from src.evaluation.logger import RegressionJSONLLogger
from src.evaluation.retrieval_eval import target_matches_haystack
from src.generation.citation_verifier import (
    compute_grounding_support,
    is_abstention_answer,
    strip_inline_citations,
)
from src.generation.llm_client import AsyncLLMClientProtocol, OpenAICompatibleAsyncLLMClient
from src.generation.router import (
    AdaptiveQAResponse,
    ExtractiveReaderProtocol,
    resolve_default_extractive_reader,
)
from src.generation.smart_router import (
    CascadeQAResponse,
    CascadeSmartRouter,
    RouterMode,
    resolve_default_async_llm_client,
)
from src.generation.span_grounder import SpanGrounder
from src.ingestion.docling_parser import DoclingDocumentParser
from src.ingestion.parent_child_chunker import ParentChildChunker, SQLiteParentDocstore
from src.ingestion.text_norm import (
    WordSegmenter,
    create_word_segmenter,
    normalize_nfc,
    tokenize_for_bm25,
)
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import (
    BGEReranker,
    Combo1HybridRetriever,
    ExpandedParentResult,
    MockLexicalReranker,
    RerankerProtocol,
)
from src.retrieval.qdrant_store import (
    BGEEmbedder,
    ChildVectorStoreProtocol,
    DenseEmbedderProtocol,
    InMemoryQdrantChildStore,
    MockDenseEmbedder,
    QdrantChildStore,
)


class RAGEvalCase(BaseModel):
    """Một ca kiểm thử đánh giá toàn hệ thống Verifiable & Adaptive QA."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = ""
    expected_section_tags: list[str] = Field(default_factory=list)
    is_unanswerable: bool = False

    @model_validator(mode="after")
    def enforce_nfc(self) -> RAGEvalCase:
        self.question = normalize_nfc(self.question)
        self.reference_answer = normalize_nfc(self.reference_answer)
        self.expected_section_tags = [normalize_nfc(tag) for tag in self.expected_section_tags]
        return self


class RAGSampleMetrics(BaseModel):
    """Chỉ số định lượng chi tiết cho từng câu hỏi trong lần đánh giá."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    question_type: str | None = None
    route: str
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    citation_recall: float = Field(ge=0.0, le=1.0)
    hallucination_flag: bool
    abstention_correct: bool


class RAGEvalSummary(BaseModel):
    """Tổng hợp chất lượng Verifiable RAG, Hallucination và phân bố Smart Router."""

    model_config = ConfigDict(extra="forbid")

    num_samples: int = Field(ge=1)
    mean_faithfulness: float = Field(ge=0.0, le=1.0)
    mean_answer_relevancy: float = Field(ge=0.0, le=1.0)
    mean_context_precision: float = Field(ge=0.0, le=1.0)
    mean_citation_precision: float = Field(ge=0.0, le=1.0)
    mean_citation_recall: float = Field(ge=0.0, le=1.0)
    hallucination_rate: float = Field(ge=0.0, le=1.0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)
    route_counts: dict[str, int]
    samples: list[RAGSampleMetrics]
    log_path: str | None = None


def compute_citation_precision_recall(
    cited_ids: Sequence[int],
    relevant_citation_ids: Sequence[int],
) -> tuple[float, float]:
    """Tính Citation Precision & Recall trên tập chỉ số nguồn `[1]`, `[2]`, ..."""
    cited_set = set(cited_ids)
    rel_set = set(relevant_citation_ids)
    if not cited_set and not rel_set:
        return 1.0, 1.0
    if not cited_set:
        return 0.0, 0.0
    if not rel_set:
        return 0.0, 1.0
    hits = len(cited_set & rel_set)
    return round(hits / len(cited_set), 6), round(hits / len(rel_set), 6)


def compute_answer_relevancy_score(
    question: str,
    answer: str,
    *,
    segmenter: WordSegmenter,
    abstention_message: str,
) -> float:
    """Đo mức độ liên quan giữa câu trả lời và câu hỏi (offline deterministic proxy cho RAGAS)."""
    if is_abstention_answer(answer, abstention_message):
        return 0.0
    clean_ans = strip_inline_citations(normalize_nfc(answer))
    q_tokens = {
        t
        for t in tokenize_for_bm25(question, segmenter, lowercase=True, strip_punctuation=True)
        if len(t) >= 3 or t.isdigit()
    }
    a_tokens = set(tokenize_for_bm25(clean_ans, segmenter, lowercase=True, strip_punctuation=True))
    if not q_tokens or not a_tokens:
        return 0.0
    return round(len(q_tokens & a_tokens) / len(q_tokens), 6)


def _parent_matches_tags(section_path: str, dieu: str | None, expected_tags: Sequence[str]) -> bool:
    haystack = f"{section_path} {dieu or ''}"
    return any(target_matches_haystack(tag, haystack) for tag in expected_tags)


def evaluate_rag_responses(
    cases: Sequence[RAGEvalCase],
    responses: Sequence[AdaptiveQAResponse],
    cfg: AppConfig,
    *,
    segmenter: WordSegmenter | None = None,
    log_dir: Path | None = None,
    run_id: str | None = None,
    milestone: str = "milestone_4_verifiable_rag",
) -> RAGEvalSummary:
    """Đánh giá Hallucination / Faithfulness / Citation và xuất log Regression JSONL đầy đủ."""
    if not cases:
        raise ValueError("Danh sách cases đánh giá RAG không được rỗng.")
    if len(cases) != len(responses):
        raise ValueError("Số lượng cases và responses phải bằng nhau.")

    active_seg = segmenter or create_word_segmenter(cfg.base.nlp, project_root=cfg.project_root)
    abstention_msg = cfg.generation.generator.abstention_message
    faith_threshold = cfg.generation.evaluation.hallucination_faithfulness_threshold

    sample_metrics: list[RAGSampleMetrics] = []
    route_counter: Counter[str] = Counter()
    log_records = []

    effective_run_id = run_id or f"rag_eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    cfg_hash = cfg.config_hash()

    for case, resp in zip(cases, responses, strict=True):
        route_counter[resp.route] += 1
        abstained = resp.is_abstained or is_abstention_answer(resp.answer, abstention_msg)
        abstention_correct = abstained == case.is_unanswerable

        # Tính context_precision và danh sách chỉ số ngữ cảnh [i] khớp mục mong đợi
        relevant_indices: list[int] = []
        if case.expected_section_tags:
            for idx, parent in enumerate(resp.retrieved_parents, start=1):
                if _parent_matches_tags(
                    parent.metadata.section_path,
                    parent.metadata.dieu,
                    case.expected_section_tags,
                ):
                    relevant_indices.append(idx)

        if case.is_unanswerable:
            context_precision = 1.0
        elif not resp.retrieved_parents or not case.expected_section_tags:
            context_precision = 0.0
        else:
            precisions = [
                sum(1 for r in relevant_indices if r <= pos) / pos for pos in relevant_indices
            ]
            context_precision = (
                round(sum(precisions) / len(relevant_indices), 6) if precisions else 0.0
            )

        # Tính faithfulness và phát hiện Hallucination
        if abstained:
            faithfulness = 1.0
            hallucination_flag = False
            answer_relevancy = 1.0 if case.is_unanswerable else 0.0
            cit_p, cit_r = (1.0, 1.0) if case.is_unanswerable else (0.0, 0.0)
        else:
            cited_ids = [c.citation_id for c in resp.citations]
            cited_texts = [
                resp.retrieved_parents[cid - 1].text
                for cid in cited_ids
                if 1 <= cid <= len(resp.retrieved_parents)
            ]
            support_texts = cited_texts if cited_texts else [p.text for p in resp.retrieved_parents]
            faithfulness, unsupported_nums = compute_grounding_support(
                resp.answer,
                support_texts,
                segmenter=active_seg,
            )
            has_invalid_cit = bool(resp.verification and resp.verification.invalid_ids)
            hallucination_flag = (
                case.is_unanswerable
                or bool(unsupported_nums)
                or has_invalid_cit
                or (faithfulness < faith_threshold)
            )
            answer_relevancy = compute_answer_relevancy_score(
                case.question,
                resp.answer,
                segmenter=active_seg,
                abstention_message=abstention_msg,
            )
            if case.expected_section_tags:
                cit_p, cit_r = compute_citation_precision_recall(cited_ids, relevant_indices)
            else:
                cit_p = 1.0 if cited_ids and not has_invalid_cit else 0.0
                cit_r = 1.0 if cited_ids else 0.0

        sm = RAGSampleMetrics(
            sample_id=case.sample_id,
            route=resp.route,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_precision=context_precision,
            citation_precision=cit_p,
            citation_recall=cit_r,
            hallucination_flag=hallucination_flag,
            abstention_correct=abstention_correct,
        )
        sample_metrics.append(sm)

        log_records.append(
            resp.to_eval_log_record(
                run_id=effective_run_id,
                milestone=milestone,
                config_hash=cfg_hash,
                sample_id=case.sample_id,
                metrics={
                    "faithfulness": sm.faithfulness,
                    "answer_relevancy": sm.answer_relevancy,
                    "context_precision": sm.context_precision,
                    "citation_precision": sm.citation_precision,
                    "citation_recall": sm.citation_recall,
                    "hallucination_flag": sm.hallucination_flag,
                    "abstention_correct": sm.abstention_correct,
                    "routing_reason": resp.routing_reason,
                },
            )
        )

    saved_log_path: str | None = None
    if log_dir is not None:
        logger = RegressionJSONLLogger(log_dir, effective_run_id)
        saved_log_path = str(logger.log_many(log_records).resolve())

    n = len(sample_metrics)
    return RAGEvalSummary(
        num_samples=n,
        mean_faithfulness=round(sum(s.faithfulness for s in sample_metrics) / n, 6),
        mean_answer_relevancy=round(sum(s.answer_relevancy for s in sample_metrics) / n, 6),
        mean_context_precision=round(sum(s.context_precision for s in sample_metrics) / n, 6),
        mean_citation_precision=round(sum(s.citation_precision for s in sample_metrics) / n, 6),
        mean_citation_recall=round(sum(s.citation_recall for s in sample_metrics) / n, 6),
        hallucination_rate=round(sum(1 for s in sample_metrics if s.hallucination_flag) / n, 6),
        abstention_accuracy=round(sum(1 for s in sample_metrics if s.abstention_correct) / n, 6),
        route_counts=dict(route_counter),
        samples=sample_metrics,
        log_path=saved_log_path,
    )


def evaluate_with_ragas(
    cases: Sequence[RAGEvalCase | Combo1RAGEvalCase],
    responses: Sequence[AdaptiveQAResponse | CascadeQAResponse],
    cfg: AppConfig,
) -> dict[str, Any]:
    """Đánh giá nâng cao bằng thư viện RAGAS (chỉ chạy trên Colab hoặc sau khi cài nhóm [eval])."""
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Thư viện `ragas` chưa được cài đặt trong môi trường cục bộ. Hãy chạy đánh giá RAGAS "
            "trên Google Colab hoặc hỏi xác nhận trước khi cài `uv sync --extra eval`."
        ) from exc

    metric_registry = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    selected_metrics = [
        metric_registry[name]
        for name in cfg.generation.evaluation.ragas_metrics
        if name in metric_registry
    ]
    if not selected_metrics:
        raise ValueError("configs/generation.yaml không chứa tên metric RAGAS hợp lệ.")

    rows = []
    for case, resp in zip(cases, responses, strict=True):
        if isinstance(resp, CascadeQAResponse):
            contexts = [p.text for p in resp.parents]
        else:
            contexts = [p.text for p in resp.retrieved_parents]
        rows.append(
            {
                "question": case.question,
                "answer": resp.answer,
                "contexts": contexts,
                "ground_truth": case.reference_answer,
            }
        )
    result = ragas_evaluate(Dataset.from_list(rows), metrics=selected_metrics)
    return dict(result)


class Combo1RAGEvalCase(BaseModel):
    """Mẫu đánh giá chuẩn Combo 1 cho Cascade Smart Router và Error Analysis."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = ""
    expected_targets: list[str] = Field(default_factory=list)
    is_unanswerable: bool = False
    question_type: str | None = None

    @model_validator(mode="after")
    def enforce_nfc(self) -> Combo1RAGEvalCase:
        self.question = normalize_nfc(self.question)
        self.reference_answer = normalize_nfc(self.reference_answer)
        self.expected_targets = [normalize_nfc(t) for t in self.expected_targets]
        return self


class LatencyPercentiles(BaseModel):
    """Phân vị độ trễ tổng thể (mean, P50, P95 theo mili-giây)."""

    model_config = ConfigDict(extra="forbid")

    mean_ms: float = Field(ge=0.0)
    p50_ms: float = Field(ge=0.0)
    p95_ms: float = Field(ge=0.0)


class RouteDistribution(BaseModel):
    """Phân bố số lượng và tỷ lệ định tuyến giữa `extractive`, `rag` và `abstain`."""

    model_config = ConfigDict(extra="forbid")

    counts: dict[str, int]
    ratios: dict[str, float]


class Combo1RAGEvalSample(BaseModel):
    """Kết quả chấm chi tiết từng câu hỏi kèm nhãn phân loại lỗi cho Error Analysis."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    question_type: str | None = None
    route: str
    routing_reason: str
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    abstention_correct: bool
    hallucination_flag: bool
    latency_ms: float = Field(ge=0.0)
    error_categories: list[str] = Field(default_factory=list)


class Combo1RAGEvalReport(BaseModel):
    """Báo cáo đánh giá RAG Combo 1 đầy đủ (RAGAS 4 chỉ số + Abstention + P50/P95 + JSONL)."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    config_hash: str
    num_samples: int = Field(ge=1)
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    hallucination_rate: float = Field(ge=0.0, le=1.0)
    routing: RouteDistribution
    latency: LatencyPercentiles
    samples: list[Combo1RAGEvalSample]
    jsonl_log_path: str | None = None


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Tính phân vị tuyến tính (P50, P95, ...) chuẩn xác trên danh sách số thực."""
    if not values:
        return 0.0
    if not (0.0 <= percentile <= 100.0):
        raise ValueError("percentile phải nằm trong đoạn [0, 100].")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (percentile / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 3)


def _combo1_parent_matches_targets(
    parent: ExpandedParentResult,
    expected_targets: Sequence[str],
) -> bool:
    if parent.parent_id in expected_targets:
        return True
    haystack = f"{parent.hierarchy_path} {parent.doc_id}"
    return any(target_matches_haystack(tag, haystack) for tag in expected_targets)


def compute_context_recall_score(
    reference_answer: str,
    parents: Sequence[ExpandedParentResult],
    expected_targets: Sequence[str],
    *,
    segmenter: WordSegmenter,
    is_unanswerable: bool = False,
) -> float:
    """Tính Context Recall kết hợp độ phủ mục chuẩn và độ phủ từ khóa đáp án tham chiếu."""
    if is_unanswerable:
        return 1.0
    if not parents:
        return 0.0

    target_recall: float | None = None
    if expected_targets:
        matched_targets = {
            tag
            for tag in expected_targets
            if any(_combo1_parent_matches_targets(p, [tag]) for p in parents)
        }
        target_recall = len(matched_targets) / len(set(expected_targets))

    ref_recall: float | None = None
    if reference_answer.strip():
        ref_tokens = {
            t
            for t in tokenize_for_bm25(
                reference_answer, segmenter, lowercase=True, strip_punctuation=True
            )
            if len(t) >= 2 or t.isdigit()
        }
        if ref_tokens:
            ctx_tokens = set(
                tokenize_for_bm25(
                    "\n".join(p.text for p in parents),
                    segmenter,
                    lowercase=True,
                    strip_punctuation=True,
                )
            )
            ref_recall = len(ref_tokens & ctx_tokens) / len(ref_tokens)

    if target_recall is not None and ref_recall is not None:
        return round(0.5 * target_recall + 0.5 * ref_recall, 6)
    if target_recall is not None:
        return round(target_recall, 6)
    if ref_recall is not None:
        return round(ref_recall, 6)
    return 0.0


def evaluate_combo1_rag(
    cases: Sequence[Combo1RAGEvalCase],
    responses: Sequence[CascadeQAResponse],
    cfg: AppConfig,
    *,
    segmenter: WordSegmenter | None = None,
    output_dir: Path | None = None,
    run_id: str | None = None,
    milestone: str = "milestone_4_combo1_rag",
    use_ragas: bool = False,
) -> Combo1RAGEvalReport:
    """Chấm toàn diện RAGAS 4 chỉ số, Abstention, Citation Precision, tỷ lệ route và P50/P95."""
    if not cases:
        raise ValueError("Danh sách cases đánh giá không được rỗng.")
    if len(cases) != len(responses):
        raise ValueError("Số lượng cases và responses phải bằng nhau.")

    active_seg = segmenter or create_word_segmenter(cfg.base.nlp, project_root=cfg.project_root)
    abstention_msg = cfg.generation.generator.abstention_message
    faith_thr = cfg.generation.evaluation.hallucination_faithfulness_threshold
    effective_run_id = run_id or f"rag_combo1_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    cfg_hash = cfg.config_hash()

    route_counts: dict[str, int] = {"extractive": 0, "rag": 0, "abstain": 0}
    sample_results: list[Combo1RAGEvalSample] = []
    latencies: list[float] = []
    log_records = []

    for case, resp in zip(cases, responses, strict=True):
        route_counts[resp.route] = route_counts.get(resp.route, 0) + 1
        latencies.append(resp.latency_ms.total_ms)

        abstained = resp.is_abstained or is_abstention_answer(resp.answer, abstention_msg)
        abstention_correct = abstained == case.is_unanswerable
        errors: list[str] = []

        relevant_indices = [
            idx
            for idx, p in enumerate(resp.parents, start=1)
            if case.expected_targets and _combo1_parent_matches_targets(p, case.expected_targets)
        ]

        if case.is_unanswerable:
            ctx_precision = 1.0
        elif not resp.parents or not case.expected_targets:
            ctx_precision = 0.0
        else:
            precs = [sum(1 for r in relevant_indices if r <= pos) / pos for pos in relevant_indices]
            ctx_precision = round(sum(precs) / len(relevant_indices), 6) if precs else 0.0

        ctx_recall = compute_context_recall_score(
            case.reference_answer,
            resp.parents,
            case.expected_targets,
            segmenter=active_seg,
            is_unanswerable=case.is_unanswerable,
        )
        if not case.is_unanswerable and ctx_recall < 0.5:
            errors.append("missed_context")

        if abstained:
            faith = 1.0
            hallucination = False
            relevancy = 1.0 if case.is_unanswerable else 0.0
            cit_precision = 1.0 if case.is_unanswerable else 0.0
            if not case.is_unanswerable:
                errors.append("false_abstention")
        else:
            cited_ids = [c.citation_id for c in resp.citations]
            cited_texts = [
                resp.parents[cid - 1].text for cid in cited_ids if 1 <= cid <= len(resp.parents)
            ]
            support_texts = cited_texts if cited_texts else [p.text for p in resp.parents]
            faith, unsupported_nums = compute_grounding_support(
                resp.answer,
                support_texts,
                segmenter=active_seg,
            )
            has_invalid_cit = bool(resp.grounding and resp.grounding.invalid_citation_ids)

            if case.is_unanswerable:
                errors.append("missed_abstention")
            if has_invalid_cit:
                errors.append("invalid_citation")
            if unsupported_nums:
                errors.append("unsupported_number")
            if faith < faith_thr:
                errors.append("low_faithfulness")

            hallucination = (
                case.is_unanswerable
                or has_invalid_cit
                or bool(unsupported_nums)
                or faith < faith_thr
            )
            relevancy = compute_answer_relevancy_score(
                case.question,
                resp.answer,
                segmenter=active_seg,
                abstention_message=abstention_msg,
            )
            if case.expected_targets:
                cit_precision, _ = compute_citation_precision_recall(cited_ids, relevant_indices)
            else:
                cit_precision = 1.0 if cited_ids and not has_invalid_cit else 0.0

        sample = Combo1RAGEvalSample(
            sample_id=case.sample_id,
            question_type=case.question_type,
            route=resp.route,
            routing_reason=resp.routing_reason,
            faithfulness=faith,
            answer_relevancy=relevancy,
            context_precision=ctx_precision,
            context_recall=ctx_recall,
            citation_precision=cit_precision,
            abstention_correct=abstention_correct,
            hallucination_flag=hallucination,
            latency_ms=resp.latency_ms.total_ms,
            error_categories=errors,
        )
        sample_results.append(sample)

        log_records.append(
            resp.to_eval_log_record(
                run_id=effective_run_id,
                milestone=milestone,
                config_hash=cfg_hash,
                sample_id=case.sample_id,
                metrics={
                    "cascade_route": resp.route,
                    "routing_reason": resp.routing_reason,
                    "question_type": case.question_type or "",
                    "faithfulness": faith,
                    "answer_relevancy": relevancy,
                    "context_precision": ctx_precision,
                    "context_recall": ctx_recall,
                    "citation_precision": cit_precision,
                    "abstention_correct": abstention_correct,
                    "hallucination_flag": hallucination,
                    "error_categories": ",".join(errors),
                },
            )
        )

    n = len(sample_results)
    agg_faith = round(sum(s.faithfulness for s in sample_results) / n, 6)
    agg_rel = round(sum(s.answer_relevancy for s in sample_results) / n, 6)
    agg_cprec = round(sum(s.context_precision for s in sample_results) / n, 6)
    agg_crec = round(sum(s.context_recall for s in sample_results) / n, 6)

    if use_ragas:
        ragas_scores = evaluate_with_ragas(cases, responses, cfg)
        agg_faith = round(float(ragas_scores.get("faithfulness", agg_faith)), 6)
        agg_rel = round(float(ragas_scores.get("answer_relevancy", agg_rel)), 6)
        agg_cprec = round(float(ragas_scores.get("context_precision", agg_cprec)), 6)
        agg_crec = round(float(ragas_scores.get("context_recall", agg_crec)), 6)

    target_dir = output_dir or cfg.resolve_path(cfg.generation.evaluation.eval_log_dir)
    logger = RegressionJSONLLogger(target_dir, effective_run_id)
    saved_jsonl = str(logger.log_many(log_records).resolve())

    ratios = {k: round(v / n, 6) for k, v in route_counts.items()}
    latency_stats = LatencyPercentiles(
        mean_ms=round(sum(latencies) / n, 3),
        p50_ms=compute_percentile(latencies, 50.0),
        p95_ms=compute_percentile(latencies, 95.0),
    )

    return Combo1RAGEvalReport(
        run_id=effective_run_id,
        config_hash=cfg_hash,
        num_samples=n,
        faithfulness=agg_faith,
        answer_relevancy=agg_rel,
        context_precision=agg_cprec,
        context_recall=agg_crec,
        abstention_accuracy=round(sum(1 for s in sample_results if s.abstention_correct) / n, 6),
        citation_precision=round(sum(s.citation_precision for s in sample_results) / n, 6),
        hallucination_rate=round(sum(1 for s in sample_results if s.hallucination_flag) / n, 6),
        routing=RouteDistribution(counts=route_counts, ratios=ratios),
        latency=latency_stats,
        samples=sample_results,
        jsonl_log_path=saved_jsonl,
    )


TINY_RAG_EVAL_CASES: tuple[Combo1RAGEvalCase, ...] = (
    Combo1RAGEvalCase(
        sample_id="tiny_rag_01",
        question=(
            "Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần "
            "là bao nhiêu ngày làm việc?"
        ),
        reference_answer="7 ngày làm việc",
        expected_targets=["Điều 3"],
        is_unanswerable=False,
        question_type="factoid",
    ),
    Combo1RAGEvalCase(
        sample_id="tiny_rag_02",
        question=(
            "Thời gian tối đa để hoàn thành chương trình đào tạo đại học chuẩn 4 năm "
            "là bao nhiêu năm học?"
        ),
        reference_answer="8 năm học",
        expected_targets=["Điều 1"],
        is_unanswerable=False,
        question_type="factoid",
    ),
    Combo1RAGEvalCase(
        sample_id="tiny_rag_03",
        question="So sánh điều kiện và mức hưởng giữa học bổng loại Xuất sắc và loại Giỏi?",
        reference_answer=(
            "Xuất sắc từ 3,60 trở lên mức 120% học phí; Giỏi từ 3,20 đến dưới 3,60 mức 110% học phí"
        ),
        expected_targets=["Điều 5"],
        is_unanswerable=False,
        question_type="multi-hop",
    ),
    Combo1RAGEvalCase(
        sample_id="tiny_rag_04",
        question="Hãy tổng hợp và so sánh điểm chữ A, B+ và B trong bảng quy đổi thang điểm 4?",
        reference_answer="Điểm A là 4,0; B+ là 3,5; B là 3,0",
        expected_targets=["Điều 4"],
        is_unanswerable=False,
        question_type="multi-hop",
    ),
    Combo1RAGEvalCase(
        sample_id="tiny_rag_05",
        question="Thủ đô của nước Pháp là thành phố nào?",
        reference_answer="",
        expected_targets=[],
        is_unanswerable=True,
        question_type="unanswerable",
    ),
)


def format_combo1_rag_report_markdown(report: Combo1RAGEvalReport) -> str:
    """Xuất báo cáo đánh giá Milestone 4 dạng bảng Markdown kèm phân bố Router và Error Analysis."""
    lines = [
        f"## Báo cáo Đánh giá Verifiable RAG Combo 1 (`{report.run_id}`)",
        "",
        f"- **Số mẫu đánh giá**: `{report.num_samples}`",
        f"- **Config Hash**: `{report.config_hash[:16]}...`",
        "",
        "### 1. Chỉ số Chất lượng, Hallucination & Độ trễ",
        "",
        "| Chỉ số | Giá trị |",
        "| :--- | ---: |",
        f"| Faithfulness | {report.faithfulness:.4f} |",
        f"| Answer Relevancy | {report.answer_relevancy:.4f} |",
        f"| Context Precision | {report.context_precision:.4f} |",
        f"| Context Recall | {report.context_recall:.4f} |",
        f"| Abstention Accuracy | {report.abstention_accuracy:.4f} |",
        f"| Citation Precision | {report.citation_precision:.4f} |",
        f"| Hallucination Rate | {report.hallucination_rate:.4f} |",
        f"| Latency Mean (ms) | {report.latency.mean_ms:.3f} |",
        f"| Latency P50 (ms) | {report.latency.p50_ms:.3f} |",
        f"| Latency P95 (ms) | {report.latency.p95_ms:.3f} |",
        "",
        "### 2. Phân bố Định tuyến Cascade Smart Router",
        "",
        "| Nhánh | Số lượng | Tỷ lệ |",
        "| :--- | ---: | ---: |",
    ]
    for route_name in ("extractive", "rag", "abstain"):
        cnt = report.routing.counts.get(route_name, 0)
        ratio = report.routing.ratios.get(route_name, 0.0) * 100.0
        lines.append(f"| `{route_name}` | {cnt} | {ratio:.1f}% |")

    err_counter: Counter[str] = Counter()
    for sample in report.samples:
        err_counter.update(sample.error_categories)

    lines.extend(["", "### 3. Phân loại Lỗi (Error Analysis)", ""])
    if not err_counter:
        lines.append("Không ghi nhận lỗi ảo giác, trích dẫn ma hay bỏ sót ngữ cảnh.")
    else:
        lines.extend(["| Loại lỗi | Số mẫu |", "| :--- | ---: |"])
        for err_name, err_cnt in err_counter.most_common():
            lines.append(f"| `{err_name}` | {err_cnt} |")

    by_type: dict[str, list[Combo1RAGEvalSample]] = {}
    for sample in report.samples:
        if sample.question_type:
            by_type.setdefault(sample.question_type, []).append(sample)
    if by_type:
        lines.extend(
            [
                "",
                "### 4. Phân rã Chất lượng theo Loại câu hỏi "
                "(`factoid` / `multi-hop` / `unanswerable`)",
                "",
                "| Loại câu hỏi | Số mẫu | Faithfulness | Context Recall | Abstention Acc | "
                "Hallucination | Phân bố Route (E/R/A) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        ordered_types = [t for t in ("factoid", "multi-hop", "unanswerable") if t in by_type] + [
            t for t in sorted(by_type) if t not in {"factoid", "multi-hop", "unanswerable"}
        ]
        for qtype in ordered_types:
            group = by_type[qtype]
            m = len(group)
            avg_f = sum(s.faithfulness for s in group) / m
            avg_cr = sum(s.context_recall for s in group) / m
            avg_abs = sum(1 for s in group if s.abstention_correct) / m
            avg_hal = sum(1 for s in group if s.hallucination_flag) / m
            c_e = sum(1 for s in group if s.route == "extractive")
            c_r = sum(1 for s in group if s.route == "rag")
            c_a = sum(1 for s in group if s.route == "abstain")
            lines.append(
                f"| `{qtype}` | {m} | {avg_f:.4f} | {avg_cr:.4f} | "
                f"{avg_abs:.4f} | {avg_hal:.4f} | {c_e}/{c_r}/{c_a} |"
            )

    if report.jsonl_log_path:
        lines.extend(["", f"- **JSONL Error Analysis Log**: `{report.jsonl_log_path}`"])
    return "\n".join(lines) + "\n"


async def _run_router_batch(
    router: CascadeSmartRouter,
    cases: Sequence[Combo1RAGEvalCase],
    *,
    mode: RouterMode = "auto_router",
) -> list[CascadeQAResponse]:
    responses: list[CascadeQAResponse] = []
    try:
        for case in cases:
            responses.append(await router.aanswer(case.question, mode=mode))
    finally:
        if isinstance(router.llm_client, OpenAICompatibleAsyncLLMClient):
            await router.llm_client.aclose()
    return responses


def _save_rag_markdown_report(
    report: Combo1RAGEvalReport,
    *,
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{report.run_id}.md"
    md_path.write_text(format_combo1_rag_report_markdown(report), encoding="utf-8")
    return md_path


def run_tiny_rag_smoke_eval(
    cfg: AppConfig | None = None,
    *,
    output_dir: Path | None = None,
    extractive_checkpoint: Path | str | None = None,
    mode: RouterMode = "auto_router",
    use_ragas: bool = False,
    llm_client: AsyncLLMClientProtocol | None = None,
    extractive_reader: ExtractiveReaderProtocol | None = None,
) -> tuple[Combo1RAGEvalReport, Path]:
    """Chạy đánh giá nhanh Milestone 4 trên `quy_che_dao_tao_mau.md` phủ đủ 3 nhánh Router."""
    active_cfg = cfg or load_config()
    reg_path = active_cfg.resolve_path(active_cfg.base.paths.tiny_regulation_path)
    segmenter = create_word_segmenter(active_cfg.base.nlp, project_root=active_cfg.project_root)

    with tempfile.TemporaryDirectory(prefix="vn_qa_rag_eval_") as tmp_dir:
        docstore = SQLiteParentDocstore(Path(tmp_dir) / "docstore.db")
        try:
            parsed = DoclingDocumentParser(active_cfg.rag.docling).parse_file(reg_path)
            chunked = ParentChildChunker(active_cfg.rag.chunking, docstore=docstore).chunk(parsed)
            retriever = Combo1HybridRetriever(
                active_cfg,
                docstore=docstore,
                segmenter=segmenter,
            )
            retriever.index_chunked_documents([chunked])
            reader = extractive_reader or resolve_default_extractive_reader(
                active_cfg,
                segmenter=segmenter,
                checkpoint_path=extractive_checkpoint,
            )
            client = llm_client or resolve_default_async_llm_client(active_cfg, segmenter=segmenter)
            grounder = SpanGrounder(
                active_cfg.generation.generator,
                active_cfg.generation.span_grounding,
                segmenter=segmenter,
                extractive_reader=reader,
            )
            router = CascadeSmartRouter(
                active_cfg,
                retriever=retriever,
                llm_client=client,
                extractive_reader=reader,
                span_grounder=grounder,
                segmenter=segmenter,
            )
            responses = asyncio.run(_run_router_batch(router, TINY_RAG_EVAL_CASES, mode=mode))
            target_dir = output_dir or active_cfg.resolve_path(
                active_cfg.generation.evaluation.eval_log_dir
            )
            report = evaluate_combo1_rag(
                TINY_RAG_EVAL_CASES,
                responses,
                active_cfg,
                segmenter=segmenter,
                output_dir=target_dir,
                milestone="milestone_4_tiny_smoke",
                use_ragas=use_ragas,
            )
            md_path = _save_rag_markdown_report(report, output_dir=target_dir)
            return report, md_path
        finally:
            docstore.close()


def _resolve_eval_backends(
    cfg: AppConfig,
    *,
    segmenter: WordSegmenter,
    embedder_backend: Literal["auto", "mock", "bge_m3"],
    reranker_backend: Literal["auto", "mock", "bge_reranker"],
    qdrant_backend: Literal["auto", "memory", "qdrant"],
    qdrant_local_path: Path | None,
    device: str | None,
) -> tuple[DenseEmbedderProtocol, ChildVectorStoreProtocol, RerankerProtocol]:
    has_st = importlib.util.find_spec("sentence_transformers") is not None
    has_qd = importlib.util.find_spec("qdrant_client") is not None

    use_bge_emb = embedder_backend == "bge_m3" or (
        embedder_backend == "auto"
        and cfg.base.project.environment != "local_smoke"
        and cfg.rag.runtime_backend != "mock"
        and has_st
    )
    embedder: DenseEmbedderProtocol = (
        BGEEmbedder(cfg.rag.dense, device=device)
        if use_bge_emb
        else MockDenseEmbedder(
            embedding_dim=cfg.rag.dense.embedding_dim,
            segmenter=segmenter,
            normalize=cfg.rag.dense.normalize_embeddings,
        )
    )

    use_bge_rr = reranker_backend == "bge_reranker" or (
        reranker_backend == "auto"
        and cfg.base.project.environment != "local_smoke"
        and cfg.rag.runtime_backend != "mock"
        and has_st
    )
    reranker: RerankerProtocol = (
        BGEReranker(cfg.rag.reranker, device=device)
        if use_bge_rr
        else MockLexicalReranker(segmenter)
    )

    qd_cfg = cfg.rag.qdrant
    if qdrant_local_path is not None:
        qd_cfg = qd_cfg.model_copy(update={"mode": "local", "local_path": str(qdrant_local_path)})
    resolved_qd_dir = cfg.resolve_path(qd_cfg.local_path)
    use_qdrant = qdrant_backend == "qdrant" or (
        qdrant_backend == "auto" and has_qd and (resolved_qd_dir / "meta.json").is_file()
    )
    store: ChildVectorStoreProtocol = (
        QdrantChildStore(
            qd_cfg,
            embedding_dim=embedder.embedding_dim,
            project_root=cfg.project_root,
        )
        if use_qdrant
        else InMemoryQdrantChildStore(distance=qd_cfg.distance)
    )
    return embedder, store, reranker


def run_vlsp_rag_eval(
    cfg: AppConfig | None = None,
    *,
    docstore_path: Path | None = None,
    bm25_index_path: Path | None = None,
    qdrant_local_path: Path | None = None,
    extractive_checkpoint: Path | str | None = None,
    split: Literal["val", "test"] = "val",
    max_cases: int | None = None,
    mode: RouterMode = "auto_router",
    use_ragas: bool = False,
    output_dir: Path | None = None,
    embedder_backend: Literal["auto", "mock", "bge_m3"] = "auto",
    reranker_backend: Literal["auto", "mock", "bge_reranker"] = "auto",
    qdrant_backend: Literal["auto", "memory", "qdrant"] = "auto",
    device: str | None = None,
    qa_samples: Sequence[Any] | None = None,
    llm_client: AsyncLLMClientProtocol | None = None,
    extractive_reader: ExtractiveReaderProtocol | None = None,
) -> tuple[Combo1RAGEvalReport, Path]:
    """Đánh giá Milestone 4 trên tập held-out `vlsp2025-qa-non-reasoning` cùng chỉ mục Combo 1."""
    from src.ingestion.hf_datasets import (
        load_vlsp_qa_non_reasoning,
        split_vlsp_qa_deterministic,
        vlsp_samples_to_rag_eval_cases,
    )

    active_cfg = cfg or load_config()
    segmenter = create_word_segmenter(active_cfg.base.nlp, project_root=active_cfg.project_root)
    resolved_db = docstore_path or active_cfg.resolve_path(
        active_cfg.rag.chunking.docstore_sqlite_path
    )
    if not resolved_db.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy SQLite Parent Docstore tại '{resolved_db}'. "
            "Hãy chạy `python -m src.ingestion.build_vlsp_index` trước."
        )

    if qa_samples is None:
        qa_cfg = active_cfg.base.datasets.legal_qa
        all_samples = load_vlsp_qa_non_reasoning(active_cfg)
        _, val_split, test_split = split_vlsp_qa_deterministic(
            all_samples,
            val_ratio=qa_cfg.val_ratio,
            test_ratio=qa_cfg.test_ratio,
            seed=active_cfg.base.project.seed,
        )
        chosen_split = test_split if split == "test" else val_split
        default_limit = max_cases if max_cases is not None else qa_cfg.eval_max_queries
        cases = vlsp_samples_to_rag_eval_cases(chosen_split, max_cases=default_limit)
    else:
        cases = vlsp_samples_to_rag_eval_cases(qa_samples, max_cases=max_cases)

    if not cases:
        raise ValueError("Không có mẫu đánh giá VLSP 2025 QA nào hợp lệ.")

    docstore = SQLiteParentDocstore(resolved_db)
    embedder, store, reranker = _resolve_eval_backends(
        active_cfg,
        segmenter=segmenter,
        embedder_backend=embedder_backend,
        reranker_backend=reranker_backend,
        qdrant_backend=qdrant_backend,
        qdrant_local_path=qdrant_local_path,
        device=device,
    )
    try:
        retriever = Combo1HybridRetriever(
            active_cfg,
            docstore=docstore,
            segmenter=segmenter,
            embedder=embedder,
            vector_store=store,
            reranker=reranker,
        )
        resolved_bm25 = bm25_index_path or active_cfg.resolve_path(active_cfg.rag.bm25.index_path)
        bm25_loaded = False
        if resolved_bm25.is_file():
            try:
                retriever.bm25 = BM25Retriever.load(
                    resolved_bm25,
                    active_cfg.rag.bm25,
                    active_cfg.base.nlp,
                    segmenter=segmenter,
                )
                bm25_loaded = retriever.bm25.size > 0
            except Exception:
                bm25_loaded = False

        if not bm25_loaded or retriever.dense.store.count() == 0:
            chunker = ParentChildChunker(active_cfg.rag.chunking, docstore=docstore)
            all_children = []
            for doc in docstore.list_documents():
                chunked = chunker.chunk(doc, persist_parents=False)
                all_children.extend(chunked.children)
            if not bm25_loaded and all_children:
                retriever.bm25.fit(all_children)
            if retriever.dense.store.count() == 0 and all_children:
                retriever.dense.index_children(all_children)

        reader = extractive_reader or resolve_default_extractive_reader(
            active_cfg,
            segmenter=segmenter,
            checkpoint_path=extractive_checkpoint,
            device=device,
        )
        client = llm_client or resolve_default_async_llm_client(active_cfg, segmenter=segmenter)
        grounder = SpanGrounder(
            active_cfg.generation.generator,
            active_cfg.generation.span_grounding,
            segmenter=segmenter,
            extractive_reader=reader,
        )
        router = CascadeSmartRouter(
            active_cfg,
            retriever=retriever,
            llm_client=client,
            extractive_reader=reader,
            span_grounder=grounder,
            segmenter=segmenter,
        )
        responses = asyncio.run(_run_router_batch(router, cases, mode=mode))
        target_dir = output_dir or active_cfg.resolve_path(
            active_cfg.generation.evaluation.eval_log_dir
        )
        report = evaluate_combo1_rag(
            cases,
            responses,
            active_cfg,
            segmenter=segmenter,
            output_dir=target_dir,
            milestone=f"milestone_4_vlsp_{split}",
            use_ragas=use_ragas,
        )
        md_path = _save_rag_markdown_report(report, output_dir=target_dir)
        return report, md_path
    finally:
        store_close = getattr(store, "close", None)
        if callable(store_close):
            store_close()
        docstore.close()


def run_rag_benchmark_eval(
    cfg: AppConfig | None = None,
    *,
    dataset_path: Path | None = None,
    extractive_checkpoint: Path | str | None = None,
    max_cases: int | None = None,
    mode: RouterMode = "auto_router",
    use_ragas: bool = False,
    output_dir: Path | None = None,
    embedder_backend: Literal["auto", "mock", "bge_m3"] = "auto",
    reranker_backend: Literal["auto", "mock", "bge_reranker"] = "auto",
    device: str | None = None,
    benchmark_samples: Sequence[Any] | None = None,
    llm_client: AsyncLLMClientProtocol | None = None,
    extractive_reader: ExtractiveReaderProtocol | None = None,
) -> tuple[Combo1RAGEvalReport, Path]:
    """Chạy benchmark M4 trực tiếp trên bộ 3 nhánh (`factoid` / `multi-hop` / `unanswerable`)."""
    from src.ingestion.hf_datasets import (
        build_namsyntax_corpus_and_cases,
        load_legal_rag_benchmark,
        load_legal_rag_benchmark_jsonl,
    )

    active_cfg = cfg or load_config()
    segmenter = create_word_segmenter(active_cfg.base.nlp, project_root=active_cfg.project_root)

    if benchmark_samples is not None:
        samples = list(benchmark_samples)[:max_cases] if max_cases else list(benchmark_samples)
    elif dataset_path is not None and dataset_path.is_file():
        samples = load_legal_rag_benchmark_jsonl(dataset_path, max_samples=max_cases)
    else:
        local_raw = (
            active_cfg.resolve_path(active_cfg.base.paths.data_raw_dir)
            / "namsyntax_legal_rag"
            / "legal_rag_benchmark.jsonl"
        )
        if local_raw.is_file():
            samples = load_legal_rag_benchmark_jsonl(local_raw, max_samples=max_cases)
        else:
            samples = load_legal_rag_benchmark(active_cfg, max_samples=max_cases)

    if not samples:
        raise ValueError("Không có mẫu benchmark RAG pháp luật nào hợp lệ.")

    parser = DoclingDocumentParser(active_cfg.rag.docling)
    documents, _, rag_cases = build_namsyntax_corpus_and_cases(
        samples,
        parser=parser,
        repo_id=active_cfg.base.datasets.rag_benchmark.hf_repo_id,
    )

    with tempfile.TemporaryDirectory(prefix="vn_qa_rag_bench_") as tmp_dir:
        docstore = SQLiteParentDocstore(Path(tmp_dir) / "docstore.db")
        embedder, store, reranker = _resolve_eval_backends(
            active_cfg,
            segmenter=segmenter,
            embedder_backend=embedder_backend,
            reranker_backend=reranker_backend,
            qdrant_backend="memory",
            qdrant_local_path=None,
            device=device,
        )
        try:
            chunker = ParentChildChunker(active_cfg.rag.chunking, docstore=docstore)
            chunked_docs = [chunker.chunk(doc) for doc in documents]
            retriever = Combo1HybridRetriever(
                active_cfg,
                docstore=docstore,
                segmenter=segmenter,
                embedder=embedder,
                vector_store=store,
                reranker=reranker,
            )
            retriever.index_chunked_documents(chunked_docs)
            reader = extractive_reader or resolve_default_extractive_reader(
                active_cfg,
                segmenter=segmenter,
                checkpoint_path=extractive_checkpoint,
                device=device,
            )
            client = llm_client or resolve_default_async_llm_client(active_cfg, segmenter=segmenter)
            grounder = SpanGrounder(
                active_cfg.generation.generator,
                active_cfg.generation.span_grounding,
                segmenter=segmenter,
                extractive_reader=reader,
            )
            router = CascadeSmartRouter(
                active_cfg,
                retriever=retriever,
                llm_client=client,
                extractive_reader=reader,
                span_grounder=grounder,
                segmenter=segmenter,
            )
            responses = asyncio.run(_run_router_batch(router, rag_cases, mode=mode))
            target_dir = output_dir or active_cfg.resolve_path(
                active_cfg.generation.evaluation.eval_log_dir
            )
            report = evaluate_combo1_rag(
                rag_cases,
                responses,
                active_cfg,
                segmenter=segmenter,
                output_dir=target_dir,
                milestone="milestone_4_legal_rag_benchmark",
                use_ragas=use_ragas,
            )
            md_path = _save_rag_markdown_report(report, output_dir=target_dir)
            return report, md_path
        finally:
            store_close = getattr(store, "close", None)
            if callable(store_close):
                store_close()
            docstore.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "CLI đánh giá Milestone 4 (RAGAS, Hallucination, Citation Precision, "
            "Cascade Smart Router & Error Analysis JSONL/Markdown)."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument(
        "--source",
        choices=("tiny", "rag_benchmark", "vlsp_qa_hf"),
        default="tiny",
        help=(
            "Nguồn đánh giá: `tiny` (quy chế mẫu), `rag_benchmark` "
            "(NamSyntax/Vietnamese-Legal-QA-RAG công khai 3 nhánh), hoặc `vlsp_qa_hf`."
        ),
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--docstore-path", type=Path, default=None)
    parser.add_argument("--bm25-index-path", type=Path, default=None)
    parser.add_argument("--qdrant-local-path", type=Path, default=None)
    parser.add_argument("--extractive-checkpoint", type=str, default=None)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument(
        "--mode",
        choices=("auto_router", "extractive_only", "rag_only"),
        default="auto_router",
    )
    parser.add_argument(
        "--embedder",
        choices=("auto", "mock", "bge_m3"),
        default="auto",
    )
    parser.add_argument(
        "--reranker",
        choices=("auto", "mock", "bge_reranker"),
        default="auto",
    )
    parser.add_argument(
        "--qdrant-backend",
        choices=("auto", "memory", "qdrant"),
        default="auto",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--use-ragas",
        action="store_true",
        help="Dùng thư viện `ragas` thật (yêu cầu nhóm gói [eval] + API key LLM).",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config_dir)
    if args.source == "tiny":
        report, md_path = run_tiny_rag_smoke_eval(
            cfg,
            output_dir=args.output_dir,
            extractive_checkpoint=args.extractive_checkpoint,
            mode=args.mode,
            use_ragas=args.use_ragas,
        )
    elif args.source == "rag_benchmark":
        report, md_path = run_rag_benchmark_eval(
            cfg,
            dataset_path=args.dataset_path,
            extractive_checkpoint=args.extractive_checkpoint,
            max_cases=args.max_cases,
            mode=args.mode,
            use_ragas=args.use_ragas,
            output_dir=args.output_dir,
            embedder_backend=args.embedder,
            reranker_backend=args.reranker,
            device=args.device,
        )
    else:
        report, md_path = run_vlsp_rag_eval(
            cfg,
            docstore_path=args.docstore_path,
            bm25_index_path=args.bm25_index_path,
            qdrant_local_path=args.qdrant_local_path,
            extractive_checkpoint=args.extractive_checkpoint,
            split=args.split,
            max_cases=args.max_cases,
            mode=args.mode,
            use_ragas=args.use_ragas,
            output_dir=args.output_dir,
            embedder_backend=args.embedder,
            reranker_backend=args.reranker,
            qdrant_backend=args.qdrant_backend,
            device=args.device,
        )
    print(format_combo1_rag_report_markdown(report))
    print(f"Markdown report saved to: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

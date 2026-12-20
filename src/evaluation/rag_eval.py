"""Đánh giá Hallucination, Citation Precision/Recall và RAGAS (kèm xuất log Regression JSONL)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig
from src.evaluation.logger import RegressionJSONLLogger
from src.evaluation.retrieval_eval import target_matches_haystack
from src.generation.citation_verifier import (
    compute_grounding_support,
    is_abstention_answer,
    strip_inline_citations,
)
from src.generation.router import AdaptiveQAResponse
from src.generation.smart_router import CascadeQAResponse
from src.ingestion.text_norm import (
    WordSegmenter,
    create_word_segmenter,
    normalize_nfc,
    tokenize_for_bm25,
)
from src.retrieval.hybrid_retriever import ExpandedParentResult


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

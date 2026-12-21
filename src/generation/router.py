"""Smart Router kết hợp Extractive QA (tra cứu đơn) và Hybrid RAG (tổng hợp / bảng / fallback)."""

from __future__ import annotations

import importlib.util
import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig
from src.evaluation.logger import (
    CitationSpanLog,
    EvalLogRecord,
    LatencyBreakdown,
    RetrievedChunkLog,
    RouteType,
)
from src.extractive.dataset import (
    ExtractiveExample,
    SubwordTokenizerProtocol,
    build_extractive_features,
)
from src.extractive.model import (
    TrainableExtractiveModelProtocol,
    load_hf_extractive_model_and_tokenizer,
)
from src.extractive.predictor import ExtractivePrediction, postprocess_extractive_predictions
from src.generation.citation_verifier import (
    CitationVerificationResult,
    VerifiedCitation,
    has_money_context,
    has_numeric_fact,
    is_money_query,
    is_strict_quantity_query,
)
from src.generation.generator import VerifiableRAGGenerator
from src.ingestion.text_utils import (
    WordSegmenter,
    create_word_segmenter,
    normalize_nfc,
    tokenize_for_bm25,
)
from src.retrieval.hybrid import HybridRetriever, RetrievedParent

_FACT_SPAN_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:%|năm\s+học|năm|học\s+kỳ|tín\s+chỉ|ngày\s+làm\s+việc|ngày|lần|điểm|cuốn|triệu\s+đồng|nghìn\s+đồng|đồng|vnđ|vnd|triệu|nghìn)"
    r"|\d+[.,]\d+",
    re.IGNORECASE,
)


@runtime_checkable
class ExtractiveReaderProtocol(Protocol):
    """Giao diện chuẩn cho nhánh đọc hiểu trích xuất span (PhoBERT-v2 / XLM-R / smoke reader)."""

    def extract(self, question: str, context: str, *, example_id: str) -> ExtractivePrediction:
        """Trích xuất span câu trả lời cùng tọa độ ký tự cục bộ trong `context` và độ tin cậy."""
        ...


class ModelExtractiveReader:
    """Nhánh Extractive QA dùng trực tiếp mô hình Milestone 2 (`PhoBERT-v2` / `XLM-R` / `NumPy`)."""

    def __init__(
        self,
        model: TrainableExtractiveModelProtocol,
        tokenizer: SubwordTokenizerProtocol,
        cfg: AppConfig,
        *,
        segmenter: WordSegmenter | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.segmenter = segmenter or create_word_segmenter(
            cfg.base.nlp, project_root=cfg.project_root
        )

    def extract(self, question: str, context: str, *, example_id: str) -> ExtractivePrediction:
        example = ExtractiveExample(
            id=example_id,
            context=normalize_nfc(context),
            question=normalize_nfc(question),
            answers=[],
            is_impossible=False,
        )
        features = build_extractive_features(
            [example],
            self.tokenizer,
            self.cfg.extractive.model,
            segmenter=self.segmenter,
            is_training=False,
        )
        logits = self.model.predict_logits(features)
        preds = postprocess_extractive_predictions(
            features,
            logits,
            self.cfg.extractive.model,
            no_answer_threshold=self.cfg.extractive.no_answer.threshold,
        )
        return preds[example_id]


def is_valid_local_hf_checkpoint(path: Path) -> bool:
    """Kiểm tra thư mục chứa checkpoint Hugging Face hợp lệ (có `config.json`)."""
    return path.is_dir() and (path / "config.json").is_file()


def _looks_like_hf_repo_id(raw_value: str) -> bool:
    parts = raw_value.split("/")
    if len(parts) != 2:
        return False
    if raw_value.startswith((".", "/", "\\")) or ":" in raw_value:
        return False
    return all(bool(p.strip()) for p in parts)


class HFCheckpointExtractiveReader:
    """Extractive QA Reader nạp lười (lazy) checkpoint PhoBERT-v2 / XLM-R + `threshold.json`.

    Thiết kế an toàn luồng (`RLock`) cho FastAPI `asyncio.to_thread`, tự động ưu tiên
    `best_threshold` lưu cạnh checkpoint từ Milestone 2 để tránh lệch ngưỡng No-Answer.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        cfg: AppConfig,
        *,
        segmenter: WordSegmenter | None = None,
        device: str | None = None,
        no_answer_threshold: float | None = None,
        loader_fn: Callable[
            [AppConfig, str, str | None],
            tuple[TrainableExtractiveModelProtocol, SubwordTokenizerProtocol],
        ]
        | None = None,
    ) -> None:
        self.checkpoint_path = str(checkpoint_path)
        self.cfg = cfg
        self.segmenter = segmenter or create_word_segmenter(
            cfg.base.nlp, project_root=cfg.project_root
        )
        self.device = device
        self._loader_fn = loader_fn
        self._lock = threading.RLock()
        self._model: TrainableExtractiveModelProtocol | None = None
        self._tokenizer: SubwordTokenizerProtocol | None = None
        self.no_answer_threshold, self.threshold_source = self._resolve_threshold(
            no_answer_threshold
        )

    def _resolve_threshold(self, explicit_threshold: float | None) -> tuple[float, str]:
        if explicit_threshold is not None:
            return float(explicit_threshold), "explicit_override"
        ckpt_dir = Path(self.checkpoint_path)
        thr_file = ckpt_dir / "threshold.json"
        if ckpt_dir.is_dir() and thr_file.is_file():
            raw = json.loads(thr_file.read_text(encoding="utf-8"))
            if "best_threshold" in raw:
                return float(raw["best_threshold"]), "checkpoint_threshold_json"
        return self.cfg.extractive.no_answer.threshold, "config_default"

    def _ensure_loaded(
        self,
    ) -> tuple[TrainableExtractiveModelProtocol, SubwordTokenizerProtocol]:
        if self._model is None or self._tokenizer is None:
            if self._loader_fn is not None:
                model, tokenizer = self._loader_fn(self.cfg, self.checkpoint_path, self.device)
            else:
                model, tokenizer = load_hf_extractive_model_and_tokenizer(
                    self.cfg,
                    model_path_or_id=self.checkpoint_path,
                    device=self.device,
                )
            self._model = model
            self._tokenizer = tokenizer
        return self._model, self._tokenizer

    def extract(self, question: str, context: str, *, example_id: str) -> ExtractivePrediction:
        example = ExtractiveExample(
            id=example_id,
            context=normalize_nfc(context),
            question=normalize_nfc(question),
            answers=[],
            is_impossible=False,
        )
        with self._lock:
            model, tokenizer = self._ensure_loaded()
            features = build_extractive_features(
                [example],
                tokenizer,
                self.cfg.extractive.model,
                segmenter=self.segmenter,
                is_training=False,
            )
            logits = model.predict_logits(features)
        preds = postprocess_extractive_predictions(
            features,
            logits,
            self.cfg.extractive.model,
            no_answer_threshold=self.no_answer_threshold,
        )
        return preds[example_id]


def resolve_default_extractive_reader(
    cfg: AppConfig,
    *,
    segmenter: WordSegmenter,
    checkpoint_path: str | Path | None = None,
    device: str | None = None,
    loader_fn: Callable[
        [AppConfig, str, str | None],
        tuple[TrainableExtractiveModelProtocol, SubwordTokenizerProtocol],
    ]
    | None = None,
) -> ExtractiveReaderProtocol:
    """Tự nạp checkpoint PhoBERT-v2/XLM-R đã train nếu khả dụng; ngược lại dùng smoke reader."""
    raw_ckpt = (
        str(checkpoint_path).strip()
        if checkpoint_path is not None
        else (cfg.env.extractive_checkpoint or "").strip()
    )
    resolved_device = device if device is not None else cfg.env.extractive_device
    has_hf_ml = loader_fn is not None or (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )

    if raw_ckpt:
        local_cand = cfg.resolve_path(raw_ckpt)
        if has_hf_ml and is_valid_local_hf_checkpoint(local_cand):
            return HFCheckpointExtractiveReader(
                local_cand,
                cfg,
                segmenter=segmenter,
                device=resolved_device,
                loader_fn=loader_fn,
            )
        if has_hf_ml and not local_cand.exists() and _looks_like_hf_repo_id(raw_ckpt):
            return HFCheckpointExtractiveReader(
                raw_ckpt,
                cfg,
                segmenter=segmenter,
                device=resolved_device,
                loader_fn=loader_fn,
            )
        return SmokeHeuristicExtractiveReader(segmenter)

    if (
        cfg.base.project.environment != "local_smoke"
        and cfg.rag.runtime_backend != "mock"
        and has_hf_ml
    ):
        default_dir = cfg.resolve_path(cfg.extractive.training.output_dir)
        if is_valid_local_hf_checkpoint(default_dir):
            return HFCheckpointExtractiveReader(
                default_dir,
                cfg,
                segmenter=segmenter,
                device=resolved_device,
                loader_fn=loader_fn,
            )

    return SmokeHeuristicExtractiveReader(segmenter)


class SmokeHeuristicExtractiveReader:
    """Extractive reader xác định chạy offline cho Smoke Test trước khi nạp checkpoint Colab."""

    def __init__(self, segmenter: WordSegmenter) -> None:
        self.segmenter = segmenter

    def extract(self, question: str, context: str, *, example_id: str) -> ExtractivePrediction:
        q_nfc = normalize_nfc(question)
        c_nfc = normalize_nfc(context)

        q_tokens = set(tokenize_for_bm25(q_nfc, self.segmenter, lowercase=True))
        q_content = {t for t in q_tokens if len(t) >= 3 or t.isdigit()}
        if not q_content:
            return self._no_answer(example_id)

        q_lower = q_nfc.lower()
        asks_money = is_money_query(q_nfc)
        asks_strict_qty = is_strict_quantity_query(q_nfc)
        asks_quantity = asks_strict_qty or any(
            kw in q_lower for kw in ("bao lâu", "tối thiểu", "tối đa", "mức")
        )

        best_span: tuple[float, int, int, str] | None = None
        for sentence_match in re.finditer(r"(?:[^\n.]|\.(?=\d))+(?:\.|$)", c_nfc):
            sent_text = sentence_match.group(0).strip()
            if not sent_text or sent_text.startswith("#") or sent_text.startswith("|"):
                continue
            if asks_money and not has_money_context(sent_text):
                continue
            if (
                asks_strict_qty
                and not has_numeric_fact(sent_text)
                and not (asks_money and "miễn phí" in sent_text.lower())
            ):
                continue
            s_tokens = set(tokenize_for_bm25(sent_text, self.segmenter, lowercase=True))
            overlap = len(q_content & s_tokens) / len(q_content)
            if overlap < 0.45:
                continue

            # Ưu tiên trích xuất span số/đơn vị cụ thể nếu câu hỏi hỏi về số lượng/thời hạn
            if asks_quantity:
                fact_matches = list(_FACT_SPAN_RE.finditer(sent_text))
                if asks_money:
                    fact_matches = [
                        fm
                        for fm in fact_matches
                        if any(
                            u in fm.group(0).lower()
                            for u in ("đồng", "vnđ", "vnd", "triệu", "nghìn", "ngàn", "tỷ", "%")
                        )
                    ]
                if fact_matches:
                    fm = fact_matches[0]
                    abs_start = c_nfc.find(
                        fm.group(0), sentence_match.start(), sentence_match.end()
                    )
                    if abs_start == -1:
                        continue
                    abs_end = abs_start + len(fm.group(0))
                    conf = min(0.95, 0.50 + 0.55 * overlap)
                    if best_span is None or conf > best_span[0]:
                        best_span = (conf, abs_start, abs_end, c_nfc[abs_start:abs_end])
                    continue
                if asks_strict_qty and not (asks_money and "miễn phí" in sent_text.lower()):
                    # Không fallback trả bừa câu định nghĩa khi câu hỏi đòi con số/mức phạt cụ thể
                    continue

            abs_start = c_nfc.find(sent_text, sentence_match.start(), sentence_match.end())
            if abs_start == -1:
                continue
            abs_end = abs_start + len(sent_text)
            conf = min(0.90, 0.40 + 0.55 * overlap)
            if best_span is None or conf > best_span[0]:
                best_span = (conf, abs_start, abs_end, sent_text)

        if best_span is None:
            return self._no_answer(example_id)

        conf, start, end, text = best_span
        return ExtractivePrediction(
            example_id=example_id,
            answer=text,
            is_unanswerable=False,
            char_start=start,
            char_end=end,
            confidence=round(conf, 4),
            null_score=-2.0,
            best_non_null_score=2.0,
            best_non_null_answer=text,
            best_non_null_char_start=start,
            best_non_null_char_end=end,
            score_diff=-4.0,
        )

    @staticmethod
    def _no_answer(example_id: str) -> ExtractivePrediction:
        return ExtractivePrediction(
            example_id=example_id,
            answer="",
            is_unanswerable=True,
            char_start=None,
            char_end=None,
            confidence=0.9,
            null_score=3.0,
            best_non_null_score=-1.0,
            best_non_null_answer="",
            best_non_null_char_start=None,
            best_non_null_char_end=None,
            score_diff=4.0,
        )


class AdaptiveQAResponse(BaseModel):
    """Phản hồi hợp nhất của hệ thống Verifiable & Adaptive QA (phục vụ Eval và FastAPI UI)."""

    model_config = ConfigDict(extra="forbid")

    question: str
    route: RouteType
    routing_reason: str
    answer: str
    is_abstained: bool
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[VerifiedCitation] = Field(default_factory=list)
    retrieved_parents: list[RetrievedParent] = Field(default_factory=list)
    prompt: str | None = None
    verification: CitationVerificationResult | None = None
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)

    @model_validator(mode="after")
    def enforce_nfc(self) -> AdaptiveQAResponse:
        self.question = normalize_nfc(self.question)
        self.answer = normalize_nfc(self.answer)
        return self

    def to_eval_log_record(
        self,
        *,
        run_id: str,
        milestone: str,
        config_hash: str,
        sample_id: str,
        metrics: dict[str, float | int | bool | str] | None = None,
    ) -> EvalLogRecord:
        """Chuyển đổi phản hồi sang bản ghi chuẩn Regression JSONL (Lớp kiểm thử 4)."""
        return EvalLogRecord(
            run_id=run_id,
            milestone=milestone,
            config_hash=config_hash,
            sample_id=sample_id,
            question=self.question,
            retrieved_chunks=[
                RetrievedChunkLog(
                    chunk_id=p.matched_child_ids[0] if p.matched_child_ids else p.parent_id,
                    parent_id=p.parent_id,
                    doc_id=p.doc_id,
                    rank=p.rank,
                    score=p.score,
                    text=p.text,
                )
                for p in self.retrieved_parents
            ],
            route=self.route,
            prompt=self.prompt,
            answer=self.answer,
            citations=[
                CitationSpanLog(
                    citation_id=c.citation_id,
                    doc_id=c.doc_id,
                    parent_id=c.parent_id,
                    char_start=c.highlight_spans[0][0] if c.highlight_spans else c.char_start,
                    char_end=c.highlight_spans[0][1] if c.highlight_spans else c.char_end,
                    text=c.excerpt,
                )
                for c in self.citations
            ],
            latency_ms=self.latency_ms,
            metrics=metrics or {},
        )


class AdaptiveQARouter:
    """Smart Router điều phối giữa Extractive QA (nhanh, chính xác span) và Hybrid RAG."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        retriever: HybridRetriever,
        generator: VerifiableRAGGenerator,
        extractive_reader: ExtractiveReaderProtocol | None = None,
    ) -> None:
        self.cfg = cfg
        self.router_cfg = cfg.generation.router
        self.retriever = retriever
        self.generator = generator
        self.extractive_reader = extractive_reader

    def is_synthesis_query(self, question: str) -> bool:
        """Kiểm tra câu hỏi thuộc nhóm tổng hợp, so sánh, liệt kê hoặc suy luận bảng biểu."""
        q_lower = normalize_nfc(question).lower()
        return any(
            normalize_nfc(kw).lower() in q_lower for kw in self.router_cfg.synthesis_keywords
        )

    def answer(self, question: str, *, top_k: int | None = None) -> AdaptiveQAResponse:
        """Chạy trọn tuyến Verifiable & Adaptive QA: Retrieve -> Route -> Extract/RAG -> Verify."""
        q_nfc = normalize_nfc(question)
        t_total_start = time.perf_counter()

        retrieval_out = self.retriever.retrieve(q_nfc, top_k=top_k)
        parents = retrieval_out.parents

        if not parents:
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return AdaptiveQAResponse(
                question=q_nfc,
                route="abstain",
                routing_reason="no_retrieved_context",
                answer=self.cfg.generation.generator.abstention_message,
                is_abstained=True,
                confidence=1.0,
                latency_ms=LatencyBreakdown(
                    retrieval_ms=retrieval_out.retrieval_ms,
                    rerank_ms=retrieval_out.rerank_ms,
                    total_ms=round(total_ms, 3),
                ),
            )

        t_route_start = time.perf_counter()
        needs_synthesis = self.is_synthesis_query(q_nfc)
        can_try_extractive = (
            self.router_cfg.enabled and self.extractive_reader is not None and not needs_synthesis
        )
        routing_ms = (time.perf_counter() - t_route_start) * 1000.0

        reason = "synthesis_or_table_query" if needs_synthesis else "rag_default"

        if can_try_extractive and self.extractive_reader is not None:
            top_parent = parents[0]
            t_ext_start = time.perf_counter()
            ext_pred = self.extractive_reader.extract(
                q_nfc,
                top_parent.text,
                example_id=top_parent.parent_id,
            )
            ext_ms = (time.perf_counter() - t_ext_start) * 1000.0

            if (
                not ext_pred.is_unanswerable
                and ext_pred.confidence >= self.router_cfg.extractive_min_confidence
                and ext_pred.char_start is not None
                and ext_pred.char_end is not None
            ):
                global_start = top_parent.char_start + ext_pred.char_start
                global_end = top_parent.char_start + ext_pred.char_end
                citation = VerifiedCitation(
                    citation_id=1,
                    doc_id=top_parent.doc_id,
                    parent_id=top_parent.parent_id,
                    section_path=top_parent.metadata.section_path,
                    char_start=top_parent.char_start,
                    char_end=top_parent.char_end,
                    highlight_spans=[(global_start, global_end)],
                    excerpt=ext_pred.answer,
                )
                ans_text = (
                    f"{ext_pred.answer} [1]"
                    if self.cfg.generation.generator.require_inline_citations
                    else ext_pred.answer
                )
                total_ms = (time.perf_counter() - t_total_start) * 1000.0
                return AdaptiveQAResponse(
                    question=q_nfc,
                    route="extractive",
                    routing_reason="single_fact_high_confidence",
                    answer=ans_text,
                    is_abstained=False,
                    confidence=ext_pred.confidence,
                    citations=[citation],
                    retrieved_parents=parents,
                    prompt=None,
                    verification=None,
                    latency_ms=LatencyBreakdown(
                        retrieval_ms=retrieval_out.retrieval_ms,
                        rerank_ms=retrieval_out.rerank_ms,
                        routing_ms=round(routing_ms, 3),
                        inference_ms=round(ext_ms, 3),
                        total_ms=round(total_ms, 3),
                    ),
                )

            if ext_pred.is_unanswerable and not self.router_cfg.escalate_on_no_answer:
                total_ms = (time.perf_counter() - t_total_start) * 1000.0
                return AdaptiveQAResponse(
                    question=q_nfc,
                    route="abstain",
                    routing_reason="extractive_no_answer",
                    answer=self.cfg.generation.generator.abstention_message,
                    is_abstained=True,
                    confidence=ext_pred.confidence,
                    retrieved_parents=parents,
                    latency_ms=LatencyBreakdown(
                        retrieval_ms=retrieval_out.retrieval_ms,
                        rerank_ms=retrieval_out.rerank_ms,
                        routing_ms=round(routing_ms, 3),
                        inference_ms=round(ext_ms, 3),
                        total_ms=round(total_ms, 3),
                    ),
                )

            reason = (
                "escalated_from_extractive_no_answer"
                if ext_pred.is_unanswerable
                else "escalated_from_extractive_low_confidence"
            )

        # Nhánh Hybrid RAG có kiểm chứng trích dẫn [1][2]
        gen_out = self.generator.generate(q_nfc, parents)
        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        route: RouteType = "abstain" if gen_out.verification.is_abstained else "hybrid_rag"
        confidence = (
            1.0 if gen_out.verification.is_abstained else gen_out.verification.support_ratio
        )

        return AdaptiveQAResponse(
            question=q_nfc,
            route=route,
            routing_reason=reason,
            answer=gen_out.answer,
            is_abstained=gen_out.verification.is_abstained,
            confidence=confidence,
            citations=gen_out.verification.verified_citations,
            retrieved_parents=parents,
            prompt=gen_out.prompt.full_prompt,
            verification=gen_out.verification,
            latency_ms=LatencyBreakdown(
                retrieval_ms=retrieval_out.retrieval_ms,
                rerank_ms=retrieval_out.rerank_ms,
                routing_ms=round(routing_ms, 3),
                inference_ms=gen_out.inference_ms,
                total_ms=round(total_ms, 3),
            ),
        )

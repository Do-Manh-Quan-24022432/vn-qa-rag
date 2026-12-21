"""Cascade Smart Router Combo 1: Early Abstention → Fast Path PhoBERT → LLM + Grounding."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig, GeneratorConfig
from src.evaluation.logger import (
    CitationSpanLog,
    EvalLogRecord,
    LatencyBreakdown,
    RetrievedChunkLog,
    RouteType,
)
from src.generation.generator import GroundedExtractiveSynthesisBackend
from src.generation.llm_client import (
    AsyncLLMClientProtocol,
    ChatMessage,
    OpenAICompatibleAsyncLLMClient,
)
from src.generation.prompt_builder import BuiltPrompt, build_combo1_prompt
from src.generation.prompting import ContextItem, PromptBundle
from src.generation.router import ExtractiveReaderProtocol
from src.generation.span_grounder import (
    GroundedCitationSpan,
    SpanGrounder,
    SpanGroundingResult,
    should_abstain_from_grounding,
)
from src.ingestion.text_norm import WordSegmenter, create_word_segmenter, normalize_nfc
from src.retrieval.hybrid_retriever import Combo1HybridRetriever, ExpandedParentResult

CascadeRoute = Literal["abstain", "extractive", "rag"]
RouterMode = Literal["auto_router", "extractive_only", "rag_only"]


class CascadeQAResponse(BaseModel):
    """Phản hồi hợp nhất của Cascade Smart Router Combo 1 kèm tọa độ `(start_char, end_char)`."""

    model_config = ConfigDict(extra="forbid")

    question: str
    route: CascadeRoute
    routing_reason: str
    answer: str
    is_abstained: bool
    confidence: float = Field(ge=0.0, le=1.0)
    max_rerank_score: float = 0.0
    parents: list[ExpandedParentResult] = Field(default_factory=list)
    citations: list[GroundedCitationSpan] = Field(default_factory=list)
    grounding: SpanGroundingResult | None = None
    prompt: str | None = None
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)

    @model_validator(mode="after")
    def enforce_nfc(self) -> CascadeQAResponse:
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
        """Xuất bản ghi chuẩn Regression JSONL (ánh xạ `rag` -> `hybrid_rag` theo schema Lớp 4)."""
        log_route: RouteType = "hybrid_rag" if self.route == "rag" else self.route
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
                for p in self.parents
            ],
            route=log_route,
            prompt=self.prompt,
            answer=self.answer,
            citations=[
                CitationSpanLog(
                    citation_id=c.citation_id,
                    doc_id=c.doc_id,
                    parent_id=c.parent_id,
                    char_start=c.global_start_char,
                    char_end=c.global_end_char,
                    text=c.quote,
                )
                for c in self.citations
            ],
            latency_ms=self.latency_ms,
            metrics=metrics or {},
        )


class CascadeSmartRouter:
    """Smart Router 3 chốt chuẩn Combo 1 Production hỗ trợ cả async completion & SSE 5 event."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        retriever: Combo1HybridRetriever,
        llm_client: AsyncLLMClientProtocol,
        extractive_reader: ExtractiveReaderProtocol | None = None,
        span_grounder: SpanGrounder | None = None,
        segmenter: WordSegmenter | None = None,
    ) -> None:
        self.cfg = cfg
        self.router_cfg = cfg.generation.router
        self.generator_cfg = cfg.generation.generator
        self.retriever = retriever
        self.llm_client = llm_client
        self.extractive_reader = extractive_reader
        self.segmenter = segmenter or create_word_segmenter(
            cfg.base.nlp, project_root=cfg.project_root
        )
        self.span_grounder = span_grounder or SpanGrounder(
            self.generator_cfg,
            cfg.generation.span_grounding,
            segmenter=self.segmenter,
            extractive_reader=self.extractive_reader,
        )

    def is_synthesis_query(self, question: str) -> bool:
        """Nhận diện câu hỏi so sánh / tổng hợp / bảng biểu cần đi thẳng nhánh LLM RAG."""
        q_lower = normalize_nfc(question).lower()
        return any(
            normalize_nfc(kw).lower() in q_lower for kw in self.router_cfg.synthesis_keywords
        )

    def _iter_llm_tokens(self, built_prompt: BuiltPrompt) -> AsyncIterator[str]:
        """Ưu tiên `astream_built_prompt` (khi dùng offline client) để bền vững với YAML custom."""
        stream_built = getattr(self.llm_client, "astream_built_prompt", None)
        if callable(stream_built):
            return stream_built(built_prompt, self.generator_cfg)
        return self.llm_client.astream(built_prompt.messages, self.generator_cfg)

    async def aanswer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: RouterMode = "auto_router",
    ) -> CascadeQAResponse:
        """Chạy trọn 3 chốt Cascade Smart Router theo `auto_router`/`extractive_only`/`rag_only`."""
        q_nfc = normalize_nfc(question)
        t_total = time.perf_counter()

        retrieval = await asyncio.to_thread(
            self.retriever.retrieve,
            q_nfc,
            mode="hybrid_rerank",
            top_k=top_k,
        )
        parents = retrieval.parents
        max_rerank = retrieval.top_rerank_score

        # BƯỚC 1 (Early Abstention): max_rerank_score < min_rerank_score -> từ chối ngay
        if not parents or max_rerank < self.router_cfg.min_rerank_score:
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            return CascadeQAResponse(
                question=q_nfc,
                route="abstain",
                routing_reason="early_abstention_low_rerank_score",
                answer=self.generator_cfg.abstention_message,
                is_abstained=True,
                confidence=1.0,
                max_rerank_score=max_rerank,
                parents=parents,
                latency_ms=LatencyBreakdown(
                    retrieval_ms=retrieval.retrieval_ms,
                    rerank_ms=retrieval.rerank_ms,
                    total_ms=total_ms,
                ),
            )

        t_route = time.perf_counter()
        needs_synthesis = self.is_synthesis_query(q_nfc)
        if mode == "rag_only":
            can_fast_path = False
            fallback_reason = "forced_rag_only"
        elif mode == "extractive_only":
            can_fast_path = self.extractive_reader is not None
            fallback_reason = "forced_extractive_only"
        else:
            can_fast_path = (
                self.router_cfg.enabled
                and self.extractive_reader is not None
                and not needs_synthesis
            )
            fallback_reason = "synthesis_query_rag" if needs_synthesis else "rag_default"
        routing_ms = round((time.perf_counter() - t_route) * 1000.0, 3)

        # BƯỚC 2 (Fast Path): PhoBERT Extractive QA cho câu hỏi tra cứu sự kiện đơn
        if can_fast_path and self.extractive_reader is not None:
            top_parent = parents[0]
            t_ext = time.perf_counter()
            pred = await asyncio.to_thread(
                self.extractive_reader.extract,
                q_nfc,
                top_parent.text,
                example_id=top_parent.parent_id,
            )
            ext_ms = round((time.perf_counter() - t_ext) * 1000.0, 3)

            if (
                not pred.is_unanswerable
                and pred.confidence >= self.router_cfg.extractive_min_confidence
                and pred.char_start is not None
                and pred.char_end is not None
                and 0 <= pred.char_start < pred.char_end <= len(top_parent.text)
            ):
                s_char, e_char = pred.char_start, pred.char_end
                quote = top_parent.text[s_char:e_char]
                citation = GroundedCitationSpan(
                    citation_id=1,
                    parent_id=top_parent.parent_id,
                    doc_id=top_parent.doc_id,
                    hierarchy_path=top_parent.hierarchy_path,
                    page_no=top_parent.page_no,
                    has_table=top_parent.has_table,
                    start_char=s_char,
                    end_char=e_char,
                    global_start_char=top_parent.start_char + s_char,
                    global_end_char=top_parent.start_char + e_char,
                    quote=quote,
                    claim_text=quote,
                    grounding_method="extractive_qa",
                    grounding_score=pred.confidence,
                )
                ans_text = f"{quote} [1]" if self.generator_cfg.require_inline_citations else quote
                ext_reason = (
                    "forced_extractive_only"
                    if mode == "extractive_only"
                    else "fast_path_extractive_qa"
                )
                total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
                return CascadeQAResponse(
                    question=q_nfc,
                    route="extractive",
                    routing_reason=ext_reason,
                    answer=ans_text,
                    is_abstained=False,
                    confidence=pred.confidence,
                    max_rerank_score=max_rerank,
                    parents=parents,
                    citations=[citation],
                    grounding=None,
                    prompt=None,
                    latency_ms=LatencyBreakdown(
                        retrieval_ms=retrieval.retrieval_ms,
                        rerank_ms=retrieval.rerank_ms,
                        routing_ms=routing_ms,
                        inference_ms=ext_ms,
                        total_ms=total_ms,
                    ),
                )

            if mode == "extractive_only" or (
                pred.is_unanswerable and not self.router_cfg.escalate_on_no_answer
            ):
                abs_reason = (
                    "extractive_only_no_answer"
                    if mode == "extractive_only"
                    else "extractive_no_answer"
                )
                total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
                return CascadeQAResponse(
                    question=q_nfc,
                    route="abstain",
                    routing_reason=abs_reason,
                    answer=self.generator_cfg.abstention_message,
                    is_abstained=True,
                    confidence=pred.confidence,
                    max_rerank_score=max_rerank,
                    parents=parents,
                    latency_ms=LatencyBreakdown(
                        retrieval_ms=retrieval.retrieval_ms,
                        rerank_ms=retrieval.rerank_ms,
                        routing_ms=routing_ms,
                        inference_ms=ext_ms,
                        total_ms=total_ms,
                    ),
                )

            fallback_reason = (
                "fallback_after_extractive_no_answer"
                if pred.is_unanswerable
                else "fallback_after_extractive_low_confidence"
            )
        elif mode == "extractive_only":
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            return CascadeQAResponse(
                question=q_nfc,
                route="abstain",
                routing_reason="extractive_only_no_reader",
                answer=self.generator_cfg.abstention_message,
                is_abstained=True,
                confidence=0.0,
                max_rerank_score=max_rerank,
                parents=parents,
                latency_ms=LatencyBreakdown(
                    retrieval_ms=retrieval.retrieval_ms,
                    rerank_ms=retrieval.rerank_ms,
                    routing_ms=routing_ms,
                    total_ms=total_ms,
                ),
            )

        # BƯỚC 3 (Fallback Path): LLM Streaming + Span Grounding (phục hồi an toàn khi LLM lỗi)
        built_prompt = build_combo1_prompt(q_nfc, parents, self.generator_cfg)
        t_llm = time.perf_counter()
        chunks: list[str] = []
        stream_error: str | None = None
        try:
            async for delta in self._iter_llm_tokens(built_prompt):
                chunks.append(delta)
        except Exception as exc:
            stream_error = str(exc)
        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 3)

        if stream_error is not None:
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            return CascadeQAResponse(
                question=q_nfc,
                route="abstain",
                routing_reason="llm_stream_error",
                answer=self.generator_cfg.abstention_message,
                is_abstained=True,
                confidence=0.0,
                max_rerank_score=max_rerank,
                parents=parents,
                citations=[],
                grounding=None,
                prompt=built_prompt.full_prompt,
                latency_ms=LatencyBreakdown(
                    retrieval_ms=retrieval.retrieval_ms,
                    rerank_ms=retrieval.rerank_ms,
                    routing_ms=routing_ms,
                    inference_ms=llm_ms,
                    total_ms=total_ms,
                ),
            )

        raw_answer = normalize_nfc("".join(chunks).strip())
        grounding = await asyncio.to_thread(self.span_grounder.ground, q_nfc, raw_answer, parents)
        grounding_failed = not grounding.is_abstained and should_abstain_from_grounding(
            grounding, self.cfg.generation.span_grounding
        )
        is_abstained = grounding.is_abstained or grounding_failed
        final_route: CascadeRoute = "abstain" if is_abstained else "rag"
        final_reason = "grounding_verification_failed" if grounding_failed else fallback_reason
        final_answer = (
            self.generator_cfg.abstention_message if grounding_failed else grounding.answer
        )
        final_citations = [] if grounding_failed else grounding.grounded_spans
        final_conf = (
            0.0
            if grounding_failed
            else (1.0 if grounding.is_abstained else grounding.support_ratio)
        )
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)

        return CascadeQAResponse(
            question=q_nfc,
            route=final_route,
            routing_reason=final_reason,
            answer=final_answer,
            is_abstained=is_abstained,
            confidence=final_conf,
            max_rerank_score=max_rerank,
            parents=parents,
            citations=final_citations,
            grounding=grounding,
            prompt=built_prompt.full_prompt,
            latency_ms=LatencyBreakdown(
                retrieval_ms=retrieval.retrieval_ms,
                rerank_ms=retrieval.rerank_ms,
                routing_ms=routing_ms,
                inference_ms=llm_ms,
                total_ms=total_ms,
            ),
        )

    async def astream_events(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: RouterMode = "auto_router",
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Phát chuẩn 5 event SSE Combo 1 (hỗ trợ đủ `mode` và phục hồi an toàn khi LLM lỗi)."""
        q_nfc = normalize_nfc(question)
        t_total = time.perf_counter()

        yield ("status", {"stage": "retrieving", "route": None, "reason": "hybrid_3_stage"})
        retrieval = await asyncio.to_thread(
            self.retriever.retrieve,
            q_nfc,
            mode="hybrid_rerank",
            top_k=top_k,
        )
        parents = retrieval.parents
        max_rerank = retrieval.top_rerank_score

        sources_payload = [
            {
                "index": idx,
                "parent_id": p.parent_id,
                "doc_id": p.doc_id,
                "hierarchy_path": p.hierarchy_path,
                "page_no": p.page_no,
                "has_table": p.has_table,
                "score": p.score,
                "start_char": p.start_char,
                "end_char": p.end_char,
            }
            for idx, p in enumerate(parents, start=1)
        ]
        yield ("sources", {"sources": sources_payload, "max_rerank_score": max_rerank})

        # Bước 1: Early Abstention
        if not parents or max_rerank < self.router_cfg.min_rerank_score:
            abstention = self.generator_cfg.abstention_message
            yield (
                "status",
                {
                    "stage": "routed",
                    "route": "abstain",
                    "reason": "early_abstention_low_rerank_score",
                },
            )
            yield ("token", {"delta": abstention})
            yield ("citations", {"citations": [], "grounding": None})
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            yield (
                "done",
                {
                    "answer": abstention,
                    "route": "abstain",
                    "routing_reason": "early_abstention_low_rerank_score",
                    "is_abstained": True,
                    "confidence": 1.0,
                    "latency_ms": LatencyBreakdown(
                        retrieval_ms=retrieval.retrieval_ms,
                        rerank_ms=retrieval.rerank_ms,
                        total_ms=total_ms,
                    ).model_dump(mode="json"),
                },
            )
            return

        t_route = time.perf_counter()
        needs_synthesis = self.is_synthesis_query(q_nfc)
        if mode == "rag_only":
            can_fast_path = False
            fallback_reason = "forced_rag_only"
        elif mode == "extractive_only":
            can_fast_path = self.extractive_reader is not None
            fallback_reason = "forced_extractive_only"
        else:
            can_fast_path = (
                self.router_cfg.enabled
                and self.extractive_reader is not None
                and not needs_synthesis
            )
            fallback_reason = "synthesis_query_rag" if needs_synthesis else "rag_default"
        routing_ms = round((time.perf_counter() - t_route) * 1000.0, 3)

        # Bước 2: Fast Path PhoBERT Extractive QA
        if can_fast_path and self.extractive_reader is not None:
            top_parent = parents[0]
            t_ext = time.perf_counter()
            pred = await asyncio.to_thread(
                self.extractive_reader.extract,
                q_nfc,
                top_parent.text,
                example_id=top_parent.parent_id,
            )
            ext_ms = round((time.perf_counter() - t_ext) * 1000.0, 3)
            if (
                not pred.is_unanswerable
                and pred.confidence >= self.router_cfg.extractive_min_confidence
                and pred.char_start is not None
                and pred.char_end is not None
                and 0 <= pred.char_start < pred.char_end <= len(top_parent.text)
            ):
                s_char, e_char = pred.char_start, pred.char_end
                quote = top_parent.text[s_char:e_char]
                citation = GroundedCitationSpan(
                    citation_id=1,
                    parent_id=top_parent.parent_id,
                    doc_id=top_parent.doc_id,
                    hierarchy_path=top_parent.hierarchy_path,
                    page_no=top_parent.page_no,
                    has_table=top_parent.has_table,
                    start_char=s_char,
                    end_char=e_char,
                    global_start_char=top_parent.start_char + s_char,
                    global_end_char=top_parent.start_char + e_char,
                    quote=quote,
                    claim_text=quote,
                    grounding_method="extractive_qa",
                    grounding_score=pred.confidence,
                )
                ans_text = f"{quote} [1]" if self.generator_cfg.require_inline_citations else quote
                ext_reason = (
                    "forced_extractive_only"
                    if mode == "extractive_only"
                    else "fast_path_extractive_qa"
                )
                yield (
                    "status",
                    {
                        "stage": "routed",
                        "route": "extractive",
                        "reason": ext_reason,
                    },
                )
                yield ("token", {"delta": ans_text})
                yield (
                    "citations",
                    {"citations": [citation.model_dump(mode="json")], "grounding": None},
                )
                total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
                yield (
                    "done",
                    {
                        "answer": ans_text,
                        "route": "extractive",
                        "routing_reason": ext_reason,
                        "is_abstained": False,
                        "confidence": pred.confidence,
                        "latency_ms": LatencyBreakdown(
                            retrieval_ms=retrieval.retrieval_ms,
                            rerank_ms=retrieval.rerank_ms,
                            routing_ms=routing_ms,
                            inference_ms=ext_ms,
                            total_ms=total_ms,
                        ).model_dump(mode="json"),
                    },
                )
                return

            if mode == "extractive_only" or (
                pred.is_unanswerable and not self.router_cfg.escalate_on_no_answer
            ):
                abstention = self.generator_cfg.abstention_message
                abs_reason = (
                    "extractive_only_no_answer"
                    if mode == "extractive_only"
                    else "extractive_no_answer"
                )
                yield ("status", {"stage": "routed", "route": "abstain", "reason": abs_reason})
                yield ("token", {"delta": abstention})
                yield ("citations", {"citations": [], "grounding": None})
                total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
                yield (
                    "done",
                    {
                        "answer": abstention,
                        "route": "abstain",
                        "routing_reason": abs_reason,
                        "is_abstained": True,
                        "confidence": pred.confidence,
                        "latency_ms": LatencyBreakdown(
                            retrieval_ms=retrieval.retrieval_ms,
                            rerank_ms=retrieval.rerank_ms,
                            routing_ms=routing_ms,
                            inference_ms=ext_ms,
                            total_ms=total_ms,
                        ).model_dump(mode="json"),
                    },
                )
                return

            fallback_reason = (
                "fallback_after_extractive_no_answer"
                if pred.is_unanswerable
                else "fallback_after_extractive_low_confidence"
            )
        elif mode == "extractive_only":
            abstention = self.generator_cfg.abstention_message
            yield (
                "status",
                {"stage": "routed", "route": "abstain", "reason": "extractive_only_no_reader"},
            )
            yield ("token", {"delta": abstention})
            yield ("citations", {"citations": [], "grounding": None})
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            yield (
                "done",
                {
                    "answer": abstention,
                    "route": "abstain",
                    "routing_reason": "extractive_only_no_reader",
                    "is_abstained": True,
                    "confidence": 0.0,
                    "latency_ms": LatencyBreakdown(
                        retrieval_ms=retrieval.retrieval_ms,
                        rerank_ms=retrieval.rerank_ms,
                        routing_ms=routing_ms,
                        total_ms=total_ms,
                    ).model_dump(mode="json"),
                },
            )
            return

        # Bước 3: Fallback LLM Streaming + Span Grounding (bọc lỗi để luôn chốt `done`)
        yield ("status", {"stage": "routed", "route": "rag", "reason": fallback_reason})
        built_prompt = build_combo1_prompt(q_nfc, parents, self.generator_cfg)
        t_llm = time.perf_counter()
        chunks: list[str] = []
        stream_error: str | None = None
        try:
            async for delta in self._iter_llm_tokens(built_prompt):
                chunks.append(delta)
                yield ("token", {"delta": delta})
        except Exception as exc:
            stream_error = str(exc)
        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 3)

        if stream_error is not None:
            fallback_msg = self.generator_cfg.abstention_message
            if not chunks:
                yield ("token", {"delta": fallback_msg})
            yield ("citations", {"citations": [], "grounding": None})
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            yield (
                "done",
                {
                    "answer": fallback_msg,
                    "route": "abstain",
                    "routing_reason": "llm_stream_error",
                    "is_abstained": True,
                    "confidence": 0.0,
                    "error": stream_error,
                    "latency_ms": LatencyBreakdown(
                        retrieval_ms=retrieval.retrieval_ms,
                        rerank_ms=retrieval.rerank_ms,
                        routing_ms=routing_ms,
                        inference_ms=llm_ms,
                        total_ms=total_ms,
                    ).model_dump(mode="json"),
                },
            )
            return

        raw_answer = normalize_nfc("".join(chunks).strip())
        grounding = await asyncio.to_thread(self.span_grounder.ground, q_nfc, raw_answer, parents)
        grounding_failed = not grounding.is_abstained and should_abstain_from_grounding(
            grounding, self.cfg.generation.span_grounding
        )
        is_abstained = grounding.is_abstained or grounding_failed
        final_route: CascadeRoute = "abstain" if is_abstained else "rag"
        final_reason = "grounding_verification_failed" if grounding_failed else fallback_reason
        final_answer = (
            self.generator_cfg.abstention_message if grounding_failed else grounding.answer
        )
        final_citations = [] if grounding_failed else grounding.grounded_spans
        final_conf = (
            0.0
            if grounding_failed
            else (1.0 if grounding.is_abstained else grounding.support_ratio)
        )
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)

        yield (
            "citations",
            {
                "citations": [c.model_dump(mode="json") for c in final_citations],
                "grounding": grounding.model_dump(mode="json"),
            },
        )
        yield (
            "done",
            {
                "answer": final_answer,
                "route": final_route,
                "routing_reason": final_reason,
                "is_abstained": is_abstained,
                "confidence": final_conf,
                "latency_ms": LatencyBreakdown(
                    retrieval_ms=retrieval.retrieval_ms,
                    rerank_ms=retrieval.rerank_ms,
                    routing_ms=routing_ms,
                    inference_ms=llm_ms,
                    total_ms=total_ms,
                ).model_dump(mode="json"),
            },
        )

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: RouterMode = "auto_router",
    ) -> CascadeQAResponse:
        """Tiện ích gọi đồng bộ cho CLI / script đánh giá."""
        return asyncio.run(self.aanswer(question, top_k=top_k, mode=mode))


_GENERIC_BLOCK_RE = re.compile(r"^\[(\d+)\]\s*(?:[^\n]*)\n", re.MULTILINE)
_QUESTION_FALLBACK_RE = re.compile(
    r"(?:Câu hỏi|Question|Yêu cầu)\s*:\s*(.+?)(?:\n\n|\Z)", re.DOTALL
)


class OfflineGroundedAsyncLLMClient:
    """Async LLM client offline bám sát bằng chứng (không phụ thuộc cứng chuỗi template YAML)."""

    def __init__(
        self,
        segmenter: WordSegmenter,
        *,
        generator_cfg: GeneratorConfig | None = None,
    ) -> None:
        min_cov = generator_cfg.offline_min_query_coverage if generator_cfg else 0.45
        max_sent = generator_cfg.offline_max_sentences if generator_cfg else 3
        self._synth = GroundedExtractiveSynthesisBackend(
            segmenter=segmenter,
            min_query_coverage=min_cov,
            max_sentences=max_sent,
        )

    @staticmethod
    def _bundle_from_built_prompt(built_prompt: BuiltPrompt) -> PromptBundle:
        contexts = [
            ContextItem(
                index=src.index,
                parent_id=src.parent_id,
                doc_id=src.doc_id,
                section_path=src.hierarchy_path,
                is_table=src.has_table,
                char_start=src.start_char,
                char_end=src.end_char,
                text=src.text,
            )
            for src in built_prompt.sources
        ]
        return PromptBundle(
            question=built_prompt.question,
            system_prompt=built_prompt.system_prompt,
            user_prompt=built_prompt.user_prompt,
            full_prompt=built_prompt.full_prompt,
            contexts=contexts,
        )

    @staticmethod
    def _parse_prompt_bundle(messages: Sequence[ChatMessage]) -> PromptBundle:
        system_prompt = ""
        user_prompt = ""
        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            elif msg.role == "user":
                user_prompt = msg.content

        q_match = _QUESTION_FALLBACK_RE.search(user_prompt)
        if q_match:
            question = normalize_nfc(q_match.group(1).strip())
            context_region = user_prompt[: q_match.start()]
        else:
            paragraphs = [p.strip() for p in user_prompt.split("\n\n") if p.strip()]
            question = normalize_nfc(paragraphs[-1]) if paragraphs else normalize_nfc(user_prompt)
            context_region = "\n\n".join(paragraphs[:-1]) if len(paragraphs) > 1 else user_prompt

        matches = list(_GENERIC_BLOCK_RE.finditer(context_region))
        contexts: list[ContextItem] = []
        for idx, match in enumerate(matches):
            body_start = match.end()
            body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(context_region)
            body = normalize_nfc(context_region[body_start:body_end].strip())
            if not body:
                continue
            cit_idx = int(match.group(1))
            contexts.append(
                ContextItem(
                    index=cit_idx,
                    parent_id=f"src:p{cit_idx:04d}",
                    doc_id=f"src_{cit_idx}",
                    section_path="",
                    is_table="|" in body,
                    char_start=0,
                    char_end=len(body),
                    text=body,
                )
            )

        return PromptBundle(
            question=question or "câu hỏi",
            system_prompt=system_prompt or "system",
            user_prompt=user_prompt or "user",
            full_prompt=f"{system_prompt}\n\n{user_prompt}",
            contexts=contexts,
        )

    async def acomplete(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> str:
        bundle = self._parse_prompt_bundle(messages)
        return self._synth.generate(bundle, generator_cfg)

    async def astream(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> AsyncIterator[str]:
        full = await self.acomplete(messages, generator_cfg)
        words = full.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")

    async def astream_built_prompt(
        self,
        built_prompt: BuiltPrompt,
        generator_cfg: GeneratorConfig,
    ) -> AsyncIterator[str]:
        """Tổng hợp trực tiếp từ `BuiltPrompt` cấu trúc (bền vững khi tùy biến YAML template)."""
        bundle = self._bundle_from_built_prompt(built_prompt)
        full = await asyncio.to_thread(self._synth.generate, bundle, generator_cfg)
        words = full.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")


def resolve_default_async_llm_client(
    cfg: AppConfig,
    *,
    segmenter: WordSegmenter,
) -> AsyncLLMClientProtocol:
    """Tự chọn OpenAI-compatible Async LLM khi có cấu hình `.env`; mặc định dùng bản offline."""
    env = cfg.env
    if (
        cfg.base.project.environment != "local_smoke"
        and (env.llm_base_url or env.llm_api_key)
        and cfg.generation.generator.provider
        in ("openai_compatible", "groq", "gemini", "openai", "ollama")
    ):
        return OpenAICompatibleAsyncLLMClient.from_config(cfg)
    return OfflineGroundedAsyncLLMClient(
        segmenter=segmenter,
        generator_cfg=cfg.generation.generator,
    )

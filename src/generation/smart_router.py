"""Cascade Smart Router Combo 1: Early Abstention → Fast Path PhoBERT → LLM + Grounding."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig
from src.evaluation.logger import (
    CitationSpanLog,
    EvalLogRecord,
    LatencyBreakdown,
    RetrievedChunkLog,
    RouteType,
)
from src.generation.llm_client import AsyncLLMClientProtocol
from src.generation.prompt_builder import build_combo1_prompt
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

    async def aanswer(self, question: str, *, top_k: int | None = None) -> CascadeQAResponse:
        """Chạy trọn 3 chốt Cascade Smart Router và trả về `CascadeQAResponse`."""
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
        can_fast_path = (
            self.router_cfg.enabled and self.extractive_reader is not None and not needs_synthesis
        )
        routing_ms = round((time.perf_counter() - t_route) * 1000.0, 3)
        fallback_reason = "synthesis_query_rag" if needs_synthesis else "rag_default"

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
                total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
                return CascadeQAResponse(
                    question=q_nfc,
                    route="extractive",
                    routing_reason="fast_path_extractive_qa",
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

            if pred.is_unanswerable and not self.router_cfg.escalate_on_no_answer:
                total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
                return CascadeQAResponse(
                    question=q_nfc,
                    route="abstain",
                    routing_reason="extractive_no_answer",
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

        # BƯỚC 3 (Fallback Path): LLM Streaming + Span Grounding
        built_prompt = build_combo1_prompt(q_nfc, parents, self.generator_cfg)
        t_llm = time.perf_counter()
        chunks: list[str] = []
        async for delta in self.llm_client.astream(built_prompt.messages, self.generator_cfg):
            chunks.append(delta)
        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 3)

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
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Phát chuẩn 5 event SSE Combo 1: status, sources, token, citations, done."""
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
        can_fast_path = (
            self.router_cfg.enabled and self.extractive_reader is not None and not needs_synthesis
        )
        routing_ms = round((time.perf_counter() - t_route) * 1000.0, 3)
        fallback_reason = "synthesis_query_rag" if needs_synthesis else "rag_default"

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
                yield (
                    "status",
                    {
                        "stage": "routed",
                        "route": "extractive",
                        "reason": "fast_path_extractive_qa",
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
                        "routing_reason": "fast_path_extractive_qa",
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

            fallback_reason = (
                "fallback_after_extractive_no_answer"
                if pred.is_unanswerable
                else "fallback_after_extractive_low_confidence"
            )

        # Bước 3: Fallback LLM Streaming + Span Grounding
        yield ("status", {"stage": "routed", "route": "rag", "reason": fallback_reason})
        built_prompt = build_combo1_prompt(q_nfc, parents, self.generator_cfg)
        t_llm = time.perf_counter()
        chunks: list[str] = []
        async for delta in self.llm_client.astream(built_prompt.messages, self.generator_cfg):
            chunks.append(delta)
            yield ("token", {"delta": delta})
        llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 3)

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

    def answer(self, question: str, *, top_k: int | None = None) -> CascadeQAResponse:
        """Tiện ích gọi đồng bộ cho CLI / script đánh giá."""
        return asyncio.run(self.aanswer(question, top_k=top_k))

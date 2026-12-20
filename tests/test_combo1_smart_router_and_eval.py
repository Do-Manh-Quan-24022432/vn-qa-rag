"""Unit tests Combo 1 Milestone 4: Async LLM, PromptBuilder, SpanGrounder, Smart Router & Eval."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from src.config import load_config
from src.evaluation.logger import RegressionJSONLLogger
from src.evaluation.rag_eval import (
    Combo1RAGEvalCase,
    compute_percentile,
    evaluate_combo1_rag,
)
from src.extractive.predictor import ExtractivePrediction
from src.generation.llm_client import (
    MockAsyncLLMClient,
    OpenAICompatibleAsyncLLMClient,
    resolve_provider_base_url,
)
from src.generation.prompt_builder import build_combo1_prompt
from src.generation.smart_router import CascadeSmartRouter
from src.generation.span_grounder import SpanGrounder
from src.ingestion.docling_parser import DoclingDocumentParser
from src.ingestion.parent_child_chunker import ParentChildChunker, SQLiteParentDocstore
from src.ingestion.text_norm import create_word_segmenter
from src.retrieval.hybrid_retriever import (
    Combo1HybridRetriever,
    ExpandedParentResult,
    MockLexicalReranker,
)
from src.retrieval.qdrant_store import InMemoryQdrantChildStore, MockDenseEmbedder


class _MockExtractivePredictor:
    """Mock PhoBERT Extractive QA predictor ghi nhận số lần gọi và trả kết quả cấu hình sẵn."""

    def __init__(
        self,
        *,
        target_substring: str | None = None,
        confidence: float = 0.92,
        is_unanswerable: bool = False,
    ) -> None:
        self.target_substring = target_substring
        self.confidence = confidence
        self.is_unanswerable = is_unanswerable
        self.call_count = 0

    def extract(self, question: str, context: str, *, example_id: str) -> ExtractivePrediction:
        self.call_count += 1
        if (
            self.is_unanswerable
            or not self.target_substring
            or self.target_substring not in context
        ):
            return ExtractivePrediction(
                example_id=example_id,
                answer="",
                is_unanswerable=True,
                confidence=0.9,
                null_score=3.0,
                best_non_null_score=-1.0,
                score_diff=4.0,
            )
        start = context.index(self.target_substring)
        end = start + len(self.target_substring)
        return ExtractivePrediction(
            example_id=example_id,
            answer=self.target_substring,
            is_unanswerable=False,
            char_start=start,
            char_end=end,
            confidence=self.confidence,
            null_score=-2.0,
            best_non_null_score=3.0,
            best_non_null_answer=self.target_substring,
            best_non_null_char_start=start,
            best_non_null_char_end=end,
            score_diff=-5.0,
        )


def _sample_expanded_parents() -> list[ExpandedParentResult]:
    table_text = (
        "Khoản 1. Mức học bổng khuyến khích học tập:\n\n"
        "| Loại học bổng | Điểm TB học kỳ | Mức hưởng |\n"
        "| :--- | :---: | :--- |\n"
        "| Xuất sắc | Từ 3,60 trở lên | 120% mức học phí học kỳ |\n"
        "| Giỏi | Từ 3,20 đến dưới 3,60 | 110% mức học phí học kỳ |"
    )
    prose_text = (
        "Khoản 3. Sinh viên nộp đơn phúc khảo bài thi kết thúc học phần trong thời hạn "
        "7 ngày làm việc kể từ ngày công bố điểm."
    )
    return [
        ExpandedParentResult(
            parent_id="doc:p0001",
            doc_id="quy_che_mau",
            text=table_text,
            hierarchy_path="Chương III > Điều 5 > Khoản 1",
            page_no=2,
            has_table=True,
            start_char=500,
            end_char=500 + len(table_text),
            score=0.91,
            rank=1,
            matched_child_ids=["doc:p0001:c000"],
        ),
        ExpandedParentResult(
            parent_id="doc:p0002",
            doc_id="quy_che_mau",
            text=prose_text,
            hierarchy_path="Chương II > Điều 3 > Khoản 3",
            page_no=1,
            has_table=False,
            start_char=120,
            end_char=120 + len(prose_text),
            score=0.84,
            rank=2,
            matched_child_ids=["doc:p0002:c000"],
        ),
    ]


def test_async_openai_compatible_llm_client_providers_and_streaming(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    assert "groq.com" in resolve_provider_base_url("groq")
    assert "googleapis.com" in resolve_provider_base_url("gemini")
    assert "openai.com" in resolve_provider_base_url("openai")
    assert resolve_provider_base_url("ollama", "http://127.0.0.1:11434/v1/") == (
        "http://127.0.0.1:11434/v1"
    )

    built = build_combo1_prompt(
        "Mức học bổng Xuất sắc là bao nhiêu?",
        _sample_expanded_parents(),
        cfg.generation.generator,
    )
    assert "[1] Nguồn: quy_che_mau | Trang: 2 | Mục: Chương III > Điều 5 > Khoản 1" in (
        built.user_prompt
    )
    assert "Loại: Bảng biểu" in built.user_prompt

    async def _run() -> tuple[str, str]:
        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'data: {"choices":[{"delta":{"content":"Mức hưởng "}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":"120% học phí [1]."}}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, content=sse.encode("utf-8"))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Mức hưởng 120% học phí [1]."}}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            client = OpenAICompatibleAsyncLLMClient(
                base_url="https://api.groq.com/openai/v1",
                api_key="test-key",
                provider="groq",
                http_client=http_client,
            )
            full = await client.acomplete(built.messages, cfg.generation.generator)
            streamed_parts = [
                tok async for tok in client.astream(built.messages, cfg.generation.generator)
            ]
            return full, "".join(streamed_parts)

    full_ans, streamed_ans = asyncio.run(_run())
    assert full_ans == "Mức hưởng 120% học phí [1]."
    assert streamed_ans == "Mức hưởng 120% học phí [1]."


def test_span_grounder_extractive_path_sentence_fallback_and_validation(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    seg = create_word_segmenter(cfg.base.nlp, project_root=project_root)
    parents = _sample_expanded_parents()

    # 1. Grounding bằng PhoBERT Extractive predictor
    mock_ext = _MockExtractivePredictor(target_substring="120% mức học phí học kỳ", confidence=0.94)
    grounder_ext = SpanGrounder(
        cfg.generation.generator,
        cfg.generation.span_grounding,
        segmenter=seg,
        extractive_reader=mock_ext,
    )
    res_ext = grounder_ext.ground(
        "Mức hưởng học bổng loại Xuất sắc là bao nhiêu?",
        "Học bổng loại Xuất sắc hưởng 120% mức học phí học kỳ [1].",
        parents,
    )
    assert res_ext.is_valid is True
    assert res_ext.cited_ids == [1]
    span = res_ext.grounded_spans[0]
    assert span.grounding_method == "extractive_qa"
    assert parents[0].text[span.start_char : span.end_char] == "120% mức học phí học kỳ"
    assert span.global_start_char == parents[0].start_char + span.start_char

    # 2. Fallback đối khớp câu / dòng bảng tiếng Việt khi không dùng Extractive
    no_ext_cfg = cfg.generation.span_grounding.model_copy(
        update={"prefer_extractive_grounder": False}
    )
    grounder_fb = SpanGrounder(
        cfg.generation.generator,
        no_ext_cfg,
        segmenter=seg,
        extractive_reader=None,
    )
    res_fb = grounder_fb.ground(
        "So sánh mức học bổng Xuất sắc và thời hạn phúc khảo?",
        (
            "Học bổng loại Xuất sắc yêu cầu điểm từ 3,60 và hưởng 120% mức học phí học kỳ [1]. "
            "Thời hạn nộp đơn phúc khảo là 7 ngày làm việc [2]."
        ),
        parents,
    )
    assert res_fb.is_valid is True
    assert res_fb.cited_ids == [1, 2]
    assert len(res_fb.grounded_spans) == 2

    sp1, sp2 = res_fb.grounded_spans
    assert sp1.grounding_method == "vietnamese_sentence_match"
    assert "120% mức học phí học kỳ" in sp1.quote
    assert parents[0].text[sp1.start_char : sp1.end_char] == sp1.quote

    assert sp2.grounding_method == "vietnamese_sentence_match"
    assert "7 ngày làm việc" in sp2.quote
    assert parents[1].text[sp2.start_char : sp2.end_char] == sp2.quote

    # 3. Phát hiện chỉ số trích dẫn sai [9] và con số ảo giác 999%
    res_bad = grounder_fb.ground(
        "Mức học bổng?",
        "Học bổng hưởng 999% học phí [1][9].",
        parents,
    )
    assert res_bad.is_valid is False
    assert res_bad.invalid_citation_ids == [9]
    assert "999%" in res_bad.unsupported_numbers


def test_cascade_smart_router_all_three_branches_and_sse_events(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    reg_path = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
    parsed = DoclingDocumentParser(cfg.rag.docling).parse_file(reg_path)
    seg = create_word_segmenter(cfg.base.nlp, project_root=project_root)

    with SQLiteParentDocstore(tmp_path / "docstore.db") as docstore:
        chunked = ParentChildChunker(cfg.rag.chunking, docstore=docstore).chunk(parsed)
        retriever = Combo1HybridRetriever(
            cfg,
            docstore=docstore,
            segmenter=seg,
            embedder=MockDenseEmbedder(
                embedding_dim=cfg.rag.dense.embedding_dim,
                segmenter=seg,
                normalize=True,
            ),
            vector_store=InMemoryQdrantChildStore(distance=cfg.rag.qdrant.distance),
            reranker=MockLexicalReranker(seg),
        )
        retriever.index_chunked_documents([chunked])

        # --- NHÁNH 1: Early Abstention (max_rerank_score < min_rerank_score) ---
        mock_ext_1 = _MockExtractivePredictor(target_substring="7 ngày làm việc", confidence=0.95)
        mock_llm_1 = MockAsyncLLMClient("Không được gọi tới LLM [1].")
        router_1 = CascadeSmartRouter(
            cfg,
            retriever=retriever,
            llm_client=mock_llm_1,
            extractive_reader=mock_ext_1,
            segmenter=seg,
        )
        resp_abstain = router_1.answer("Lịch phóng tàu vũ trụ sao Hỏa năm 2099 là ngày nào?")
        assert resp_abstain.route == "abstain"
        assert resp_abstain.routing_reason == "early_abstention_low_rerank_score"
        assert resp_abstain.is_abstained is True
        assert mock_ext_1.call_count == 0
        assert mock_llm_1.call_count == 0

        # --- NHÁNH 2: Fast Path (PhoBERT Extractive QA vượt ngưỡng confidence) ---
        mock_ext_2 = _MockExtractivePredictor(target_substring="7 ngày làm việc", confidence=0.91)
        mock_llm_2 = MockAsyncLLMClient("Không được gọi tới LLM [1].")
        router_2 = CascadeSmartRouter(
            cfg,
            retriever=retriever,
            llm_client=mock_llm_2,
            extractive_reader=mock_ext_2,
            segmenter=seg,
        )
        q_fact = "Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần là bao nhiêu ngày?"
        resp_ext = router_2.answer(q_fact)
        assert resp_ext.route == "extractive"
        assert resp_ext.routing_reason == "fast_path_extractive_qa"
        assert mock_ext_2.call_count == 1
        assert mock_llm_2.call_count == 0
        assert "7 ngày làm việc" in resp_ext.answer
        cit = resp_ext.citations[0]
        assert parsed.markdown_content[cit.global_start_char : cit.global_end_char] == (
            "7 ngày làm việc"
        )

        # --- NHÁNH 3a: Fallback Path cho câu hỏi so sánh/tổng hợp + SSE 5 event ---
        mock_ext_3 = _MockExtractivePredictor(is_unanswerable=True)
        mock_llm_3 = MockAsyncLLMClient(
            "Học bổng loại Xuất sắc yêu cầu điểm từ 3,60 trở lên và hưởng 120% mức học phí học kỳ "
            "[1]. Học bổng loại Giỏi yêu cầu điểm từ 3,20 đến dưới 3,60 và hưởng 110% mức học phí "
            "học kỳ [1]."
        )
        router_3 = CascadeSmartRouter(
            cfg,
            retriever=retriever,
            llm_client=mock_llm_3,
            extractive_reader=mock_ext_3,
            segmenter=seg,
        )
        q_synth = "So sánh điều kiện và mức hưởng giữa học bổng loại Xuất sắc và loại Giỏi?"
        resp_rag = router_3.answer(q_synth)
        assert resp_rag.route == "rag"
        assert resp_rag.routing_reason == "synthesis_query_rag"
        assert mock_llm_3.call_count == 1
        assert resp_rag.grounding is not None and resp_rag.grounding.is_valid is True
        assert len(resp_rag.citations) == 1
        cit_rag = resp_rag.citations[0]
        assert parsed.markdown_content[cit_rag.global_start_char : cit_rag.global_end_char] == (
            cit_rag.quote
        )

        # --- NHÁNH 3b: Fallback khi Extractive trả độ tin cậy thấp ---
        mock_ext_low = _MockExtractivePredictor(target_substring="7 ngày làm việc", confidence=0.35)
        mock_llm_fb = MockAsyncLLMClient(
            "Sinh viên có quyền nộp đơn phúc khảo trong thời hạn 7 ngày làm việc [1]."
        )
        router_fb = CascadeSmartRouter(
            cfg,
            retriever=retriever,
            llm_client=mock_llm_fb,
            extractive_reader=mock_ext_low,
            segmenter=seg,
        )
        resp_fb = router_fb.answer(q_fact)
        assert resp_fb.route == "rag"
        assert resp_fb.routing_reason == "fallback_after_extractive_low_confidence"
        assert mock_ext_low.call_count >= 1
        assert mock_llm_fb.call_count == 1

        # Kiểm chứng luồng SSE 5 event Combo 1 (status, sources, token, citations, done)
        async def _collect_sse() -> list[tuple[str, dict[str, object]]]:
            return [ev async for ev in router_3.astream_events(q_synth)]

        events = asyncio.run(_collect_sse())
        names = [name for name, _ in events]
        assert names[0] == "status"
        assert "sources" in names
        assert "token" in names
        assert "citations" in names
        assert names[-1] == "done"

        # --- Đánh giá Combo 1 RAGAS + Abstention + Citation Precision + P50/P95 + JSONL ---
        eval_cases = [
            Combo1RAGEvalCase(
                sample_id="m4-01",
                question=q_fact,
                reference_answer="7 ngày làm việc",
                expected_targets=["Điều 3"],
                is_unanswerable=False,
            ),
            Combo1RAGEvalCase(
                sample_id="m4-02",
                question=q_synth,
                reference_answer="Xuất sắc 3,60 hưởng 120%; Giỏi 3,20 hưởng 110%.",
                expected_targets=["Điều 5"],
                is_unanswerable=False,
            ),
            Combo1RAGEvalCase(
                sample_id="m4-03",
                question="Lịch phóng tàu vũ trụ sao Hỏa năm 2099 là ngày nào?",
                reference_answer="",
                expected_targets=[],
                is_unanswerable=True,
            ),
        ]
        report = evaluate_combo1_rag(
            eval_cases,
            [resp_ext, resp_rag, resp_abstain],
            cfg,
            segmenter=seg,
            output_dir=tmp_path / "outputs" / "eval_logs",
            run_id="test_combo1_m4_eval",
        )
        assert report.num_samples == 3
        assert report.abstention_accuracy == pytest.approx(1.0)
        assert report.hallucination_rate == pytest.approx(0.0)
        assert report.faithfulness >= 0.85
        assert report.context_recall >= 0.80
        assert report.citation_precision >= 0.80
        assert report.routing.counts == {"extractive": 1, "rag": 1, "abstain": 1}
        assert sum(report.routing.ratios.values()) == pytest.approx(1.0, abs=1e-4)
        assert report.latency.p50_ms <= report.latency.p95_ms

        assert report.jsonl_log_path is not None
        log_file = Path(report.jsonl_log_path)
        assert log_file.is_file()
        records = RegressionJSONLLogger.read_records(log_file)
        assert len(records) == 3
        assert [r.metrics["cascade_route"] for r in records] == ["extractive", "rag", "abstain"]


def test_compute_percentile_p50_and_p95() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 100.0]
    assert compute_percentile(vals, 50.0) == pytest.approx(30.0)
    assert compute_percentile(vals, 95.0) == pytest.approx(88.0)
    assert compute_percentile([], 50.0) == 0.0

"""End-to-End Smoke Test Verifiable & Adaptive QA (Smart Router + Hallucination Eval) trên tiny."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_config
from src.evaluation.logger import RegressionJSONLLogger
from src.evaluation.rag_eval import (
    RAGEvalCase,
    compute_citation_precision_recall,
    evaluate_rag_responses,
)
from src.extractive.predictor import ExtractivePrediction
from src.generation.generator import GroundedExtractiveSynthesisBackend, VerifiableRAGGenerator
from src.generation.router import AdaptiveQARouter, SmokeHeuristicExtractiveReader
from src.ingestion.parser import load_markdown_document
from src.ingestion.text_utils import create_word_segmenter
from src.retrieval.hybrid import HybridRetriever, LexicalOverlapReranker


def test_end_to_end_verifiable_adaptive_qa_smoke_on_tiny(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    reg_path = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
    doc = load_markdown_document(reg_path)

    segmenter = create_word_segmenter(cfg.base.nlp, project_root=project_root)
    retriever = HybridRetriever(
        cfg,
        segmenter=segmenter,
        reranker=LexicalOverlapReranker(segmenter),
    )
    retriever.index_documents([doc])

    generator = VerifiableRAGGenerator(
        cfg,
        backend=GroundedExtractiveSynthesisBackend(segmenter=segmenter),
        segmenter=segmenter,
    )
    router = AdaptiveQARouter(
        cfg,
        retriever=retriever,
        generator=generator,
        extractive_reader=SmokeHeuristicExtractiveReader(segmenter),
    )

    cases = [
        RAGEvalCase(
            sample_id="e2e-01",
            question=(
                "Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần "
                "là bao nhiêu ngày làm việc?"
            ),
            reference_answer="7 ngày làm việc",
            expected_section_tags=["Điều 3"],
            is_unanswerable=False,
        ),
        RAGEvalCase(
            sample_id="e2e-02",
            question="So sánh điều kiện và mức hưởng giữa học bổng loại Xuất sắc và loại Giỏi?",
            reference_answer=(
                "Xuất sắc cần từ 3,60 và hưởng 120%; Giỏi cần từ 3,20 đến dưới 3,60 và hưởng 110%."
            ),
            expected_section_tags=["Điều 5"],
            is_unanswerable=False,
        ),
        RAGEvalCase(
            sample_id="e2e-03",
            question="Mức hỗ trợ tiền ký túc xá hàng tháng cho sinh viên năm nhất là bao nhiêu?",
            reference_answer="",
            expected_section_tags=[],
            is_unanswerable=True,
        ),
    ]

    responses = [router.answer(case.question) for case in cases]
    resp_ext, resp_rag, resp_abs = responses

    # 1. Câu hỏi tra cứu đơn -> đi nhánh Extractive QA kèm highlight chính xác từng ký tự
    assert resp_ext.route == "extractive"
    assert "7 ngày làm việc" in resp_ext.answer
    assert "[1]" in resp_ext.answer
    assert len(resp_ext.citations) == 1
    hl_start, hl_end = resp_ext.citations[0].highlight_spans[0]
    assert doc.content[hl_start:hl_end] == "7 ngày làm việc"

    # 2. Câu hỏi so sánh bảng biểu -> đi nhánh Hybrid RAG kèm trích dẫn hợp lệ
    assert resp_rag.route == "hybrid_rag"
    assert resp_rag.routing_reason == "synthesis_or_table_query"
    assert resp_rag.verification is not None and resp_rag.verification.is_valid is True
    assert "120%" in resp_rag.answer and "110%" in resp_rag.answer
    assert len(resp_rag.citations) >= 1
    assert resp_rag.prompt is not None

    # 3. Câu hỏi ngoài tài liệu -> từ chối trả lời (Abstain), không ảo giác
    assert resp_abs.route == "abstain"
    assert resp_abs.is_abstained is True
    assert resp_abs.answer == cfg.generation.generator.abstention_message

    # 4. Đánh giá Hallucination / Citation / RAG proxy & ghi Regression JSONL (Lớp 4)
    summary = evaluate_rag_responses(
        cases,
        responses,
        cfg,
        segmenter=segmenter,
        log_dir=tmp_path / "logs",
        run_id="e2e_m4_smoke",
    )
    assert summary.num_samples == 3
    assert summary.hallucination_rate == pytest.approx(0.0)
    assert summary.abstention_accuracy == pytest.approx(1.0)
    assert summary.mean_faithfulness >= 0.85
    assert summary.route_counts == {"extractive": 1, "hybrid_rag": 1, "abstain": 1}

    assert summary.log_path is not None
    records = RegressionJSONLLogger.read_records(Path(summary.log_path))
    assert len(records) == 3
    assert [r.route for r in records] == ["extractive", "hybrid_rag", "abstain"]
    assert all(r.config_hash == cfg.config_hash() for r in records)


def test_router_escalates_on_low_confidence_and_respects_no_answer_flag(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    doc = load_markdown_document(cfg.resolve_path(cfg.base.paths.tiny_regulation_path))

    segmenter = create_word_segmenter(cfg.base.nlp, project_root=project_root)
    retriever = HybridRetriever(
        cfg,
        segmenter=segmenter,
        reranker=LexicalOverlapReranker(segmenter),
    )
    retriever.index_documents([doc])
    generator = VerifiableRAGGenerator(
        cfg,
        backend=GroundedExtractiveSynthesisBackend(segmenter=segmenter),
        segmenter=segmenter,
    )

    class LowConfidenceReader:
        def extract(self, question: str, context: str, *, example_id: str) -> ExtractivePrediction:
            return ExtractivePrediction(
                example_id=example_id,
                answer="7 ngày",
                is_unanswerable=False,
                char_start=0,
                char_end=6,
                confidence=0.20,
                null_score=0.0,
                best_non_null_score=0.2,
                best_non_null_answer="7 ngày",
                best_non_null_char_start=0,
                best_non_null_char_end=6,
                score_diff=-0.2,
            )

    router_low = AdaptiveQARouter(
        cfg,
        retriever=retriever,
        generator=generator,
        extractive_reader=LowConfidenceReader(),
    )
    resp = router_low.answer("Thời hạn nộp đơn phúc khảo bài thi là bao nhiêu ngày làm việc?")
    assert resp.route == "hybrid_rag"
    assert resp.routing_reason == "escalated_from_extractive_low_confidence"

    class AlwaysNoAnswerReader:
        def extract(self, question: str, context: str, *, example_id: str) -> ExtractivePrediction:
            return ExtractivePrediction(
                example_id=example_id,
                answer="",
                is_unanswerable=True,
                confidence=0.95,
                null_score=4.0,
                best_non_null_score=-1.0,
                score_diff=5.0,
            )

    cfg_no_escalate = cfg.model_copy(
        update={
            "generation": cfg.generation.model_copy(
                update={
                    "router": cfg.generation.router.model_copy(
                        update={"escalate_on_no_answer": False}
                    )
                }
            )
        }
    )
    router_strict = AdaptiveQARouter(
        cfg_no_escalate,
        retriever=retriever,
        generator=generator,
        extractive_reader=AlwaysNoAnswerReader(),
    )
    resp_strict = router_strict.answer("Thời hạn nộp đơn phúc khảo bài thi?")
    assert resp_strict.route == "abstain"
    assert resp_strict.routing_reason == "extractive_no_answer"


def test_citation_precision_recall_unit() -> None:
    p, r = compute_citation_precision_recall([1, 2], [1, 3])
    assert p == pytest.approx(0.5)
    assert r == pytest.approx(0.5)
    assert compute_citation_precision_recall([], []) == (1.0, 1.0)
    assert compute_citation_precision_recall([], [1]) == (0.0, 0.0)

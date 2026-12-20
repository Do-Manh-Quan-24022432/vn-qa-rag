"""End-to-End Smoke Test tầng Ingestion + Hybrid Retrieval trên data/tiny/quy_che_dao_tao_mau.md."""

from __future__ import annotations

from pathlib import Path

from src.config import load_config
from src.evaluation.logger import (
    EvalLogRecord,
    LatencyBreakdown,
    RegressionJSONLLogger,
    RetrievedChunkLog,
)
from src.evaluation.retrieval_metrics import RetrievalQueryCase, compare_retrieval_methods
from src.ingestion.parser import load_markdown_document
from src.ingestion.text_utils import create_word_segmenter
from src.retrieval.hybrid import HybridRetriever, LexicalOverlapReranker


def test_end_to_end_hybrid_retrieval_smoke_on_tiny_regulation(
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

    num_parents, num_children = retriever.index_documents([doc])
    assert num_parents >= 6
    assert num_children >= num_parents

    # Tập 6 truy vấn phủ cả 3 Chương và cả 2 bảng Markdown trong quy chế mẫu
    queries = [
        (
            "rq-01",
            "Thời gian đào tạo chuẩn của chương trình cử nhân và tổng số tín chỉ tối thiểu?",
            "Điều 2",
        ),
        (
            "rq-02",
            "Thang điểm 10 từ 8,5 đến 10,0 quy đổi sang điểm chữ và điểm hệ 4 là gì?",
            "Điều 3",
        ),
        (
            "rq-03",
            "Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần là bao nhiêu ngày?",
            "Điều 3",
        ),
        (
            "rq-04",
            "Sinh viên bị buộc thôi học khi bị cảnh báo kết quả học tập bao nhiêu lần liên tiếp?",
            "Điều 4",
        ),
        (
            "rq-05",
            "Điều kiện điểm rèn luyện và mức hưởng học bổng khuyến khích học tập loại Xuất sắc?",
            "Điều 5",
        ),
        (
            "rq-06",
            "Sinh viên có hoàn cảnh khó khăn được nộp đơn gia hạn đóng học phí tối đa bao lâu?",
            "Điều 6",
        ),
    ]

    cases = [
        RetrievalQueryCase(query_id=qid, question=q, relevant_ids=[expected_dieu])
        for qid, q, expected_dieu in queries
    ]

    def _extract_dieu_tag(dieu: str | None) -> str:
        if not dieu:
            return ""
        return dieu.split(".", 1)[0].strip()

    modes = ("bm25", "dense", "hybrid_rrf", "hybrid_rerank")
    rankings_by_method: dict[str, dict[str, list[str]]] = {m: {} for m in modes}

    logger = RegressionJSONLLogger(tmp_path / "logs", "smoke_m3_retrieval")
    cfg_hash = cfg.config_hash()

    for qid, question, expected_dieu in queries:
        for mode in modes:
            parents = retriever.retrieve_parents_by_mode(question, mode, top_k=5)
            rankings_by_method[mode][qid] = [_extract_dieu_tag(p.metadata.dieu) for p in parents]

        full_out = retriever.retrieve(question, top_k=3, use_reranker=True)
        assert len(full_out.parents) >= 1

        # Mọi ParentChunk trả về đều có tọa độ cắt chính xác nguyên văn trên tài liệu gốc
        for p in full_out.parents:
            assert doc.content[p.char_start : p.char_end] == p.text
            assert len(p.matched_child_spans) >= 1

        # Khử trùng lặp ParentChunk
        parent_ids = [p.parent_id for p in full_out.parents]
        assert len(parent_ids) == len(set(parent_ids))

        top_tags = [_extract_dieu_tag(p.metadata.dieu) for p in full_out.parents]
        logger.log_record(
            EvalLogRecord(
                run_id="smoke_m3_retrieval",
                milestone="milestone_3_retrieval_smoke",
                config_hash=cfg_hash,
                sample_id=qid,
                question=question,
                retrieved_chunks=[
                    RetrievedChunkLog(
                        chunk_id=p.matched_child_ids[0],
                        parent_id=p.parent_id,
                        doc_id=p.doc_id,
                        rank=p.rank,
                        score=p.score,
                        text=p.text,
                    )
                    for p in full_out.parents
                ],
                route="hybrid_rag",
                prompt=None,
                answer="",
                latency_ms=LatencyBreakdown(
                    retrieval_ms=full_out.retrieval_ms,
                    rerank_ms=full_out.rerank_ms,
                    total_ms=round(full_out.retrieval_ms + full_out.rerank_ms, 3),
                ),
                metrics={"hit_at_3": float(expected_dieu in top_tags)},
            )
        )

    summaries = compare_retrieval_methods(cases, rankings_by_method, ks=(1, 3, 5))
    assert summaries["hybrid_rerank"].recall_at_k[3] >= 0.80
    assert summaries["hybrid_rerank"].mrr_at_k[3] >= 0.70

    logged = RegressionJSONLLogger.read_records(logger.log_path)
    assert len(logged) == len(queries)

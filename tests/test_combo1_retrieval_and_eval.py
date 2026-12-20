"""Unit & Smoke Tests Combo 1 Retrieval: BM25 save/load, Qdrant, RRF, Parent Expansion & Eval."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.config import Combo1RRFConfig, load_config
from src.evaluation.logger import RegressionJSONLLogger
from src.evaluation.retrieval_eval import (
    Combo1RetrievalBenchmarkCase,
    run_combo1_retrieval_benchmark,
)
from src.ingestion.docling_parser import DoclingDocumentParser
from src.ingestion.parent_child_chunker import (
    Combo1ChildChunk,
    Combo1ParentChunk,
    ParentChildChunker,
    SQLiteParentDocstore,
)
from src.ingestion.text_norm import create_word_segmenter
from src.retrieval.bm25_retriever import BM25Retriever, ChildSearchHit
from src.retrieval.hybrid_retriever import (
    BGEReranker,
    Combo1HybridRetriever,
    MockLexicalReranker,
    expand_hits_to_parents,
    fuse_rrf_candidates,
)
from src.retrieval.qdrant_store import (
    BGEEmbedder,
    InMemoryQdrantChildStore,
    MockDenseEmbedder,
    QdrantChildStore,
)


def _hit(
    chunk_id: str,
    parent_id: str,
    rank: int,
    score: float,
    source: str,
    offset: int = 0,
) -> ChildSearchHit:
    return ChildSearchHit(
        chunk_id=chunk_id,
        parent_id=parent_id,
        doc_id="doc1",
        text=f"Nội dung {chunk_id}",
        hierarchy_path="Chương I > Điều 1",
        page_no=1,
        has_table=False,
        char_offset_in_parent=offset,
        start_char=offset,
        end_char=offset + 10,
        score=score,
        rank=rank,
        source=source,  # type: ignore[arg-type]
    )


def test_bm25_retriever_uses_text_norm_and_roundtrips_json_index(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    seg = create_word_segmenter(cfg.base.nlp, project_root=project_root)

    chunks = [
        Combo1ChildChunk(
            chunk_id="c1",
            parent_id="p1",
            doc_id="d1",
            text="Sinh viên nộp đơn phúc khảo bài thi trong thời hạn 7 ngày làm việc.",
            hierarchy_path="Chương II > Điều 3 > Khoản 3",
            page_no=1,
            has_table=False,
            char_offset_in_parent=0,
            start_char=0,
            end_char=67,
        ),
        Combo1ChildChunk(
            chunk_id="c2",
            parent_id="p2",
            doc_id="d1",
            text="Học bổng loại Xuất sắc hưởng 120% mức học phí học kỳ.",
            hierarchy_path="Chương III > Điều 5 > Khoản 1",
            page_no=1,
            has_table=True,
            char_offset_in_parent=0,
            start_char=100,
            end_char=153,
        ),
    ]

    bm25 = BM25Retriever(cfg.rag.bm25, cfg.base.nlp, segmenter=seg)
    assert bm25.fit(chunks) == 2

    idx_path = bm25.save(tmp_path / "bm25_index.json")
    loaded = BM25Retriever.load(idx_path, cfg.rag.bm25, cfg.base.nlp, segmenter=seg)

    q_nfc = "Thời hạn nộp đơn phúc khảo bài thi là bao nhiêu ngày?"
    q_nfd = unicodedata.normalize("NFD", q_nfc)

    hits_orig = bm25.search(q_nfc)
    hits_loaded_nfc = loaded.search(q_nfc)
    hits_loaded_nfd = loaded.search(q_nfd)

    assert hits_orig[0].chunk_id == "c1"
    assert hits_loaded_nfc == hits_orig
    assert hits_loaded_nfd == hits_orig


def test_qdrant_child_store_payload_and_lazy_model_guards(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    class FakeModels:
        class Distance:
            COSINE = "Cosine"
            DOT = "Dot"
            EUCLID = "Euclid"

        class VectorParams:
            def __init__(self, size: int, distance: str) -> None:
                self.size = size
                self.distance = distance

        class PointStruct:
            def __init__(self, id: str, vector: list[float], payload: dict[str, Any]) -> None:
                self.id = id
                self.vector = vector
                self.payload = payload

        class MatchValue:
            def __init__(self, value: Any) -> None:
                self.value = value

        class FieldCondition:
            def __init__(self, key: str, match: Any) -> None:
                self.key = key
                self.match = match

        class Filter:
            def __init__(self, must: list[Any]) -> None:
                self.must = must

        class FilterSelector:
            def __init__(self, filter: Any) -> None:
                self.filter = filter

    class FakeClient:
        def __init__(self) -> None:
            self.created: dict[str, Any] = {}
            self.points: dict[str, Any] = {}
            self.upsert_batch_sizes: list[int] = []

        def collection_exists(self, collection_name: str) -> bool:
            return collection_name in self.created

        def create_collection(self, collection_name: str, vectors_config: Any) -> None:
            self.created[collection_name] = vectors_config

        def upsert(self, collection_name: str, points: list[Any]) -> None:
            self.upsert_batch_sizes.append(len(points))
            for pt in points:
                self.points[pt.id] = pt

        def delete(self, collection_name: str, points_selector: Any) -> None:
            must = points_selector.filter.must
            to_delete = [
                pid
                for pid, pt in self.points.items()
                if all(pt.payload.get(cond.key) == cond.match.value for cond in must)
            ]
            for pid in to_delete:
                self.points.pop(pid, None)

        def count(self, collection_name: str, exact: bool = True) -> Any:
            return SimpleNamespace(count=len(self.points))

        def query_points(self, collection_name: str, query: list[float], limit: int) -> Any:
            scored = []
            for pt in self.points.values():
                dot = sum(a * b for a, b in zip(query, pt.vector, strict=True))
                scored.append(SimpleNamespace(score=dot, payload=pt.payload))
            scored.sort(key=lambda item: -item.score)
            return SimpleNamespace(points=scored[:limit])

    fake_client = FakeClient()
    store = QdrantChildStore(
        cfg.rag.qdrant,
        embedding_dim=4,
        client=fake_client,
        models_module=FakeModels,
    )
    chunks = [
        Combo1ChildChunk(
            chunk_id=f"d:p0:c{i}",
            parent_id="d:p0",
            doc_id="d",
            text=f"Bảng học bổng khuyến khích mục {i}",
            hierarchy_path="Chương III > Điều 5",
            page_no=2,
            has_table=True,
            char_offset_in_parent=12 + i,
            start_char=112 + i,
            end_char=138 + i,
        )
        for i in range(3)
    ] + [
        Combo1ChildChunk(
            chunk_id=f"other:p0:c{i}",
            parent_id="other:p0",
            doc_id="other_doc",
            text=f"Quy định khác mục {i}",
            hierarchy_path="Chương I > Điều 1",
            page_no=1,
            has_table=False,
            char_offset_in_parent=0,
            start_char=0,
            end_char=20,
        )
        for i in range(2)
    ]
    vecs = [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.8, 0.2, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.9, 0.1, 0.0],
    ]
    assert store.upsert_children(chunks, vecs, batch_size=2) == 5
    assert fake_client.upsert_batch_sizes == [2, 2, 1]
    assert store.count() == 5

    hits = store.search([1.0, 0.0, 0.0, 0.0], top_k=1)
    assert hits[0].parent_id == "d:p0"
    assert hits[0].hierarchy_path == "Chương III > Điều 5"
    assert hits[0].page_no == 2
    assert hits[0].has_table is True
    assert hits[0].char_offset_in_parent == 12

    # Kiểm chứng delete_by_doc_id thật trên QdrantChildStore (Filter/FieldCondition/FilterSelector)
    store.delete_by_doc_id("d")
    assert store.count() == 2
    remaining = store.search([0.0, 1.0, 0.0, 0.0], top_k=5)
    assert len(remaining) == 2
    assert all(h.doc_id == "other_doc" for h in remaining)

    # Xác nhận không tải bge-m3 / bge-reranker-v2-m3 âm thầm khi chưa cài sentence-transformers
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="BAAI/bge-m3"):
            BGEEmbedder(cfg.rag.dense).embed_query("test")
        with pytest.raises(RuntimeError, match="BAAI/bge-reranker-v2-m3"):
            BGEReranker(cfg.rag.reranker).rerank("test", [("c1", "văn bản")], top_k=1)


def test_rrf_formula_exact_k60() -> None:
    bm25_hits = [
        _hit("c1", "p1", rank=1, score=9.0, source="bm25"),
        _hit("c2", "p2", rank=2, score=7.0, source="bm25"),
    ]
    dense_hits = [
        _hit("c2", "p2", rank=1, score=0.92, source="dense"),
        _hit("c3", "p3", rank=2, score=0.81, source="dense"),
    ]
    rrf_cfg = Combo1RRFConfig(k=60, bm25_weight=0.5, dense_weight=0.5, top_n=3)

    fused = fuse_rrf_candidates(bm25_hits, dense_hits, rrf_cfg)
    assert [h.chunk_id for h in fused] == ["c2", "c1", "c3"]
    assert fused[0].score == pytest.approx(0.5 / 62 + 0.5 / 61, abs=1e-6)
    assert fused[1].score == pytest.approx(0.5 / 61, abs=1e-6)
    assert fused[2].score == pytest.approx(0.5 / 62, abs=1e-6)
    assert all(h.source == "rrf" for h in fused)


def test_parent_expansion_deduplicates_children_and_keeps_highest_score(tmp_path: Path) -> None:
    with SQLiteParentDocstore(tmp_path / "docstore.db") as docstore:
        docstore.upsert_parents(
            [
                Combo1ParentChunk(
                    parent_id="p1",
                    doc_id="doc1",
                    text="Nội dung đầy đủ Parent 1 có bảng biểu.",
                    hierarchy_path="Chương II > Điều 3",
                    page_no=1,
                    has_table=True,
                    start_char=0,
                    end_char=38,
                ),
                Combo1ParentChunk(
                    parent_id="p2",
                    doc_id="doc1",
                    text="Nội dung đầy đủ Parent 2.",
                    hierarchy_path="Chương III > Điều 5",
                    page_no=2,
                    has_table=False,
                    start_char=50,
                    end_char=75,
                ),
            ]
        )
        hits = [
            _hit("c1a", "p1", rank=1, score=0.40, source="reranker", offset=0),
            _hit("c2a", "p2", rank=2, score=0.80, source="reranker", offset=5),
            _hit("c1b", "p1", rank=3, score=0.95, source="reranker", offset=12),
            _hit("c1c", "p1", rank=4, score=0.70, source="reranker", offset=24),
        ]

        parents = expand_hits_to_parents(hits, docstore, top_k=5)
        assert [p.parent_id for p in parents] == ["p1", "p2"]
        assert parents[0].score == pytest.approx(0.95)
        assert parents[0].matched_child_ids == ["c1a", "c1b", "c1c"]
        assert parents[0].matched_child_offsets_in_parent == [0, 12, 24]
        assert parents[0].has_table is True
        assert parents[1].score == pytest.approx(0.80)


def test_combo1_smoke_benchmark_on_tiny_regulation(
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
        num_p, num_c = retriever.index_chunked_documents([chunked])
        assert num_p >= 6 and num_c >= num_p

        cases = [
            Combo1RetrievalBenchmarkCase(
                query_id="c1-q1",
                question=(
                    "Thời gian đào tạo chuẩn của chương trình cử nhân và tổng tín chỉ tối thiểu?"
                ),
                relevant_targets=["Điều 2"],
            ),
            Combo1RetrievalBenchmarkCase(
                query_id="c1-q2",
                question="Thang điểm 10 từ 8,5 đến 10,0 quy đổi sang điểm chữ và điểm hệ 4 là gì?",
                relevant_targets=["Điều 3"],
            ),
            Combo1RetrievalBenchmarkCase(
                query_id="c1-q3",
                question="Thời hạn nộp đơn phúc khảo bài thi kết thúc học phần là bao nhiêu ngày?",
                relevant_targets=["Điều 3"],
            ),
            Combo1RetrievalBenchmarkCase(
                query_id="c1-q4",
                question=(
                    "Sinh viên bị buộc thôi học khi bị cảnh báo kết quả học tập bao nhiêu lần?"
                ),
                relevant_targets=["Điều 4"],
            ),
            Combo1RetrievalBenchmarkCase(
                query_id="c1-q5",
                question="Điều kiện điểm rèn luyện và mức hưởng học bổng loại Xuất sắc?",
                relevant_targets=["Điều 5"],
            ),
            Combo1RetrievalBenchmarkCase(
                query_id="c1-q6",
                question=(
                    "Sinh viên có hoàn cảnh khó khăn được gia hạn đóng học phí tối đa bao lâu?"
                ),
                relevant_targets=["Điều 6"],
            ),
        ]

        report = run_combo1_retrieval_benchmark(
            retriever,
            cases,
            cfg,
            output_dir=tmp_path / "outputs" / "eval_logs",
            run_id="smoke_combo1_m3",
        )

        assert set(report.summaries.keys()) == {"bm25", "dense", "hybrid_rrf", "hybrid_rerank"}
        assert report.summaries["hybrid_rerank"].recall_at_k[3] >= 0.80
        assert report.summaries["hybrid_rerank"].mrr_at_k[3] >= 0.70

        # Kiểm tra bảng Markdown và tệp JSONL đầu ra
        assert "| `hybrid_rerank` |" in report.markdown_table
        assert "Recall@1" in report.markdown_table and "NDCG@5" in report.markdown_table
        assert report.jsonl_log_path is not None and Path(report.jsonl_log_path).is_file()
        assert (
            report.markdown_report_path is not None and Path(report.markdown_report_path).is_file()
        )

        records = RegressionJSONLLogger.read_records(Path(report.jsonl_log_path))
        assert len(records) == 4 * len(cases)

        # Kiểm tra Early Abstention với truy vấn hoàn toàn ngoài miền
        oos = retriever.retrieve("Lịch phóng tàu vũ trụ sao Hỏa năm 2099", mode="hybrid_rerank")
        assert oos.early_abstention_triggered is True

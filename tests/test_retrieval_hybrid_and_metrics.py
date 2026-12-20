"""Unit tests cho BM25 tiếng Việt, Dense/Qdrant, RRF fusion và chỉ số Recall@k/MRR@k/NDCG@k."""

from __future__ import annotations

import math
import unicodedata
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.config import (
    BM25Config,
    DenseConfig,
    HybridConfig,
    NLPConfig,
    QdrantConfig,
    RerankerConfig,
)
from src.evaluation.retrieval_metrics import (
    RetrievalQueryCase,
    compare_retrieval_methods,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from src.ingestion.chunker import ChildChunk
from src.ingestion.parser import SectionMetadata
from src.ingestion.text_utils import PyviWordSegmenter
from src.retrieval.bm25 import RetrievedCandidate, VietnameseBM25Index
from src.retrieval.dense import (
    DenseRetriever,
    HashedNgramDenseEmbedder,
    InMemoryVectorStore,
    QdrantVectorStore,
    SentenceTransformerEmbedder,
)
from src.retrieval.hybrid import CrossEncoderReranker, reciprocal_rank_fusion


def _make_child(chunk_id: str, parent_id: str, text: str, section_path: str = "") -> ChildChunk:
    return ChildChunk(
        chunk_id=chunk_id,
        parent_id=parent_id,
        doc_id="doc1",
        text=text,
        char_start=0,
        char_end=len(text),
        metadata=SectionMetadata(doc_id="doc1", section_path=section_path),
    )


def test_vietnamese_bm25_nfc_parity_and_ranking() -> None:
    segmenter = PyviWordSegmenter()
    bm25 = VietnameseBM25Index(
        BM25Config(k1=1.5, b=0.75, top_k=5), NLPConfig(), segmenter=segmenter
    )
    chunks = [
        _make_child("c1", "p1", "Sinh viên nộp đơn phúc khảo bài thi trong 7 ngày làm việc."),
        _make_child("c2", "p2", "Học bổng loại Xuất sắc hưởng 120% mức học phí học kỳ."),
        _make_child(
            "c3", "p3", "Sinh viên hoàn cảnh khó khăn được gia hạn học phí tối đa 30 ngày."
        ),
    ]
    assert bm25.fit(chunks) == 3

    q_nfc = "Thời hạn nộp đơn phúc khảo bài thi là bao lâu?"
    q_nfd = unicodedata.normalize("NFD", q_nfc)
    res_nfc = bm25.search(q_nfc)
    res_nfd = bm25.search(q_nfd)

    assert res_nfc[0].chunk_id == "c1"
    assert res_nfc == res_nfd


def test_hashed_embedder_and_in_memory_vector_store_distances() -> None:
    segmenter = PyviWordSegmenter()
    embedder = HashedNgramDenseEmbedder(embedding_dim=128, segmenter=segmenter, normalize=True)
    vec = embedder.embed_query("Học bổng khuyến khích học tập")
    assert len(vec) == 128
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)

    chunks = [
        _make_child("c1", "p1", "Học bổng khuyến khích học tập loại Giỏi mức 110% học phí."),
        _make_child("c2", "p2", "Cảnh báo kết quả học tập 2 lần liên tiếp bị buộc thôi học."),
    ]
    for dist in ("Cosine", "Dot", "Euclid"):
        store = InMemoryVectorStore(distance=dist)  # type: ignore[arg-type]
        retriever = DenseRetriever(
            embedder,
            store,
            DenseConfig(
                model_name="fake",
                embedding_dim=128,
                batch_size=8,
                normalize_embeddings=True,
                top_k=2,
            ),
        )
        assert retriever.index_chunks(chunks) == 2
        hits = retriever.search("Mức hưởng học bổng loại Giỏi")
        assert hits[0].chunk_id == "c1"


def test_qdrant_vector_store_adapter_with_fake_client() -> None:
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

    class FakeQdrantClient:
        def __init__(self) -> None:
            self.collections: set[str] = set()
            self.points: dict[str, Any] = {}

        def collection_exists(self, collection_name: str) -> bool:
            return collection_name in self.collections

        def create_collection(self, collection_name: str, vectors_config: Any) -> None:
            self.collections.add(collection_name)

        def upsert(self, collection_name: str, points: list[Any]) -> None:
            for pt in points:
                self.points[pt.id] = pt

        def count(self, collection_name: str, exact: bool = True) -> Any:
            return SimpleNamespace(count=len(self.points))

        def query_points(self, collection_name: str, query: list[float], limit: int) -> Any:
            scored = []
            for pt in self.points.values():
                dot = sum(a * b for a, b in zip(query, pt.vector, strict=True))
                scored.append(SimpleNamespace(score=dot, payload=pt.payload))
            scored.sort(key=lambda item: -item.score)
            return SimpleNamespace(points=scored[:limit])

    q_cfg = QdrantConfig(
        mode="local",
        local_path="qdrant_local",
        url="http://localhost:6333",
        collection_name="test_coll",
        distance="Cosine",
    )
    fake_client = FakeQdrantClient()
    store = QdrantVectorStore(q_cfg, embedding_dim=2, client=fake_client)
    store._models = FakeModels

    chunks = [
        _make_child("c1", "p1", "Đoạn 1"),
        _make_child("c2", "p2", "Đoạn 2"),
    ]
    assert store.upsert(chunks, [[1.0, 0.0], [0.0, 1.0]]) == 2
    assert store.count() == 2
    hits = store.search([0.9, 0.1], top_k=2)
    assert hits[0].chunk_id == "c1"
    assert hits[0].rank == 1


def test_heavy_rag_adapters_report_clear_error_when_uninstalled() -> None:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        emb = SentenceTransformerEmbedder(
            DenseConfig(
                model_name="BAAI/bge-m3",
                embedding_dim=1024,
                batch_size=8,
                normalize_embeddings=True,
                top_k=5,
            )
        )
        with pytest.raises(RuntimeError, match="sentence-transformers"):
            emb.embed_query("test")

        reranker = CrossEncoderReranker(
            RerankerConfig(
                enabled=True,
                model_name="BAAI/bge-reranker-v2-m3",
                top_k=5,
                min_score=0.1,
            )
        )
        with pytest.raises(RuntimeError, match="sentence-transformers"):
            reranker.rerank("test", [("c1", "doc")], top_k=1)


def test_reciprocal_rank_fusion_exact_math() -> None:
    bm25 = [
        RetrievedCandidate(
            chunk_id="c1", parent_id="p1", doc_id="d", score=5.0, rank=1, source="bm25"
        ),
        RetrievedCandidate(
            chunk_id="c2", parent_id="p2", doc_id="d", score=3.0, rank=2, source="bm25"
        ),
    ]
    dense = [
        RetrievedCandidate(
            chunk_id="c2", parent_id="p2", doc_id="d", score=0.9, rank=1, source="dense"
        ),
        RetrievedCandidate(
            chunk_id="c3", parent_id="p3", doc_id="d", score=0.7, rank=2, source="dense"
        ),
    ]
    cfg = HybridConfig(
        fusion_method="rrf", rrf_k=60, bm25_weight=0.5, dense_weight=0.5, rrf_top_n=3
    )

    fused = reciprocal_rank_fusion(bm25, dense, cfg)
    assert [c.chunk_id for c in fused] == ["c2", "c1", "c3"]
    expected_c2 = 0.5 / (60 + 2) + 0.5 / (60 + 1)
    assert fused[0].score == pytest.approx(expected_c2, abs=1e-6)


def test_retrieval_metrics_recall_mrr_ndcg_exact() -> None:
    retrieved = ["p9", "p2", "p5", "p2"]  # Có phần tử trùng lặp p2
    relevant = ["p2", "p5"]

    assert recall_at_k(retrieved, relevant, 1) == pytest.approx(0.0)
    assert recall_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(1.0)

    assert reciprocal_rank_at_k(retrieved, relevant, 1) == pytest.approx(0.0)
    assert reciprocal_rank_at_k(retrieved, relevant, 3) == pytest.approx(0.5)

    # Top-3 sau khử trùng: [p9 (0), p2 (1), p5 (1)]
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert ndcg_at_k(retrieved, relevant, 3) == pytest.approx(expected_dcg / expected_idcg)

    cases = [
        RetrievalQueryCase(query_id="q1", question="Câu 1", relevant_ids=["p2"]),
        RetrievalQueryCase(query_id="q2", question="Câu 2", relevant_ids=["p4"]),
    ]
    summary = compare_retrieval_methods(
        cases,
        {
            "bm25": {"q1": ["p2", "p1"], "q2": ["p1", "p4"]},
            "hybrid": {"q1": ["p2", "p1"], "q2": ["p4", "p1"]},
        },
        ks=(1, 2),
    )
    assert summary["bm25"].mrr_at_k[2] == pytest.approx(0.75)
    assert summary["hybrid"].recall_at_k[1] == pytest.approx(1.0)
    assert summary["hybrid"].mrr_at_k[1] == pytest.approx(1.0)

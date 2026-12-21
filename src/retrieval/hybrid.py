"""Hybrid Retrieval: hợp nhất BM25 + Dense bằng RRF, Cross-Encoder Reranker và gom ParentChunk."""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from src.config import AppConfig, HybridConfig, RerankerConfig
from src.ingestion.chunker import ChildChunk, ChunkedDocument, ParentChunk, chunk_document
from src.ingestion.parser import Document, SectionMetadata
from src.ingestion.text_utils import (
    WordSegmenter,
    create_word_segmenter,
    normalize_nfc,
    tokenize_for_bm25,
)
from src.retrieval.bm25 import RetrievedCandidate, VietnameseBM25Index
from src.retrieval.dense import (
    DenseEmbedderProtocol,
    DenseRetriever,
    HashedNgramDenseEmbedder,
    InMemoryVectorStore,
    VectorStoreProtocol,
)


class RetrievedParent(BaseModel):
    """ParentChunk sau khi hợp nhất & rerank, kèm tọa độ các child chunk khớp để highlight UI."""

    model_config = ConfigDict(extra="forbid")

    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    metadata: SectionMetadata
    score: float
    rank: int = Field(ge=1)
    matched_child_ids: list[str] = Field(default_factory=list)
    matched_child_spans: list[tuple[int, int]] = Field(default_factory=list)


class HybridRetrievalOutput(BaseModel):
    """Đầu ra đầy đủ của tầng Hybrid Retrieval kèm độ trễ từng bước cho log hồi quy."""

    model_config = ConfigDict(extra="forbid")

    query: str
    bm25_candidates: list[RetrievedCandidate] = Field(default_factory=list)
    dense_candidates: list[RetrievedCandidate] = Field(default_factory=list)
    rrf_candidates: list[RetrievedCandidate] = Field(default_factory=list)
    parents: list[RetrievedParent] = Field(default_factory=list)
    retrieval_ms: float = Field(default=0.0, ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)


@runtime_checkable
class RerankerProtocol(Protocol):
    """Giao diện chuẩn cho Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3` hoặc bản offline)."""

    def rerank(
        self,
        query: str,
        passages: Sequence[tuple[str, str]],
        *,
        top_k: int,
    ) -> list[tuple[str, float]]:
        """Trả về danh sách `(passage_id, score)` đã sắp xếp giảm dần theo độ liên quan."""
        ...


class CrossEncoderReranker:
    """Reranker dùng `sentence_transformers.CrossEncoder` (mặc định `BAAI/bge-reranker-v2-m3`)."""

    def __init__(self, reranker_cfg: RerankerConfig, *, device: str | None = None) -> None:
        self.cfg = reranker_cfg
        self._device = device
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "Gói `sentence-transformers` chưa được cài đặt cho CrossEncoderReranker. "
                    "Hãy chạy trên Google Colab hoặc xác nhận trước khi cài `uv sync --extra rag`."
                ) from exc
            self._model = CrossEncoder(self.cfg.model_name, device=self._device)
        return self._model

    def rerank(
        self,
        query: str,
        passages: Sequence[tuple[str, str]],
        *,
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not passages or top_k <= 0:
            return []
        model = self._load_model()
        q_nfc = normalize_nfc(query)
        pairs = [(q_nfc, normalize_nfc(text)) for _, text in passages]
        raw_scores = model.predict(pairs)
        ranked = sorted(
            ((pid, float(sc)) for (pid, _), sc in zip(passages, raw_scores, strict=True)),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:top_k]


class LexicalOverlapReranker:
    """Reranker xác định offline cho CPU Smoke Test, chấm theo độ phủ từ ghép & cụm từ."""

    def __init__(self, segmenter: WordSegmenter) -> None:
        self.segmenter = segmenter

    def rerank(
        self,
        query: str,
        passages: Sequence[tuple[str, str]],
        *,
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not passages or top_k <= 0:
            return []

        q_tokens = tokenize_for_bm25(query, self.segmenter, lowercase=True, strip_punctuation=True)
        q_set = set(q_tokens)
        if not q_set:
            return [(pid, 0.0) for pid, _ in passages[:top_k]]

        q_bigrams = set(itertools.pairwise(q_tokens))
        scored: list[tuple[str, float]] = []

        for pid, text in passages:
            p_tokens = tokenize_for_bm25(
                text, self.segmenter, lowercase=True, strip_punctuation=True
            )
            p_set = set(p_tokens)
            token_cov = len(q_set & p_set) / len(q_set)

            bigram_cov = 0.0
            if q_bigrams:
                p_bigrams = set(itertools.pairwise(p_tokens))
                bigram_cov = len(q_bigrams & p_bigrams) / len(q_bigrams)

            score = 0.75 * token_cov + 0.25 * bigram_cov
            scored.append((pid, round(score, 6)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


def reciprocal_rank_fusion(
    bm25_results: Sequence[RetrievedCandidate],
    dense_results: Sequence[RetrievedCandidate],
    hybrid_cfg: HybridConfig,
) -> list[RetrievedCandidate]:
    """Hợp nhất ứng viên BM25 và Dense bằng Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = defaultdict(float)
    meta_by_chunk: dict[str, RetrievedCandidate] = {}

    rrf_k = hybrid_cfg.rrf_k
    for cand in bm25_results:
        scores[cand.chunk_id] += hybrid_cfg.bm25_weight / (rrf_k + cand.rank)
        meta_by_chunk.setdefault(cand.chunk_id, cand)

    for cand in dense_results:
        scores[cand.chunk_id] += hybrid_cfg.dense_weight / (rrf_k + cand.rank)
        meta_by_chunk.setdefault(cand.chunk_id, cand)

    ranked_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    return [
        RetrievedCandidate(
            chunk_id=cid,
            parent_id=meta_by_chunk[cid].parent_id,
            doc_id=meta_by_chunk[cid].doc_id,
            score=round(scores[cid], 6),
            rank=idx,
            source="rrf",
        )
        for idx, cid in enumerate(ranked_ids[: hybrid_cfg.rrf_top_n], start=1)
    ]


class HybridRetriever:
    """Pipeline truy hồi lai trọn gói: Parent-Child Index -> BM25 + Dense -> RRF -> Reranker."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        segmenter: WordSegmenter | None = None,
        embedder: DenseEmbedderProtocol | None = None,
        vector_store: VectorStoreProtocol | None = None,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self.cfg = cfg
        self.segmenter = segmenter or create_word_segmenter(
            cfg.base.nlp, project_root=cfg.project_root
        )
        self.bm25 = VietnameseBM25Index(
            cfg.retrieval.bm25,
            cfg.base.nlp,
            segmenter=self.segmenter,
        )

        active_embedder = embedder or HashedNgramDenseEmbedder(
            embedding_dim=cfg.retrieval.dense.embedding_dim,
            segmenter=self.segmenter,
            normalize=cfg.retrieval.dense.normalize_embeddings,
        )
        active_store = vector_store or InMemoryVectorStore(distance=cfg.retrieval.qdrant.distance)
        self.dense = DenseRetriever(active_embedder, active_store, cfg.retrieval.dense)
        self.reranker: RerankerProtocol | None = reranker

        self._parents: dict[str, ParentChunk] = {}
        self._children: dict[str, ChildChunk] = {}

    @property
    def num_parents(self) -> int:
        return len(self._parents)

    @property
    def num_children(self) -> int:
        return len(self._children)

    def get_parent(self, parent_id: str) -> ParentChunk:
        return self._parents[parent_id]

    def index_chunked_documents(self, chunked_docs: Sequence[ChunkedDocument]) -> tuple[int, int]:
        """Lập chỉ mục đồng thời BM25 và Dense Vector Store từ các tài liệu đã chia chunk."""
        all_parents: list[ParentChunk] = []
        all_children: list[ChildChunk] = []
        for cd in chunked_docs:
            all_parents.extend(cd.parents)
            all_children.extend(cd.children)

        self._parents = {p.parent_id: p for p in all_parents}
        self._children = {c.chunk_id: c for c in all_children}

        self.bm25.fit(all_children)
        self.dense.index_chunks(all_children)
        return len(all_parents), len(all_children)

    def index_documents(self, documents: Sequence[Document]) -> tuple[int, int]:
        """Chạy trọn quy trình Ingestion (table-aware + Parent-Child) rồi lập chỉ mục lai."""
        chunked_docs = [chunk_document(doc, self.cfg.retrieval.ingestion) for doc in documents]
        return self.index_chunked_documents(chunked_docs)

    def _candidates_to_parents(
        self,
        candidates: Sequence[RetrievedCandidate],
        *,
        top_k: int,
    ) -> list[RetrievedParent]:
        """Ánh xạ và khử trùng lặp child candidates về ParentChunk, giữ thứ tự điểm cao nhất."""
        best_score: dict[str, float] = {}
        matched_ids: dict[str, list[str]] = defaultdict(list)
        matched_spans: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for cand in candidates:
            if cand.parent_id not in self._parents:
                continue
            prev = best_score.get(cand.parent_id)
            if prev is None or cand.score > prev:
                best_score[cand.parent_id] = cand.score
            if cand.chunk_id not in matched_ids[cand.parent_id]:
                matched_ids[cand.parent_id].append(cand.chunk_id)
                child = self._children.get(cand.chunk_id)
                if child is not None:
                    matched_spans[cand.parent_id].append((child.char_start, child.char_end))

        ordered_pids = sorted(best_score.keys(), key=lambda pid: (-best_score[pid], pid))[:top_k]
        results: list[RetrievedParent] = []
        for rank, pid in enumerate(ordered_pids, start=1):
            parent = self._parents[pid]
            results.append(
                RetrievedParent(
                    parent_id=parent.parent_id,
                    doc_id=parent.doc_id,
                    text=parent.text,
                    char_start=parent.char_start,
                    char_end=parent.char_end,
                    metadata=parent.metadata,
                    score=round(best_score[pid], 6),
                    rank=rank,
                    matched_child_ids=matched_ids[pid],
                    matched_child_spans=matched_spans[pid],
                )
            )
        return results

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> HybridRetrievalOutput:
        """Thực thi đầy đủ BM25 + Dense -> RRF -> Cross-Encoder Reranker -> ParentChunk."""
        q_nfc = normalize_nfc(query)
        final_top_k = top_k if top_k is not None else self.cfg.retrieval.reranker.top_k

        t_ret_start = time.perf_counter()
        bm25_cands = self.bm25.search(q_nfc)
        dense_cands = self.dense.search(q_nfc)
        rrf_cands = reciprocal_rank_fusion(bm25_cands, dense_cands, self.cfg.retrieval.hybrid)
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        should_rerank = (
            use_reranker if use_reranker is not None else self.cfg.retrieval.reranker.enabled
        ) and (self.reranker is not None)

        rerank_ms = 0.0
        if should_rerank and self.reranker is not None and rrf_cands:
            t_rr_start = time.perf_counter()
            passages = [
                (
                    cand.chunk_id,
                    (
                        f"{self._children[cand.chunk_id].metadata.section_path}\n"
                        f"{self._children[cand.chunk_id].text}"
                    )
                    if self._children[cand.chunk_id].metadata.section_path
                    else self._children[cand.chunk_id].text,
                )
                for cand in rrf_cands
                if cand.chunk_id in self._children
            ]
            reranked_pairs = self.reranker.rerank(
                q_nfc,
                passages,
                top_k=len(passages),
            )
            rerank_ms = (time.perf_counter() - t_rr_start) * 1000.0

            min_score = self.cfg.retrieval.reranker.min_score
            filtered_pairs = [(cid, sc) for cid, sc in reranked_pairs if sc >= min_score]
            effective_pairs = filtered_pairs if filtered_pairs else reranked_pairs

            reranked_cands = [
                RetrievedCandidate(
                    chunk_id=cid,
                    parent_id=self._children[cid].parent_id,
                    doc_id=self._children[cid].doc_id,
                    score=round(sc, 6),
                    rank=idx,
                    source="reranker",
                )
                for idx, (cid, sc) in enumerate(effective_pairs, start=1)
            ]
            parents = self._candidates_to_parents(reranked_cands, top_k=final_top_k)
        else:
            parents = self._candidates_to_parents(rrf_cands, top_k=final_top_k)

        return HybridRetrievalOutput(
            query=q_nfc,
            bm25_candidates=bm25_cands,
            dense_candidates=dense_cands,
            rrf_candidates=rrf_cands,
            parents=parents,
            retrieval_ms=round(retrieval_ms, 3),
            rerank_ms=round(rerank_ms, 3),
        )

    def retrieve_parents_by_mode(
        self,
        query: str,
        mode: str,
        *,
        top_k: int | None = None,
    ) -> list[RetrievedParent]:
        """Tiện ích chạy so sánh ablation: `bm25`, `dense`, `hybrid_rrf`, hoặc `hybrid_rerank`."""
        q_nfc = normalize_nfc(query)
        k_limit = top_k if top_k is not None else self.cfg.retrieval.reranker.top_k

        if mode == "bm25":
            return self._candidates_to_parents(self.bm25.search(q_nfc), top_k=k_limit)
        if mode == "dense":
            return self._candidates_to_parents(self.dense.search(q_nfc), top_k=k_limit)
        if mode == "hybrid_rrf":
            return self.retrieve(q_nfc, top_k=k_limit, use_reranker=False).parents
        if mode == "hybrid_rerank":
            return self.retrieve(q_nfc, top_k=k_limit, use_reranker=True).parents
        raise ValueError(f"Chế độ truy hồi không hợp lệ: {mode!r}")

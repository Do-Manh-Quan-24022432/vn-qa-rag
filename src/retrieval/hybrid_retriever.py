"""Hybrid Retriever 3 tầng Combo 1: Dense + BM25 song song → RRF → Rerank → Parent Expansion."""

from __future__ import annotations

import inspect
import itertools
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig, Combo1RerankerConfig, Combo1RRFConfig
from src.ingestion.parent_child_chunker import (
    Combo1ChunkedDocument,
    Combo1ParentChunk,
    SQLiteParentDocstore,
)
from src.ingestion.text_norm import (
    WordSegmenter,
    create_word_segmenter,
    normalize_nfc,
    tokenize_for_bm25,
)
from src.retrieval.bm25_retriever import BM25Retriever, ChildSearchHit
from src.retrieval.qdrant_store import (
    ChildVectorStoreProtocol,
    DenseChildRetriever,
    DenseEmbedderProtocol,
    InMemoryQdrantChildStore,
    MockDenseEmbedder,
)

RetrievalMode = Literal["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]


class ExpandedParentResult(BaseModel):
    """Parent Chunk sau bước Parent Chunk Expansion, đã khử trùng và kèm tọa độ child khớp."""

    model_config = ConfigDict(extra="forbid")

    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    hierarchy_path: str = ""
    page_no: int = Field(ge=1)
    has_table: bool = False
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    table_caption: str | None = None
    score: float
    rank: int = Field(ge=1)
    matched_child_ids: list[str] = Field(default_factory=list)
    matched_child_offsets_in_parent: list[int] = Field(default_factory=list)
    matched_global_spans: list[tuple[int, int]] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_nfc_and_bounds(self) -> ExpandedParentResult:
        self.parent_id = normalize_nfc(self.parent_id)
        self.doc_id = normalize_nfc(self.doc_id)
        self.text = normalize_nfc(self.text)
        self.hierarchy_path = normalize_nfc(self.hierarchy_path)
        if self.table_caption is not None:
            self.table_caption = normalize_nfc(self.table_caption)
        if self.end_char < self.start_char:
            raise ValueError(f"end_char ({self.end_char}) phải >= start_char ({self.start_char}).")
        return self


class Stage1Candidates(BaseModel):
    """Ứng viên truy hồi Tầng 1+2 (Dense + BM25 song song → RRF) trước khi qua Reranker."""

    model_config = ConfigDict(extra="forbid")

    query: str
    mode: RetrievalMode
    bm25_hits: list[ChildSearchHit] = Field(default_factory=list)
    dense_hits: list[ChildSearchHit] = Field(default_factory=list)
    rrf_hits: list[ChildSearchHit] = Field(default_factory=list)
    stage_hits: list[ChildSearchHit] = Field(default_factory=list)
    retrieval_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def enforce_nfc(self) -> Stage1Candidates:
        self.query = normalize_nfc(self.query)
        return self


class Combo1RetrievalOutput(BaseModel):
    """Đầu ra đầy đủ của pipeline truy hồi 3 tầng Combo 1 kèm telemetry và cờ Early Abstention."""

    model_config = ConfigDict(extra="forbid")

    query: str
    mode: RetrievalMode
    bm25_hits: list[ChildSearchHit] = Field(default_factory=list)
    dense_hits: list[ChildSearchHit] = Field(default_factory=list)
    rrf_hits: list[ChildSearchHit] = Field(default_factory=list)
    reranked_hits: list[ChildSearchHit] = Field(default_factory=list)
    parents: list[ExpandedParentResult] = Field(default_factory=list)
    top_rerank_score: float = 0.0
    early_abstention_triggered: bool = False
    retrieval_ms: float = Field(default=0.0, ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    expansion_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def enforce_nfc(self) -> Combo1RetrievalOutput:
        self.query = normalize_nfc(self.query)
        return self


@runtime_checkable
class RerankerProtocol(Protocol):
    """Giao diện chuẩn cho Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3` hoặc mock)."""

    def rerank(
        self,
        query: str,
        passages: Sequence[tuple[str, str]],
        *,
        top_k: int,
    ) -> list[tuple[str, float]]: ...


def _stable_sigmoid(logit: float) -> float:
    """Chuẩn hóa raw logit của CrossEncoder về thang xác suất [0, 1] ổn định số học."""
    if math.isnan(logit):
        return 0.0
    if logit >= 700.0:
        return 1.0
    if logit <= -700.0:
        return 0.0
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


class BGEReranker:
    """Cross-Encoder Reranker `BAAI/bge-reranker-v2-m3` đọc cấu hình từ `configs/rag.yaml`."""

    def __init__(
        self,
        reranker_cfg: Combo1RerankerConfig,
        *,
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.cfg = reranker_cfg
        self._device = device
        self._model: Any | None = model

    @staticmethod
    def _build_cross_encoder_kwargs(
        cross_encoder_cls: Any,
        *,
        apply_sigmoid: bool,
        device: str | None,
        identity_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Tạo kwargs cho `CrossEncoder` để nhận raw logit, tránh áp dụng sigmoid 2 lần."""
        kwargs: dict[str, Any] = {"device": device}
        if apply_sigmoid and identity_fn is not None:
            try:
                params = inspect.signature(cross_encoder_cls.__init__).parameters
            except (TypeError, ValueError):
                params = {}
            if "activation_fn" in params:
                kwargs["activation_fn"] = identity_fn
            elif "default_activation_function" in params:
                kwargs["default_activation_function"] = identity_fn
        return kwargs

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                import torch
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    f"Gói `sentence-transformers` chưa được cài đặt để tải `{self.cfg.model_name}`."
                    " Hãy chạy trên Google Colab hoặc xác nhận trước khi cài nhóm `[rag]`."
                ) from exc
            kwargs = self._build_cross_encoder_kwargs(
                CrossEncoder,
                apply_sigmoid=self.cfg.apply_sigmoid,
                device=self._device,
                identity_fn=torch.nn.Identity(),
            )
            self._model = CrossEncoder(self.cfg.model_name, **kwargs)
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
        calibrated: list[float] = []
        for sc in raw_scores:
            val = float(sc)
            if self.cfg.apply_sigmoid:
                calibrated.append(round(_stable_sigmoid(val), 6))
            else:
                calibrated.append(0.0 if math.isnan(val) else val)
        ranked = sorted(
            ((pid, sc) for (pid, _), sc in zip(passages, calibrated, strict=True)),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:top_k]


class MockLexicalReranker:
    """Reranker xác định offline dùng `text_norm.py` cho Unit & Smoke Test trên CPU."""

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
            uni = len(q_set & p_set) / len(q_set)
            bi = 0.0
            if q_bigrams:
                p_bigrams = set(itertools.pairwise(p_tokens))
                bi = len(q_bigrams & p_bigrams) / len(q_bigrams)
            scored.append((pid, round(0.75 * uni + 0.25 * bi, 6)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


def fuse_rrf_candidates(
    bm25_hits: Sequence[ChildSearchHit],
    dense_hits: Sequence[ChildSearchHit],
    rrf_cfg: Combo1RRFConfig,
) -> list[ChildSearchHit]:
    """Hợp nhất ứng viên BM25 và Dense bằng công thức RRF chuẩn (`k=60` từ `configs/rag.yaml`)."""
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, ChildSearchHit] = {}

    for hit in bm25_hits:
        scores[hit.chunk_id] += rrf_cfg.bm25_weight / (rrf_cfg.k + hit.rank)
        by_id.setdefault(hit.chunk_id, hit)

    for hit in dense_hits:
        scores[hit.chunk_id] += rrf_cfg.dense_weight / (rrf_cfg.k + hit.rank)
        by_id.setdefault(hit.chunk_id, hit)

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    return [
        by_id[cid].model_copy(
            update={
                "score": round(scores[cid], 6),
                "rank": rank,
                "source": "rrf",
            }
        )
        for rank, cid in enumerate(ordered_ids[: rrf_cfg.top_n], start=1)
    ]


def expand_hits_to_parents(
    child_hits: Sequence[ChildSearchHit],
    docstore: SQLiteParentDocstore,
    *,
    top_k: int,
) -> list[ExpandedParentResult]:
    """Gom nhóm & khử trùng Child Chunks theo `parent_id`, truy xuất Parent Chunk từ SQLite."""
    if not child_hits or top_k <= 0:
        return []

    best_score: dict[str, float] = {}
    matched_ids: dict[str, list[str]] = defaultdict(list)
    matched_offsets: dict[str, list[int]] = defaultdict(list)
    matched_spans: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for hit in child_hits:
        pid = hit.parent_id
        prev = best_score.get(pid)
        if prev is None or hit.score > prev:
            best_score[pid] = hit.score
        if hit.chunk_id not in matched_ids[pid]:
            matched_ids[pid].append(hit.chunk_id)
            matched_offsets[pid].append(hit.char_offset_in_parent)
            if hit.end_char > hit.start_char:
                matched_spans[pid].append((hit.start_char, hit.end_char))

    ordered_pids = sorted(best_score.keys(), key=lambda pid: (-best_score[pid], pid))[:top_k]
    parents_from_db: list[Combo1ParentChunk] = docstore.get_parents(ordered_pids)
    parent_map = {p.parent_id: p for p in parents_from_db}

    expanded: list[ExpandedParentResult] = []
    for pid in ordered_pids:
        parent = parent_map.get(pid)
        if parent is None:
            continue
        expanded.append(
            ExpandedParentResult(
                parent_id=parent.parent_id,
                doc_id=parent.doc_id,
                text=parent.text,
                hierarchy_path=parent.hierarchy_path,
                page_no=parent.page_no,
                has_table=parent.has_table,
                start_char=parent.start_char,
                end_char=parent.end_char,
                table_caption=parent.table_caption,
                score=round(best_score[pid], 6),
                rank=len(expanded) + 1,
                matched_child_ids=matched_ids[pid],
                matched_child_offsets_in_parent=matched_offsets[pid],
                matched_global_spans=matched_spans[pid],
            )
        )
    return expanded


class Combo1HybridRetriever:
    """Bộ truy hồi 3 tầng Combo 1: Dense + BM25 song song → RRF → Rerank → Parent Expansion."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        docstore: SQLiteParentDocstore,
        segmenter: WordSegmenter | None = None,
        embedder: DenseEmbedderProtocol | None = None,
        vector_store: ChildVectorStoreProtocol | None = None,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self.cfg = cfg
        self.rag_cfg = cfg.rag
        self.docstore = docstore
        self.segmenter = segmenter or create_word_segmenter(
            cfg.base.nlp, project_root=cfg.project_root
        )
        self.bm25 = BM25Retriever(self.rag_cfg.bm25, cfg.base.nlp, segmenter=self.segmenter)

        active_embedder = embedder or MockDenseEmbedder(
            embedding_dim=self.rag_cfg.dense.embedding_dim,
            segmenter=self.segmenter,
            normalize=self.rag_cfg.dense.normalize_embeddings,
        )
        active_store = vector_store or InMemoryQdrantChildStore(
            distance=self.rag_cfg.qdrant.distance
        )
        self.dense = DenseChildRetriever(active_embedder, active_store, self.rag_cfg.dense)
        self.reranker: RerankerProtocol = reranker or MockLexicalReranker(self.segmenter)

    def index_chunked_documents(
        self,
        chunked_docs: Sequence[Combo1ChunkedDocument],
    ) -> tuple[int, int]:
        """Lập chỉ mục đồng thời SQLite Parent Docstore, BM25 và Qdrant Dense."""
        all_parents: list[Combo1ParentChunk] = []
        all_children = []
        for cd in chunked_docs:
            all_parents.extend(cd.parents)
            all_children.extend(cd.children)

        self.docstore.upsert_parents(all_parents)
        self.bm25.fit(all_children)
        self.dense.index_children(all_children)
        return len(all_parents), len(all_children)

    def search_stage1_candidates(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
    ) -> Stage1Candidates:
        """Tầng 1+2: Chạy song song Qdrant Dense + BM25 tiếng Việt rồi trộn bằng RRF."""
        q_nfc = normalize_nfc(query)
        t_ret = time.perf_counter()
        bm25_hits: list[ChildSearchHit] = []
        dense_hits: list[ChildSearchHit] = []
        rrf_hits: list[ChildSearchHit] = []

        if mode == "bm25":
            bm25_hits = self.bm25.search(q_nfc)
            stage_hits = bm25_hits
        elif mode == "dense":
            dense_hits = self.dense.search(q_nfc)
            stage_hits = dense_hits
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_bm25 = pool.submit(self.bm25.search, q_nfc)
                fut_dense = pool.submit(self.dense.search, q_nfc)
                bm25_hits = fut_bm25.result()
                dense_hits = fut_dense.result()
            rrf_hits = fuse_rrf_candidates(bm25_hits, dense_hits, self.rag_cfg.rrf)
            stage_hits = rrf_hits

        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 3)
        return Stage1Candidates(
            query=q_nfc,
            mode=mode,
            bm25_hits=bm25_hits,
            dense_hits=dense_hits,
            rrf_hits=rrf_hits,
            stage_hits=stage_hits,
            retrieval_ms=retrieval_ms,
        )

    def rerank_and_expand(
        self,
        stage1: Stage1Candidates,
        *,
        top_k: int | None = None,
    ) -> Combo1RetrievalOutput:
        """Tầng 3: Cross-Encoder Reranker + Parent Chunk Expansion từ SQLite Docstore."""
        final_top_k = top_k if top_k is not None else self.rag_cfg.reranker.top_k
        stage_hits = list(stage1.stage_hits)

        rerank_ms = 0.0
        reranked_hits: list[ChildSearchHit] = []
        top_rerank_score = stage_hits[0].score if stage_hits else 0.0
        early_abstention = not bool(stage_hits)

        if stage1.mode == "hybrid_rerank" and self.rag_cfg.reranker.enabled and stage_hits:
            t_rr = time.perf_counter()
            hit_by_id = {h.chunk_id: h for h in stage_hits}
            passages = [
                (h.chunk_id, f"{h.hierarchy_path}\n{h.text}" if h.hierarchy_path else h.text)
                for h in stage_hits
            ]
            reranked_pairs = self.reranker.rerank(stage1.query, passages, top_k=len(passages))
            rerank_ms = round((time.perf_counter() - t_rr) * 1000.0, 3)

            top_rerank_score = reranked_pairs[0][1] if reranked_pairs else 0.0
            early_abstention = top_rerank_score < self.cfg.early_abstention_threshold

            filtered = [
                (cid, sc) for cid, sc in reranked_pairs if sc >= self.rag_cfg.reranker.min_score
            ]
            reranked_hits = [
                hit_by_id[cid].model_copy(
                    update={"score": round(sc, 6), "rank": idx, "source": "reranker"}
                )
                for idx, (cid, sc) in enumerate(filtered, start=1)
                if cid in hit_by_id
            ]
            stage_hits = reranked_hits

        t_exp = time.perf_counter()
        parents = expand_hits_to_parents(stage_hits, self.docstore, top_k=final_top_k)
        expansion_ms = round((time.perf_counter() - t_exp) * 1000.0, 3)

        return Combo1RetrievalOutput(
            query=stage1.query,
            mode=stage1.mode,
            bm25_hits=stage1.bm25_hits,
            dense_hits=stage1.dense_hits,
            rrf_hits=stage1.rrf_hits,
            reranked_hits=reranked_hits,
            parents=parents,
            top_rerank_score=round(top_rerank_score, 6),
            early_abstention_triggered=early_abstention,
            retrieval_ms=stage1.retrieval_ms,
            rerank_ms=rerank_ms,
            expansion_ms=expansion_ms,
        )

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
    ) -> Combo1RetrievalOutput:
        """Chạy truy hồi theo 1 trong 4 cấu hình: bm25, dense, hybrid_rrf, hybrid_rerank."""
        stage1 = self.search_stage1_candidates(query, mode=mode)
        return self.rerank_and_expand(stage1, top_k=top_k)

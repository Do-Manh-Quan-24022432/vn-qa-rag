"""Kho vector Qdrant Dense (`BAAI/bge-m3`) Combo 1 kèm mock embedder nhẹ cho unit test."""

from __future__ import annotations

import itertools
import threading
import uuid
import zlib
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from src.config import DenseConfig, QdrantConfig
from src.ingestion.parent_child_chunker import Combo1ChildChunk
from src.ingestion.text_norm import WordSegmenter, normalize_nfc, tokenize_for_bm25
from src.retrieval.bm25_retriever import ChildSearchHit

DistanceMetric = Literal["Cosine", "Dot", "Euclid"]


@runtime_checkable
class DenseEmbedderProtocol(Protocol):
    """Giao diện chuẩn cho bộ mã hóa Dense Embedding (`BAAI/bge-m3` hoặc mock embedder)."""

    @property
    def embedding_dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


@runtime_checkable
class ChildVectorStoreProtocol(Protocol):
    """Giao diện chuẩn cho kho vector lưu `Combo1ChildChunk` (Qdrant hoặc InMemory)."""

    def ensure_collection(self) -> None: ...

    def upsert_children(
        self,
        chunks: Sequence[Combo1ChildChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int: ...

    def delete_by_doc_id(self, doc_id: str) -> int: ...

    def search(self, query_vector: Sequence[float], *, top_k: int) -> list[ChildSearchHit]: ...

    def count(self) -> int: ...


class MockDenseEmbedder:
    """Mock embedder nhẹ, xác định thuần NumPy dùng `text_norm.py` cho Unit & Smoke Test."""

    def __init__(
        self,
        *,
        embedding_dim: int = 256,
        segmenter: WordSegmenter | None = None,
        normalize: bool = True,
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError("embedding_dim phải dương.")
        self._dim = embedding_dim
        self._segmenter = segmenter
        self._normalize = normalize

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def _encode_one(self, text: str) -> list[float]:
        nfc = normalize_nfc(text)
        vec = np.zeros(self._dim, dtype=np.float32)

        if self._segmenter is not None:
            tokens = tokenize_for_bm25(nfc, self._segmenter, lowercase=True, strip_punctuation=True)
        else:
            tokens = nfc.lower().split()

        for tok in tokens:
            h = zlib.crc32(f"u:{tok}".encode())
            sign = 1.0 if (h & 1) == 0 else -1.0
            vec[(h >> 1) % self._dim] += 2.0 * sign
            if len(tok) >= 3:
                for idx in range(len(tok) - 2):
                    tri = tok[idx : idx + 3]
                    th = zlib.crc32(f"c:{tri}".encode())
                    tsign = 1.0 if (th & 1) == 0 else -1.0
                    vec[(th >> 1) % self._dim] += 0.5 * tsign

        for left, right in itertools.pairwise(tokens):
            bh = zlib.crc32(f"b:{left}||{right}".encode())
            bsign = 1.0 if (bh & 1) == 0 else -1.0
            vec[(bh >> 1) % self._dim] += 1.5 * bsign

        if self._normalize:
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class BGEEmbedder:
    """Bộ mã hóa Dense Embedding `BAAI/bge-m3` đọc cấu hình từ `configs/rag.yaml` (lazy-import)."""

    def __init__(self, dense_cfg: DenseConfig, *, device: str | None = None) -> None:
        self.cfg = dense_cfg
        self._device = device
        self._model: Any | None = None

    @property
    def embedding_dim(self) -> int:
        return self.cfg.embedding_dim

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    f"Gói `sentence-transformers` chưa được cài đặt để tải `{self.cfg.model_name}`."
                    " Hãy chạy trên Google Colab hoặc xác nhận trước khi cài nhóm `[rag]`."
                ) from exc
            self._model = SentenceTransformer(self.cfg.model_name, device=self._device)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        normalized = [normalize_nfc(t) for t in texts]
        vectors = model.encode(
            normalized,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=self.cfg.normalize_embeddings,
            show_progress_bar=False,
        )
        return [list(map(float, row)) for row in vectors]

    def embed_query(self, query: str) -> list[float]:
        encoded = self.embed_documents([query])
        return encoded[0] if encoded else []


def _child_id_to_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"vn-qa-rag-combo1:{chunk_id}"))


class InMemoryQdrantChildStore:
    """Kho vector nhẹ trong RAM tuân thủ hợp đồng payload Qdrant và an toàn đọc/ghi đồng thời."""

    def __init__(self, *, distance: DistanceMetric = "Cosine") -> None:
        self.distance = distance
        self._lock = threading.RLock()
        self._chunks: dict[str, Combo1ChildChunk] = {}
        self._vectors: dict[str, np.ndarray] = {}

    def ensure_collection(self) -> None:
        return None

    def close(self) -> None:
        return None

    def upsert_children(
        self,
        chunks: Sequence[Combo1ChildChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Số lượng Child Chunks và vectors phải bằng nhau khi upsert.")
        prepared = [
            (chunk, np.asarray(vec, dtype=np.float32))
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        with self._lock:
            for chunk, arr in prepared:
                self._chunks[chunk.chunk_id] = chunk
                self._vectors[chunk.chunk_id] = arr
        return len(prepared)

    def delete_by_doc_id(self, doc_id: str) -> int:
        target = normalize_nfc(doc_id)
        with self._lock:
            to_remove = [cid for cid, ch in self._chunks.items() if ch.doc_id == target]
            for cid in to_remove:
                self._chunks.pop(cid, None)
                self._vectors.pop(cid, None)
        return len(to_remove)

    def count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def search(self, query_vector: Sequence[float], *, top_k: int) -> list[ChildSearchHit]:
        if top_k <= 0:
            return []
        with self._lock:
            if not self._chunks:
                return []
            snapshot = [
                (self._chunks[cid], vec)
                for cid, vec in self._vectors.items()
                if cid in self._chunks
            ]

        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        scored: list[tuple[float, Combo1ChildChunk]] = []

        for chunk, vec in snapshot:
            if self.distance == "Cosine":
                v_norm = float(np.linalg.norm(vec))
                denom = q_norm * v_norm
                score = float(np.dot(q, vec) / denom) if denom > 0.0 else 0.0
            elif self.distance == "Dot":
                score = float(np.dot(q, vec))
            else:
                score = -float(np.linalg.norm(q - vec))
            scored.append((score, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            ChildSearchHit(
                chunk_id=chunk.chunk_id,
                parent_id=chunk.parent_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                hierarchy_path=chunk.hierarchy_path,
                page_no=chunk.page_no,
                has_table=chunk.has_table,
                char_offset_in_parent=chunk.char_offset_in_parent,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                score=round(score, 6),
                rank=idx,
                source="dense",
            )
            for idx, (score, chunk) in enumerate(scored[:top_k], start=1)
        ]


class QdrantChildStore:
    """Adapter Qdrant chính thức lưu Dense vector (`bge-m3`) và đầy đủ payload Combo 1."""

    def __init__(
        self,
        qdrant_cfg: QdrantConfig,
        *,
        embedding_dim: int,
        api_key: str | None = None,
        project_root: Path | None = None,
        in_memory: bool = False,
        client: Any | None = None,
        models_module: Any | None = None,
    ) -> None:
        self.cfg = qdrant_cfg
        self.embedding_dim = embedding_dim
        self._api_key = api_key
        self._project_root = project_root
        self._in_memory = in_memory
        self._client: Any | None = client
        self._owns_client: bool = client is None
        self._models: Any | None = models_module
        self._collection_ready = False

    def _ensure_client(self) -> tuple[Any, Any]:
        if self._client is None or self._models is None:
            try:
                from qdrant_client import QdrantClient, models
            except ImportError as exc:
                raise RuntimeError(
                    "Gói `qdrant-client` chưa được cài đặt. Hãy cài nhóm `[rag]` sau khi xác nhận "
                    "hoặc sử dụng `InMemoryQdrantChildStore` trong unit test cục bộ."
                ) from exc

            self._models = models
            if self._client is None:
                if self.cfg.mode == "server":
                    self._client = QdrantClient(url=self.cfg.url, api_key=self._api_key)
                elif self._in_memory:
                    self._client = QdrantClient(location=":memory:")
                else:
                    local_path = Path(self.cfg.local_path)
                    if self._project_root is not None and not local_path.is_absolute():
                        local_path = (self._project_root / local_path).resolve()
                    local_path.mkdir(parents=True, exist_ok=True)
                    self._client = QdrantClient(path=str(local_path))

        if not self._collection_ready:
            self._create_collection_if_missing(self._client, self._models)
            self._collection_ready = True
        return self._client, self._models

    def _create_collection_if_missing(self, client: Any, models: Any) -> None:
        if client.collection_exists(self.cfg.collection_name):
            return
        distance_map = {
            "Cosine": models.Distance.COSINE,
            "Dot": models.Distance.DOT,
            "Euclid": models.Distance.EUCLID,
        }
        client.create_collection(
            collection_name=self.cfg.collection_name,
            vectors_config=models.VectorParams(
                size=self.embedding_dim,
                distance=distance_map[self.cfg.distance],
            ),
        )

    def ensure_collection(self) -> None:
        self._ensure_client()

    def close(self, *, force: bool = False) -> None:
        """Đóng QdrantClient nội bộ để giải phóng file lock (không đóng client tiêm từ ngoài)."""
        if self._client is not None and (self._owns_client or force):
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                with suppress(Exception):
                    close_fn()
            self._client = None
            self._collection_ready = False

    def upsert_children(
        self,
        chunks: Sequence[Combo1ChildChunk],
        vectors: Sequence[Sequence[float]],
        *,
        batch_size: int = 128,
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Số lượng Child Chunks và vectors phải bằng nhau khi upsert.")
        if not chunks:
            return 0
        client, models = self._ensure_client()
        step = max(1, batch_size)
        total = 0
        for start in range(0, len(chunks), step):
            batch_chunks = chunks[start : start + step]
            batch_vecs = vectors[start : start + step]
            points = [
                models.PointStruct(
                    id=_child_id_to_uuid(chunk.chunk_id),
                    vector=list(map(float, vec)),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "parent_id": chunk.parent_id,
                        "doc_id": chunk.doc_id,
                        "text": chunk.text,
                        "hierarchy_path": chunk.hierarchy_path,
                        "page_no": chunk.page_no,
                        "has_table": chunk.has_table,
                        "char_offset_in_parent": chunk.char_offset_in_parent,
                        "start_char": chunk.start_char,
                        "end_char": chunk.end_char,
                    },
                )
                for chunk, vec in zip(batch_chunks, batch_vecs, strict=True)
            ]
            client.upsert(collection_name=self.cfg.collection_name, points=points)
            total += len(points)
        return total

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Xóa toàn bộ vector child chunk cũ của `doc_id` trên Qdrant trước khi re-ingest."""
        client, models = self._ensure_client()
        target = normalize_nfc(doc_id)
        doc_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=target),
                )
            ]
        )
        client.delete(
            collection_name=self.cfg.collection_name,
            points_selector=models.FilterSelector(filter=doc_filter),
        )
        return 1

    def count(self) -> int:
        client, _ = self._ensure_client()
        res = client.count(collection_name=self.cfg.collection_name, exact=True)
        return int(res.count)

    def search(self, query_vector: Sequence[float], *, top_k: int) -> list[ChildSearchHit]:
        if top_k <= 0:
            return []
        client, _ = self._ensure_client()
        response = client.query_points(
            collection_name=self.cfg.collection_name,
            query=list(map(float, query_vector)),
            limit=top_k,
        )
        points = getattr(response, "points", response)
        hits: list[ChildSearchHit] = []
        for idx, pt in enumerate(points, start=1):
            p = pt.payload or {}
            hits.append(
                ChildSearchHit(
                    chunk_id=str(p["chunk_id"]),
                    parent_id=str(p["parent_id"]),
                    doc_id=str(p["doc_id"]),
                    text=normalize_nfc(str(p.get("text", ""))),
                    hierarchy_path=normalize_nfc(str(p.get("hierarchy_path", ""))),
                    page_no=int(p.get("page_no", 1)),
                    has_table=bool(p.get("has_table", False)),
                    char_offset_in_parent=int(p.get("char_offset_in_parent", 0)),
                    start_char=int(p.get("start_char", 0)),
                    end_char=int(p.get("end_char", 0)),
                    score=round(float(pt.score), 6),
                    rank=idx,
                    source="dense",
                )
            )
        return hits


class DenseChildRetriever:
    """Bộ truy hồi Dense kết nối `DenseEmbedderProtocol` (`bge-m3`/mock) với Qdrant store."""

    def __init__(
        self,
        embedder: DenseEmbedderProtocol,
        store: ChildVectorStoreProtocol,
        dense_cfg: DenseConfig,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.cfg = dense_cfg

    def embed_children(self, chunks: Sequence[Combo1ChildChunk]) -> list[list[float]]:
        """Tạo vector embedding theo batch trước khi thay thế dữ liệu cũ (tránh xóa dở khi lỗi)."""
        if not chunks:
            return []
        batch_size = max(1, self.cfg.upsert_batch_size)
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [f"{c.hierarchy_path}\n{c.text}" if c.hierarchy_path else c.text for c in batch]
            vectors.extend(self.embedder.embed_documents(texts))
        return vectors

    def upsert_embedded_children(
        self,
        chunks: Sequence[Combo1ChildChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        """Ghi các vector đã mã hóa vào Qdrant theo từng batch `upsert_batch_size`."""
        if not chunks:
            return 0
        self.store.ensure_collection()
        batch_size = max(1, self.cfg.upsert_batch_size)
        total = 0
        for start in range(0, len(chunks), batch_size):
            total += self.store.upsert_children(
                chunks[start : start + batch_size],
                vectors[start : start + batch_size],
            )
        return total

    def index_children(self, chunks: Sequence[Combo1ChildChunk]) -> int:
        if not chunks:
            return 0
        self.store.ensure_collection()
        batch_size = max(1, self.cfg.upsert_batch_size)
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [f"{c.hierarchy_path}\n{c.text}" if c.hierarchy_path else c.text for c in batch]
            vectors = self.embedder.embed_documents(texts)
            total += self.store.upsert_children(batch, vectors)
        return total

    def search(self, query: str, *, top_k: int | None = None) -> list[ChildSearchHit]:
        k_limit = top_k if top_k is not None else self.cfg.top_k
        q_vec = self.embedder.embed_query(normalize_nfc(query))
        return self.store.search(q_vec, top_k=k_limit)

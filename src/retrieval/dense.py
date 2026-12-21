"""Truy hồi ngữ nghĩa Dense Embedding (BGE-M3) và Qdrant Vector Store (local / server)."""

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
from src.ingestion.chunker import ChildChunk
from src.ingestion.text_utils import (
    WordSegmenter,
    normalize_nfc,
    tokenize_for_bm25,
)
from src.retrieval.bm25 import RetrievedCandidate

DistanceMetric = Literal["Cosine", "Dot", "Euclid"]


@runtime_checkable
class DenseEmbedderProtocol(Protocol):
    """Giao diện chuẩn cho bộ mã hóa vector ngữ nghĩa (BGE-M3 hoặc embedder offline)."""

    @property
    def embedding_dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Giao diện chuẩn cho kho vector (Qdrant server/local hoặc InMemoryVectorStore)."""

    def upsert(
        self,
        chunks: Sequence[ChildChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int: ...

    def search(self, query_vector: Sequence[float], *, top_k: int) -> list[RetrievedCandidate]: ...

    def count(self) -> int: ...


class HashedNgramDenseEmbedder:
    """Embedder xác định thuần NumPy cho kiểm thử CPU offline (không tải trọng số lớn)."""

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

        # Đặc trưng unigram + bigram từ ghép tiếng Việt
        for tok in tokens:
            h = zlib.crc32(f"u:{tok}".encode())
            sign = 1.0 if (h & 1) == 0 else -1.0
            vec[(h >> 1) % self._dim] += 2.0 * sign
            # Thêm character 3-gram để bắt biến thể từ gần nghĩa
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


class SentenceTransformerEmbedder:
    """Bộ mã hóa Dense Embedding dùng `sentence-transformers` (mặc định `BAAI/bge-m3`)."""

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
                    "Gói `sentence-transformers` chưa được cài đặt. Hãy chạy indexing lớn "
                    "trên Google Colab hoặc hỏi xác nhận trước khi cài `uv sync --extra rag`."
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


class InMemoryVectorStore:
    """Kho vector thuần NumPy (Cosine / Dot / Euclid) an toàn luồng cho kiểm thử offline."""

    def __init__(self, *, distance: DistanceMetric = "Cosine") -> None:
        self.distance = distance
        self._lock = threading.RLock()
        self._chunks: dict[str, ChildChunk] = {}
        self._vectors: dict[str, np.ndarray] = {}

    def close(self) -> None:
        return None

    def upsert(
        self,
        chunks: Sequence[ChildChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Số lượng chunks và vectors phải bằng nhau khi upsert.")
        prepared = [
            (chunk, np.asarray(vec, dtype=np.float32))
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        with self._lock:
            for chunk, arr in prepared:
                self._chunks[chunk.chunk_id] = chunk
                self._vectors[chunk.chunk_id] = arr
        return len(prepared)

    def count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def search(self, query_vector: Sequence[float], *, top_k: int) -> list[RetrievedCandidate]:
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
        scored: list[tuple[float, ChildChunk]] = []

        for chunk, vec in snapshot:
            if self.distance == "Cosine":
                v_norm = float(np.linalg.norm(vec))
                denom = q_norm * v_norm
                score = float(np.dot(q, vec) / denom) if denom > 0.0 else 0.0
            elif self.distance == "Dot":
                score = float(np.dot(q, vec))
            else:
                # Euclid: khoảng cách càng nhỏ điểm tương đồng càng cao
                score = -float(np.linalg.norm(q - vec))
            scored.append((score, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            RetrievedCandidate(
                chunk_id=chunk.chunk_id,
                parent_id=chunk.parent_id,
                doc_id=chunk.doc_id,
                score=round(score, 6),
                rank=idx,
                source="dense",
            )
            for idx, (score, chunk) in enumerate(scored[:top_k], start=1)
        ]


def _chunk_id_to_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"vn-qa-rag:{chunk_id}"))


class QdrantVectorStore:
    """Adapter Qdrant chính thức hỗ trợ chế độ `local` (nhúng đĩa/RAM) và `server` (Docker)."""

    def __init__(
        self,
        qdrant_cfg: QdrantConfig,
        *,
        embedding_dim: int,
        api_key: str | None = None,
        project_root: Path | None = None,
        in_memory: bool = False,
        client: Any | None = None,
    ) -> None:
        self.cfg = qdrant_cfg
        self.embedding_dim = embedding_dim
        self._api_key = api_key
        self._project_root = project_root
        self._in_memory = in_memory
        self._client: Any | None = client
        self._owns_client: bool = client is None
        self._models: Any | None = None
        self._collection_ready = False

    def close(self, *, force: bool = False) -> None:
        """Đóng QdrantClient nội bộ để giải phóng file lock (không đóng client tiêm ngoài)."""
        if self._client is not None and (self._owns_client or force):
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                with suppress(Exception):
                    close_fn()
            self._client = None
            self._collection_ready = False

    def _ensure_client(self) -> tuple[Any, Any]:
        if self._client is None or self._models is None:
            try:
                from qdrant_client import QdrantClient, models
            except ImportError as exc:
                raise RuntimeError(
                    "Gói `qdrant-client` chưa được cài đặt. Hãy cài nhóm [rag] (sau khi xác "
                    "nhận) hoặc dùng `InMemoryVectorStore` trong kiểm thử cục bộ."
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
            self._ensure_collection(self._client, self._models)
            self._collection_ready = True
        return self._client, self._models

    def _ensure_collection(self, client: Any, models: Any) -> None:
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

    def upsert(
        self,
        chunks: Sequence[ChildChunk],
        vectors: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("Số lượng chunks và vectors phải bằng nhau khi upsert.")
        if not chunks:
            return 0
        client, models = self._ensure_client()
        points = [
            models.PointStruct(
                id=_chunk_id_to_uuid(chunk.chunk_id),
                vector=list(map(float, vec)),
                payload={
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "doc_id": chunk.doc_id,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                    "section_path": chunk.metadata.section_path,
                    "is_table": chunk.metadata.is_table,
                },
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        client.upsert(collection_name=self.cfg.collection_name, points=points)
        return len(points)

    def count(self) -> int:
        client, _ = self._ensure_client()
        result = client.count(collection_name=self.cfg.collection_name, exact=True)
        return int(result.count)

    def search(self, query_vector: Sequence[float], *, top_k: int) -> list[RetrievedCandidate]:
        if top_k <= 0:
            return []
        client, _ = self._ensure_client()
        response = client.query_points(
            collection_name=self.cfg.collection_name,
            query=list(map(float, query_vector)),
            limit=top_k,
        )
        points = getattr(response, "points", response)
        candidates: list[RetrievedCandidate] = []
        for idx, pt in enumerate(points, start=1):
            payload = pt.payload or {}
            candidates.append(
                RetrievedCandidate(
                    chunk_id=str(payload["chunk_id"]),
                    parent_id=str(payload["parent_id"]),
                    doc_id=str(payload["doc_id"]),
                    score=round(float(pt.score), 6),
                    rank=idx,
                    source="dense",
                )
            )
        return candidates


class DenseRetriever:
    """Bộ truy hồi ngữ nghĩa kết hợp DenseEmbedder và VectorStore theo cấu hình YAML."""

    def __init__(
        self,
        embedder: DenseEmbedderProtocol,
        vector_store: VectorStoreProtocol,
        dense_cfg: DenseConfig,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.cfg = dense_cfg

    def index_chunks(self, chunks: Sequence[ChildChunk]) -> int:
        """Mã hóa và lưu toàn bộ ChildChunk vào kho vector."""
        if not chunks:
            return 0
        texts = [
            f"{c.metadata.section_path}\n{c.text}" if c.metadata.section_path else c.text
            for c in chunks
        ]
        vectors = self.embedder.embed_documents(texts)
        return self.vector_store.upsert(chunks, vectors)

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedCandidate]:
        """Truy hồi top-k child chunks gần nhất theo ngữ nghĩa."""
        k_limit = top_k if top_k is not None else self.cfg.top_k
        q_vec = self.embedder.embed_query(normalize_nfc(query))
        return self.vector_store.search(q_vec, top_k=k_limit)

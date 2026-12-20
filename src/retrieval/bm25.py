"""Chỉ mục truy hồi từ khóa Okapi BM25 tiếng Việt dùng chung bộ tách từ với PhoBERT."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import BM25Config, NLPConfig
from src.ingestion.chunker import ChildChunk
from src.ingestion.text_utils import (
    WordSegmenter,
    create_word_segmenter,
    normalize_nfc,
    tokenize_for_bm25,
)

RetrievalSource = Literal["bm25", "dense", "rrf", "reranker"]


class RetrievedCandidate(BaseModel):
    """Ứng viên child chunk truy hồi kèm điểm số, thứ hạng và nguồn tạo."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    score: float
    rank: int = Field(ge=1)
    source: RetrievalSource


class VietnameseBM25Index:
    """Chỉ mục Okapi BM25 (IDF làm trơn dương) đồng nhất bộ tách từ tiếng Việt."""

    def __init__(
        self,
        bm25_cfg: BM25Config,
        nlp_cfg: NLPConfig,
        *,
        segmenter: WordSegmenter | None = None,
    ) -> None:
        self.cfg = bm25_cfg
        self.nlp_cfg = nlp_cfg
        self.segmenter = segmenter or create_word_segmenter(nlp_cfg)

        self._chunks: list[ChildChunk] = []
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_freq: Counter[str] = Counter()
        self._avgdl: float = 0.0

    @property
    def size(self) -> int:
        return len(self._chunks)

    def _tokenize(self, text: str) -> list[str]:
        return tokenize_for_bm25(
            text,
            self.segmenter,
            lowercase=self.nlp_cfg.lowercase_for_bm25,
            strip_punctuation=True,
        )

    def fit(self, chunks: Sequence[ChildChunk]) -> int:
        """Lập chỉ mục danh sách ChildChunk (gộp cả section_path vào trường tìm kiếm từ khóa)."""
        self._chunks = list(chunks)
        self._doc_term_freqs = []
        self._doc_lengths = []
        self._doc_freq = Counter()

        for chunk in self._chunks:
            searchable = (
                f"{chunk.metadata.section_path} {chunk.text}"
                if chunk.metadata.section_path
                else chunk.text
            )
            tokens = self._tokenize(searchable)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freq[term] += 1

        self._avgdl = sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        return len(self._chunks)

    def _idf(self, term: str) -> float:
        n_docs = len(self._chunks)
        df = self._doc_freq.get(term, 0)
        if n_docs == 0 or df == 0:
            return 0.0
        # Công thức IDF dương kiểu Lucene tránh điểm âm trên tập nhỏ như data/tiny/
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedCandidate]:
        """Truy hồi top-k child chunks theo điểm Okapi BM25."""
        if not self._chunks:
            return []

        k_limit = top_k if top_k is not None else self.cfg.top_k
        query_tokens = self._tokenize(normalize_nfc(query))
        if not query_tokens or self._avgdl <= 0.0:
            return []

        k1 = self.cfg.k1
        b = self.cfg.b
        scored: list[tuple[float, ChildChunk]] = []

        for chunk, tf, doc_len in zip(
            self._chunks, self._doc_term_freqs, self._doc_lengths, strict=True
        ):
            score = 0.0
            norm = 1.0 - b + b * (doc_len / self._avgdl)
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                idf = self._idf(term)
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * norm)
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return [
            RetrievedCandidate(
                chunk_id=chunk.chunk_id,
                parent_id=chunk.parent_id,
                doc_id=chunk.doc_id,
                score=round(score, 6),
                rank=idx,
                source="bm25",
            )
            for idx, (score, chunk) in enumerate(scored[:k_limit], start=1)
        ]

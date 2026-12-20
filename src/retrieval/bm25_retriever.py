"""BM25 Retriever tiếng Việt Combo 1: dùng `pyvi` từ `text_norm.py`, hỗ trợ lưu/tải JSON."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import Combo1BM25Config, NLPConfig
from src.ingestion.parent_child_chunker import Combo1ChildChunk
from src.ingestion.text_norm import (
    WordSegmenter,
    create_word_segmenter,
    normalize_nfc,
    tokenize_for_bm25,
)

Combo1Source = Literal["bm25", "dense", "rrf", "reranker"]


class ChildSearchHit(BaseModel):
    """Ứng viên Child Chunk truy hồi kèm metadata Combo 1, điểm số và thứ hạng."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str
    hierarchy_path: str = ""
    page_no: int = Field(default=1, ge=1)
    has_table: bool = False
    char_offset_in_parent: int = Field(default=0, ge=0)
    start_char: int = Field(default=0, ge=0)
    end_char: int = Field(default=0, ge=0)
    score: float
    rank: int = Field(ge=1)
    source: Combo1Source

    @model_validator(mode="after")
    def enforce_nfc_and_bounds(self) -> ChildSearchHit:
        self.chunk_id = normalize_nfc(self.chunk_id)
        self.parent_id = normalize_nfc(self.parent_id)
        self.doc_id = normalize_nfc(self.doc_id)
        self.text = normalize_nfc(self.text)
        self.hierarchy_path = normalize_nfc(self.hierarchy_path)
        if self.end_char < self.start_char:
            raise ValueError(f"end_char ({self.end_char}) phải >= start_char ({self.start_char}).")
        return self


class BM25Retriever:
    """Okapi BM25 tiếng Việt đồng nhất tokenizer `text_norm.py`, hỗ trợ lưu/tải JSON an toàn."""

    def __init__(
        self,
        bm25_cfg: Combo1BM25Config,
        nlp_cfg: NLPConfig,
        *,
        segmenter: WordSegmenter | None = None,
    ) -> None:
        self.cfg = bm25_cfg
        self.nlp_cfg = nlp_cfg
        self.segmenter = segmenter or create_word_segmenter(nlp_cfg)

        self._chunks: list[Combo1ChildChunk] = []
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_freq: Counter[str] = Counter()
        self._avgdl: float = 0.0

    @property
    def size(self) -> int:
        return len(self._chunks)

    def _tokenize(self, text: str) -> list[str]:
        return tokenize_for_bm25(
            normalize_nfc(text),
            self.segmenter,
            lowercase=self.nlp_cfg.lowercase_for_bm25,
            strip_punctuation=True,
        )

    def fit(self, chunks: Sequence[Combo1ChildChunk]) -> int:
        """Lập chỉ mục danh sách `Combo1ChildChunk` (gồm cả `hierarchy_path` và nội dung)."""
        self._chunks = list(chunks)
        self._doc_term_freqs = []
        self._doc_lengths = []
        self._doc_freq = Counter()

        for chunk in self._chunks:
            searchable = (
                f"{chunk.hierarchy_path} {chunk.text}" if chunk.hierarchy_path else chunk.text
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
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, *, top_k: int | None = None) -> list[ChildSearchHit]:
        """Truy hồi top-k Child Chunks theo điểm Okapi BM25 tiếng Việt."""
        if not self._chunks:
            return []

        k_limit = top_k if top_k is not None else self.cfg.top_k
        query_tokens = self._tokenize(normalize_nfc(query))
        if not query_tokens or self._avgdl <= 0.0:
            return []

        k1 = self.cfg.k1
        b = self.cfg.b
        scored: list[tuple[float, Combo1ChildChunk]] = []

        for chunk, tf, doc_len in zip(
            self._chunks, self._doc_term_freqs, self._doc_lengths, strict=True
        ):
            score = 0.0
            norm = 1.0 - b + b * (doc_len / self._avgdl)
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                score += self._idf(term) * (freq * (k1 + 1.0)) / (freq + k1 * norm)
            if score > 0.0:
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
                source="bm25",
            )
            for idx, (score, chunk) in enumerate(scored[:k_limit], start=1)
        ]

    def save(self, path: Path | str) -> Path:
        """Lưu toàn bộ chỉ mục BM25 ra tệp JSON UTF-8 an toàn (không dùng pickle)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "combo1-bm25-v1",
            "segmenter": self.segmenter.name,
            "avgdl": self._avgdl,
            "doc_lengths": self._doc_lengths,
            "doc_freq": dict(self._doc_freq),
            "doc_term_freqs": [dict(tf) for tf in self._doc_term_freqs],
            "chunks": [chunk.model_dump(mode="json") for chunk in self._chunks],
        }
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load(
        cls,
        path: Path | str,
        bm25_cfg: Combo1BM25Config,
        nlp_cfg: NLPConfig,
        *,
        segmenter: WordSegmenter | None = None,
        strict_segmenter: bool = True,
    ) -> BM25Retriever:
        """Tải lại chỉ mục BM25 từ tệp JSON, kiểm chứng đồng nhất bộ tách từ tiếng Việt."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp chỉ mục BM25: {in_path}")

        payload = json.loads(in_path.read_text(encoding="utf-8"))
        instance = cls(bm25_cfg, nlp_cfg, segmenter=segmenter)
        saved_segmenter = payload.get("segmenter")
        if (
            strict_segmenter
            and saved_segmenter is not None
            and str(saved_segmenter) != instance.segmenter.name
        ):
            raise ValueError(
                f"Lệch bộ tách từ tiếng Việt khi nạp BM25 index: index dùng '{saved_segmenter}', "
                f"trong khi cấu hình hiện tại dùng '{instance.segmenter.name}'."
            )
        instance._chunks = [Combo1ChildChunk.model_validate(c) for c in payload["chunks"]]
        instance._doc_term_freqs = [
            Counter({normalize_nfc(str(k)): int(v) for k, v in tf.items()})
            for tf in payload["doc_term_freqs"]
        ]
        instance._doc_lengths = [int(x) for x in payload["doc_lengths"]]
        instance._doc_freq = Counter(
            {normalize_nfc(str(k)): int(v) for k, v in payload["doc_freq"].items()}
        )
        instance._avgdl = float(payload["avgdl"])
        return instance

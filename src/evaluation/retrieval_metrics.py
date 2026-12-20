"""Đánh giá chất lượng truy hồi: Recall@k, MRR@k, NDCG@k và so sánh BM25 vs Dense vs Hybrid."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.ingestion.text_norm import normalize_nfc


class RetrievalQueryCase(BaseModel):
    """Một truy vấn đánh giá kèm tập mã mục/chunk liên quan chuẩn."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    relevant_ids: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def enforce_nfc(self) -> RetrievalQueryCase:
        self.query_id = normalize_nfc(self.query_id)
        self.question = normalize_nfc(self.question)
        self.relevant_ids = [normalize_nfc(rid) for rid in self.relevant_ids]
        return self


class RetrievalEvalSummary(BaseModel):
    """Tổng hợp chỉ số Recall@k, MRR@k và NDCG@k cho một cấu hình truy hồi."""

    model_config = ConfigDict(extra="forbid")

    method_name: str = Field(min_length=1)
    num_queries: int = Field(ge=1)
    recall_at_k: dict[int, float]
    mrr_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Tính Recall@k (tỷ lệ tài liệu liên quan tìm thấy trong top-k kết quả không trùng lặp)."""
    if k <= 0:
        raise ValueError("k phải lớn hơn 0.")
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    top_k = list(dict.fromkeys(retrieved_ids))[:k]
    hits = sum(1 for item in top_k if item in rel_set)
    return hits / len(rel_set)


def reciprocal_rank_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Tính Reciprocal Rank@k (1 / rank của tài liệu liên quan đầu tiên trong top-k)."""
    if k <= 0:
        raise ValueError("k phải lớn hơn 0.")
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    top_k = list(dict.fromkeys(retrieved_ids))[:k]
    for idx, item in enumerate(top_k, start=1):
        if item in rel_set:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> float:
    """Tính binary NDCG@k trên danh sách truy hồi đã khử trùng lặp."""
    if k <= 0:
        raise ValueError("k phải lớn hơn 0.")
    rel_set = set(relevant_ids)
    if not rel_set:
        return 0.0
    top_k = list(dict.fromkeys(retrieved_ids))[:k]

    dcg = 0.0
    for idx, item in enumerate(top_k, start=1):
        if item in rel_set:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_retrieval_rankings(
    cases: Sequence[RetrievalQueryCase],
    rankings_by_query_id: Mapping[str, Sequence[str]],
    *,
    method_name: str,
    ks: Sequence[int] = (1, 3, 5),
) -> RetrievalEvalSummary:
    """Tính trung bình Recall@k, MRR@k và NDCG@k trên toàn bộ tập truy vấn."""
    if not cases:
        raise ValueError("Danh sách truy vấn đánh giá không được rỗng.")
    valid_ks = sorted({int(k) for k in ks})
    if not valid_ks or valid_ks[0] <= 0:
        raise ValueError("Danh sách ks phải chứa các số nguyên dương.")

    recall_totals: dict[int, float] = {k: 0.0 for k in valid_ks}
    mrr_totals: dict[int, float] = {k: 0.0 for k in valid_ks}
    ndcg_totals: dict[int, float] = {k: 0.0 for k in valid_ks}

    for case in cases:
        retrieved = rankings_by_query_id.get(case.query_id, ())
        for k in valid_ks:
            recall_totals[k] += recall_at_k(retrieved, case.relevant_ids, k)
            mrr_totals[k] += reciprocal_rank_at_k(retrieved, case.relevant_ids, k)
            ndcg_totals[k] += ndcg_at_k(retrieved, case.relevant_ids, k)

    n = len(cases)
    return RetrievalEvalSummary(
        method_name=method_name,
        num_queries=n,
        recall_at_k={k: round(recall_totals[k] / n, 6) for k in valid_ks},
        mrr_at_k={k: round(mrr_totals[k] / n, 6) for k in valid_ks},
        ndcg_at_k={k: round(ndcg_totals[k] / n, 6) for k in valid_ks},
    )


def compare_retrieval_methods(
    cases: Sequence[RetrievalQueryCase],
    rankings_by_method: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> dict[str, RetrievalEvalSummary]:
    """Đánh giá đồng thời nhiều phương pháp (BM25, Dense, Hybrid RRF, Hybrid + Reranker)."""
    return {
        method: evaluate_retrieval_rankings(
            cases,
            rankings,
            method_name=method,
            ks=ks,
        )
        for method, rankings in rankings_by_method.items()
    }

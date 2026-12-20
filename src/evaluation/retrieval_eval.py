"""Đánh giá truy hồi Combo 1: so sánh 4 cấu hình (bm25, dense, hybrid_rrf, hybrid_rerank)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig
from src.evaluation.logger import (
    EvalLogRecord,
    LatencyBreakdown,
    RegressionJSONLLogger,
    RetrievedChunkLog,
)
from src.evaluation.retrieval_metrics import (
    RetrievalEvalSummary,
    RetrievalQueryCase,
    evaluate_retrieval_rankings,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from src.ingestion.text_norm import normalize_nfc
from src.retrieval.hybrid_retriever import (
    Combo1HybridRetriever,
    ExpandedParentResult,
    RetrievalMode,
)

DEFAULT_BENCHMARK_MODES: tuple[RetrievalMode, ...] = (
    "bm25",
    "dense",
    "hybrid_rrf",
    "hybrid_rerank",
)


class Combo1RetrievalBenchmarkCase(BaseModel):
    """Một câu hỏi đánh giá truy hồi kèm nhãn đích (`parent_id` hoặc thẻ `hierarchy_path`)."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    relevant_targets: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def enforce_nfc(self) -> Combo1RetrievalBenchmarkCase:
        self.question = normalize_nfc(self.question)
        self.relevant_targets = [normalize_nfc(t) for t in self.relevant_targets]
        return self


class Combo1RetrievalBenchmarkReport(BaseModel):
    """Báo cáo tổng hợp 4 cấu hình truy hồi kèm bảng Markdown và đường dẫn log JSONL."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    config_hash: str
    ks: list[int]
    summaries: dict[str, RetrievalEvalSummary]
    markdown_table: str
    jsonl_log_path: str | None = None
    markdown_report_path: str | None = None


@lru_cache(maxsize=2048)
def _compile_boundary_pattern(token: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![^\W_]){re.escape(token)}(?![^\W_])")


def _part_matches_with_boundary(part: str, raw_haystack: str, folded_haystack: str) -> bool:
    """So khớp chính xác theo biên chữ-số tiếng Việt (tránh `Điều 1` khớp nhầm `Điều 10`)."""
    p_lower = normalize_nfc(part).strip().lower()
    if not p_lower:
        return False
    p_folded = p_lower.replace("/", "_").replace("đ", "d")
    if _compile_boundary_pattern(p_lower).search(raw_haystack):
        return True
    return _compile_boundary_pattern(p_folded).search(folded_haystack) is not None


def target_matches_haystack(target: str, haystack: str) -> bool:
    """Kiểm tra nhãn đích (hỗ trợ nhãn tổ hợp `doc_id::Điều X`) có khớp `haystack` theo biên từ."""
    h_lower = normalize_nfc(haystack).lower()
    h_folded = h_lower.replace("/", "_").replace("đ", "d")
    parts = [p.strip() for p in target.split("::") if p.strip()]
    if not parts:
        return False
    return all(_part_matches_with_boundary(part, h_lower, h_folded) for part in parts)


def _resolve_parent_target_key(
    parent: ExpandedParentResult,
    relevant_targets: Sequence[str],
) -> str:
    """Ánh xạ `ExpandedParentResult` sang nhãn đích (`parent_id`, `hierarchy_path`, `doc_id`)."""
    if parent.parent_id in relevant_targets:
        return parent.parent_id
    haystack = f"{parent.hierarchy_path} {parent.doc_id}"
    for target in relevant_targets:
        if target_matches_haystack(target, haystack):
            return target
    return parent.parent_id


def render_retrieval_markdown_table(
    summaries: Mapping[str, RetrievalEvalSummary],
    ks: Sequence[int],
) -> str:
    """Xuất bảng Markdown so sánh Recall@k, MRR@k và NDCG@k giữa các cấu hình truy hồi."""
    ordered_ks = sorted({int(k) for k in ks})
    headers = ["Cấu hình"]
    for k in ordered_ks:
        headers.append(f"Recall@{k}")
    for k in ordered_ks:
        headers.append(f"MRR@{k}")
    for k in ordered_ks:
        headers.append(f"NDCG@{k}")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | " + " | ".join("---:" for _ in headers[1:]) + " |",
    ]

    for mode_name, summary in summaries.items():
        row = [f"`{mode_name}`"]
        for k in ordered_ks:
            row.append(f"{summary.recall_at_k.get(k, 0.0):.4f}")
        for k in ordered_ks:
            row.append(f"{summary.mrr_at_k.get(k, 0.0):.4f}")
        for k in ordered_ks:
            row.append(f"{summary.ndcg_at_k.get(k, 0.0):.4f}")
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines) + "\n"


def run_combo1_retrieval_benchmark(
    retriever: Combo1HybridRetriever,
    cases: Sequence[Combo1RetrievalBenchmarkCase],
    cfg: AppConfig,
    *,
    modes: Sequence[RetrievalMode] = DEFAULT_BENCHMARK_MODES,
    output_dir: Path | None = None,
    run_id: str | None = None,
    write_markdown_report: bool = True,
) -> Combo1RetrievalBenchmarkReport:
    """Chạy benchmark 4 cấu hình truy hồi, xuất bảng Markdown và ghi log JSONL vào eval_logs."""
    if not cases:
        raise ValueError("Danh sách truy vấn đánh giá không được rỗng.")

    ks = sorted({int(k) for k in cfg.rag.evaluation.ks})
    max_k = max(ks)
    effective_run_id = run_id or f"retrieval_combo1_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    cfg_hash = cfg.config_hash()

    eval_cases = [
        RetrievalQueryCase(
            query_id=c.query_id,
            question=c.question,
            relevant_ids=c.relevant_targets,
        )
        for c in cases
    ]

    summaries: dict[str, RetrievalEvalSummary] = {}
    all_log_records: list[EvalLogRecord] = []

    for mode in modes:
        rankings: dict[str, list[str]] = {}
        for case in cases:
            out = retriever.retrieve(case.question, mode=mode, top_k=max_k)
            mapped_ids = [
                _resolve_parent_target_key(parent, case.relevant_targets) for parent in out.parents
            ]
            rankings[case.query_id] = mapped_ids

            per_query_metrics: dict[str, float | int | bool | str] = {
                "mode": mode,
                "top_rerank_score": out.top_rerank_score,
                "early_abstention_triggered": out.early_abstention_triggered,
            }
            for k in ks:
                per_query_metrics[f"recall_at_{k}"] = round(
                    recall_at_k(mapped_ids, case.relevant_targets, k), 6
                )
                per_query_metrics[f"mrr_at_{k}"] = round(
                    reciprocal_rank_at_k(mapped_ids, case.relevant_targets, k), 6
                )
                per_query_metrics[f"ndcg_at_{k}"] = round(
                    ndcg_at_k(mapped_ids, case.relevant_targets, k), 6
                )

            total_ms = round(out.retrieval_ms + out.rerank_ms + out.expansion_ms, 3)
            all_log_records.append(
                EvalLogRecord(
                    run_id=effective_run_id,
                    milestone=f"milestone_3_combo1_{mode}",
                    config_hash=cfg_hash,
                    sample_id=f"{mode}:{case.query_id}",
                    question=case.question,
                    retrieved_chunks=[
                        RetrievedChunkLog(
                            chunk_id=(
                                p.matched_child_ids[0] if p.matched_child_ids else p.parent_id
                            ),
                            parent_id=p.parent_id,
                            doc_id=p.doc_id,
                            rank=p.rank,
                            score=p.score,
                            text=p.text,
                        )
                        for p in out.parents
                    ],
                    route="abstain" if out.early_abstention_triggered else "hybrid_rag",
                    prompt=None,
                    answer="",
                    latency_ms=LatencyBreakdown(
                        retrieval_ms=out.retrieval_ms,
                        rerank_ms=out.rerank_ms,
                        total_ms=total_ms,
                    ),
                    metrics=per_query_metrics,
                )
            )

        summaries[mode] = evaluate_retrieval_rankings(
            eval_cases,
            rankings,
            method_name=mode,
            ks=ks,
        )

    markdown_table = render_retrieval_markdown_table(summaries, ks)

    target_dir = output_dir or cfg.resolve_path(cfg.rag.evaluation.eval_log_dir)
    logger = RegressionJSONLLogger(target_dir, effective_run_id)
    jsonl_path = logger.log_many(all_log_records)

    md_path_str: str | None = None
    if write_markdown_report:
        md_file = target_dir / f"{effective_run_id}.md"
        report_content = (
            f"# Báo cáo Đánh giá Truy hồi Combo 1 (`{effective_run_id}`)\n\n"
            f"- **Config Hash**: `{cfg_hash}`\n"
            f"- **Số truy vấn**: {len(cases)}\n"
            f"- **Các mức k**: {ks}\n\n"
            f"{markdown_table}"
        )
        md_file.write_text(report_content, encoding="utf-8")
        md_path_str = str(md_file.resolve())

    return Combo1RetrievalBenchmarkReport(
        run_id=effective_run_id,
        config_hash=cfg_hash,
        ks=ks,
        summaries=summaries,
        markdown_table=markdown_table,
        jsonl_log_path=str(jsonl_path.resolve()),
        markdown_report_path=md_path_str,
    )

"""Chạy tổng hợp thực nghiệm Baseline cục bộ trên dữ liệu thật và xuất báo cáo Markdown.

Bao phủ đủ 3 tầng thực nghiệm offline không cần GPU nặng:
1. Milestone 2: Overfit-1-Batch kiểm chứng hội tụ pipeline Extractive QA.
2. Milestone 3: Ablation 4 cấu hình (`bm25`, `dense`, `hybrid_rrf`, `hybrid_rerank`) trên
   245 câu hỏi pháp luật trả lời được của `NamSyntax/Vietnamese-Legal-QA-RAG`.
3. Milestone 4: Đánh giá Cascade Smart Router trên trọn bộ 420 mẫu pháp luật 3 nhánh
   (`factoid` / `multi-hop` / `unanswerable`) kèm Error Analysis & Latency P50/P95.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from src.config import load_config
from src.evaluation.rag_eval import format_combo1_rag_report_markdown, run_rag_benchmark_eval
from src.evaluation.retrieval_eval import run_rag_benchmark_retrieval_eval
from src.extractive.trainer import run_hf_overfit_one_batch


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Xuất báo cáo tổng hợp thực nghiệm M2–M4 trên dữ liệu pháp luật công khai."
    )
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Giới hạn số câu hỏi cho M3 & M4 (bỏ trống để chạy trọn bộ 245 / 420 mẫu).",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=Path("outputs/reports/local_baseline_report.md"),
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config_dir)
    print("[1/3] Chạy Milestone 2 — Overfit-1-Batch...", flush=True)
    m2_report = run_hf_overfit_one_batch(cfg, allow_numpy_fallback=True)

    print("[2/3] Chạy Milestone 3 — Ablation 4 cấu hình Retrieval trên NamSyntax...", flush=True)
    m3_report = run_rag_benchmark_retrieval_eval(cfg, max_cases=args.max_cases)

    print("[3/3] Chạy Milestone 4 — Đánh giá Cascade Smart Router 3 nhánh...", flush=True)
    m4_report, _ = run_rag_benchmark_eval(cfg, max_cases=args.max_cases)

    now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    sections = [
        "# Báo cáo Tổng hợp Thực nghiệm Baseline Cục bộ (`vn-qa-rag`)",
        "",
        f"- **Thời điểm chạy**: `{now_utc}`",
        f"- **Config Hash**: `{cfg.config_hash()[:16]}...`",
        f"- **Bộ dữ liệu**: `{cfg.base.datasets.extractive.hf_repo_id}` (M2) · "
        f"`{cfg.base.datasets.rag_benchmark.hf_repo_id}` (M3–M4)",
        "",
        "---",
        "",
        "## Milestone 2 — Overfit-1-Batch Verification",
        "",
        "| Chỉ số | Giá trị |",
        "| :--- | ---: |",
        f"| Passed | `{m2_report.passed}` |",
        f"| Initial → Final Loss | `{m2_report.initial_loss:.4f}` → `{m2_report.final_loss:.6f}` |",
        f"| Overall EM / F1 | `{m2_report.eval_result.overall.exact:.4f}` / "
        f"`{m2_report.eval_result.overall.f1:.4f}` |",
        f"| HasAns EM / NoAns EM | `{m2_report.eval_result.has_ans.exact:.4f}` / "
        f"`{m2_report.eval_result.no_ans.exact:.4f}` |",
        "",
        "---",
        "",
        f"## Milestone 3 — Ablation Truy hồi 4 Cấu hình (`{m3_report.run_id}`)",
        "",
        m3_report.markdown_table.strip(),
        "",
        "---",
        "",
        format_combo1_rag_report_markdown(m4_report).strip(),
        "",
    ]

    out_path = cfg.resolve_path(args.output_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(sections)
    out_path.write_text(content, encoding="utf-8")
    print(f"\n=== ĐÃ XUẤT BÁO CÁO TỔNG HỢP: {out_path} ===\n", flush=True)
    print(content, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

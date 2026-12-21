"""Tải bộ dữ liệu Hugging Face chuẩn của dự án về `data/raw/` (bị .gitignore, không push Git).

Combo Public mặc định trong `configs/base.yaml` (KHÔNG cần `HF_TOKEN`):
1. `taidng/UIT-ViQuAD2.0` -> `data/raw/uit_viquad2/{train,validation,test}.json`
2. `thangvip/vietnamese-legal-qa` -> `data/raw/thangvip_legal_qa/` (văn bản luật + QA splits)
3. `NamSyntax/Vietnamese-Legal-QA-RAG` -> `data/raw/namsyntax_legal_rag/` (420 mẫu 3 nhánh)
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import AppConfig, load_config
from src.extractive.dataset import ExtractiveExample, load_viquad2_examples
from src.ingestion.hf_datasets import (
    build_namsyntax_corpus_and_cases,
    load_hf_viquad2_split,
    load_legal_rag_benchmark,
    load_vlsp_legal_corpus,
    load_vlsp_qa_non_reasoning,
    save_legal_rag_benchmark_jsonl,
    save_parsed_documents_jsonl,
    split_vlsp_qa_deterministic,
)


def _has_hf_token(cfg: AppConfig) -> bool:
    if cfg.env.hf_token is not None and cfg.env.hf_token.get_secret_value().strip():
        return True
    return bool(os.environ.get("HF_TOKEN", "").strip())


def _examples_to_squad_v2_payload(
    examples: Sequence[ExtractiveExample],
    *,
    version: str,
) -> dict[str, Any]:
    """Gom `ExtractiveExample` chuẩn NFC về định dạng SQuAD v2.0 / UIT-ViQuAD 2.0 chuẩn."""
    by_title: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    seen_ids: set[str] = set()

    for ex in examples:
        qa_id = ex.id
        if qa_id in seen_ids:
            suffix = 2
            while f"{qa_id}__{suffix}" in seen_ids:
                suffix += 1
            qa_id = f"{qa_id}__{suffix}"
        seen_ids.add(qa_id)

        qa_entry: dict[str, Any] = {
            "id": qa_id,
            "question": ex.question,
            "answers": [{"text": ans.text, "answer_start": ans.answer_start} for ans in ex.answers],
            "is_impossible": ex.is_impossible,
        }
        if ex.plausible_answers:
            qa_entry["plausible_answers"] = [
                {"text": ans.text, "answer_start": ans.answer_start} for ans in ex.plausible_answers
            ]
        by_title[ex.title or "UIT-ViQuAD2.0"][ex.context].append(qa_entry)

    articles = [
        {
            "title": title,
            "paragraphs": [{"context": context, "qas": qas} for context, qas in ctx_map.items()],
        }
        for title, ctx_map in by_title.items()
    ]
    return {"version": version, "data": articles}


def download_uit_viquad2(
    cfg: AppConfig,
    *,
    raw_dir: Path,
    max_per_split: int | None = None,
) -> dict[str, Any]:
    """Tải đầy đủ `train`, `validation`, `test` của `UIT-ViQuAD2.0` về `data/raw/uit_viquad2/`."""
    ds_cfg = cfg.base.datasets.extractive
    out_dir = raw_dir / "uit_viquad2"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = [ds_cfg.train_split, ds_cfg.validation_split, ds_cfg.test_split]
    stats: dict[str, Any] = {"repo_id": ds_cfg.hf_repo_id, "splits": {}}

    for split_name in splits:
        print(
            f"[UIT-ViQuAD2.0] Đang tải split '{split_name}' từ {ds_cfg.hf_repo_id}...",
            flush=True,
        )
        examples = load_hf_viquad2_split(
            cfg,
            split=split_name,
            max_samples=max_per_split,
        )
        payload = _examples_to_squad_v2_payload(
            examples, version=f"{ds_cfg.hf_repo_id}:{split_name}"
        )
        target_file = out_dir / f"{split_name}.json"
        target_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        verified = load_viquad2_examples(target_file, require_nfc=True)
        n_has_ans = sum(1 for ex in verified if not ex.is_impossible)
        n_no_ans = sum(1 for ex in verified if ex.is_impossible)
        size_mb = round(target_file.stat().st_size / (1024 * 1024), 2)
        stats["splits"][split_name] = {
            "path": str(target_file),
            "total": len(verified),
            "has_ans": n_has_ans,
            "no_ans": n_no_ans,
            "size_mb": size_mb,
        }
        print(
            f"  [OK] {target_file.name}: {len(verified)} mẫu "
            f"(HasAns={n_has_ans}, NoAns={n_no_ans}, {size_mb} MB) — NFC & Offset PASS",
            flush=True,
        )

    return stats


def download_legal_corpus(
    cfg: AppConfig,
    *,
    raw_dir: Path,
    max_docs: int | None = None,
    sync_to_processed: bool = True,
) -> dict[str, Any]:
    """Tải kho văn bản luật (`thangvip/vietnamese-legal-qa` hoặc VLSP 2025) chuẩn NFC."""
    ds_cfg = cfg.base.datasets.legal_corpus
    effective_max = (
        ds_cfg.max_documents if max_docs is None else (None if max_docs <= 0 else max_docs)
    )
    limit_label = "FULL" if effective_max is None else str(effective_max)
    print(
        f"[Legal Corpus] Đang tải ({limit_label} văn bản) từ {ds_cfg.hf_repo_id}...",
        flush=True,
    )
    use_stream = ds_cfg.gated
    docs = load_vlsp_legal_corpus(cfg, max_documents=effective_max, streaming=use_stream)
    folder_name = (
        "thangvip_legal_qa" if "thangvip" in ds_cfg.hf_repo_id.lower() else "vlsp2025_legal_corpus"
    )
    out_dir = raw_dir / folder_name
    out_path = save_parsed_documents_jsonl(docs, out_dir / "legal_corpus_docs.jsonl")
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)

    processed_copy: str | None = None
    if sync_to_processed:
        proc_path = cfg.resolve_path(ds_cfg.export_jsonl_path)
        save_parsed_documents_jsonl(docs, proc_path)
        processed_copy = str(proc_path)

    print(
        f"  [OK] {out_path.name}: {len(docs)} văn bản pháp luật ({size_mb} MB)",
        flush=True,
    )
    return {
        "repo_id": ds_cfg.hf_repo_id,
        "path": str(out_path),
        "processed_copy": processed_copy,
        "num_documents": len(docs),
        "size_mb": size_mb,
    }


def download_legal_qa(
    cfg: AppConfig,
    *,
    raw_dir: Path,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Tải tập QA pháp luật (`thangvip/vietnamese-legal-qa` hoặc VLSP) tách `train`/`val`/`test`."""
    qa_cfg = cfg.base.datasets.legal_qa
    effective_max = None if (max_samples is None or max_samples <= 0) else max_samples
    limit_label = "FULL" if effective_max is None else str(effective_max)
    print(
        f"[Legal QA] Đang tải ({limit_label} mẫu) từ {qa_cfg.hf_repo_id}...",
        flush=True,
    )
    samples = load_vlsp_qa_non_reasoning(cfg, max_samples=effective_max)
    train_s, val_s, test_s = split_vlsp_qa_deterministic(
        samples,
        val_ratio=qa_cfg.val_ratio,
        test_ratio=qa_cfg.test_ratio,
        seed=cfg.base.project.seed,
    )
    folder_name = (
        "thangvip_legal_qa"
        if "thangvip" in qa_cfg.hf_repo_id.lower()
        else "vlsp2025_qa_non_reasoning"
    )
    out_dir = raw_dir / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, Any] = {}
    for split_name, subset in (("train", train_s), ("val", val_s), ("test", test_s)):
        target = out_dir / f"{split_name}.jsonl"
        with target.open("w", encoding="utf-8") as fh:
            for item in subset:
                fh.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n")
        size_mb = round(target.stat().st_size / (1024 * 1024), 2)
        split_stats[split_name] = {
            "path": str(target),
            "total": len(subset),
            "size_mb": size_mb,
        }
        print(f"  [OK] {target.name}: {len(subset)} mẫu ({size_mb} MB)", flush=True)

    return {
        "repo_id": qa_cfg.hf_repo_id,
        "total": len(samples),
        "splits": split_stats,
    }


def download_rag_benchmark(
    cfg: AppConfig,
    *,
    raw_dir: Path,
    max_samples: int | None = None,
    sync_to_processed: bool = True,
) -> dict[str, Any]:
    """Tải bộ benchmark RAG 3 nhánh (`NamSyntax/Vietnamese-Legal-QA-RAG`) về `data/raw/`."""
    bench_cfg = cfg.base.datasets.rag_benchmark
    effective_max = None if (max_samples is None or max_samples <= 0) else max_samples
    print(
        f"[RAG Benchmark] Đang tải từ {bench_cfg.hf_repo_id}...",
        flush=True,
    )
    samples = load_legal_rag_benchmark(cfg, max_samples=effective_max)
    out_dir = raw_dir / "namsyntax_legal_rag"
    bench_path = save_legal_rag_benchmark_jsonl(samples, out_dir / "legal_rag_benchmark.jsonl")
    docs, ret_cases, rag_cases = build_namsyntax_corpus_and_cases(
        samples, repo_id=bench_cfg.hf_repo_id
    )
    corpus_path = save_parsed_documents_jsonl(docs, out_dir / "legal_rag_corpus.jsonl")

    if sync_to_processed:
        save_legal_rag_benchmark_jsonl(samples, cfg.resolve_path(bench_cfg.export_jsonl_path))

    type_counts: dict[str, int] = {}
    for s in samples:
        type_counts[s.question_type] = type_counts.get(s.question_type, 0) + 1
    size_mb = round(bench_path.stat().st_size / (1024 * 1024), 2)
    print(
        f"  [OK] {bench_path.name}: {len(samples)} mẫu ({type_counts}) | "
        f"{len(docs)} ngữ cảnh độc lập | {len(ret_cases)} ca M3 | {len(rag_cases)} ca M4 "
        f"({size_mb} MB)",
        flush=True,
    )
    return {
        "repo_id": bench_cfg.hf_repo_id,
        "benchmark_path": str(bench_path),
        "corpus_path": str(corpus_path),
        "total": len(samples),
        "question_types": type_counts,
        "num_unique_contexts": len(docs),
        "size_mb": size_mb,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tải các bộ dữ liệu Hugging Face chuẩn của vn-qa-rag về data/raw/ (chuẩn NFC)."
    )
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("all", "viquad", "legal_corpus", "legal_qa", "rag_benchmark"),
        default=["all"],
        help="Chọn bộ dữ liệu cần tải (mặc định: all).",
    )
    parser.add_argument(
        "--max-viquad-per-split",
        type=int,
        default=None,
        help="Giới hạn số mẫu mỗi split của UIT-ViQuAD2.0 (bỏ trống để tải full).",
    )
    parser.add_argument(
        "--max-legal-docs",
        type=int,
        default=None,
        help="Số văn bản luật tối đa (mặc định lấy từ base.yaml; truyền 0 để tải full).",
    )
    parser.add_argument(
        "--max-legal-qa",
        type=int,
        default=None,
        help="Giới hạn số mẫu Legal QA (bỏ trống hoặc 0 để tải full).",
    )
    parser.add_argument(
        "--max-rag-benchmark",
        type=int,
        default=None,
        help="Giới hạn số mẫu RAG Benchmark (bỏ trống hoặc 0 để tải full 420 mẫu).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config_dir)
    raw_dir = cfg.resolve_path(cfg.base.paths.data_raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    selected = set(args.datasets)
    run_all = "all" in selected
    manifest_path = raw_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["updated_at_utc"] = datetime.now(UTC).isoformat()
    datasets_meta = manifest.setdefault("datasets", {})

    if run_all or "viquad" in selected:
        datasets_meta["uit_viquad2"] = download_uit_viquad2(
            cfg,
            raw_dir=raw_dir,
            max_per_split=args.max_viquad_per_split,
        )

    if run_all or "legal_corpus" in selected:
        if cfg.base.datasets.legal_corpus.gated and not _has_hf_token(cfg):
            msg = (
                f"Bỏ qua `{cfg.base.datasets.legal_corpus.hf_repo_id}` "
                "vì repo gated thiếu HF_TOKEN."
            )
            if not run_all:
                raise RuntimeError(msg)
            print(msg, flush=True)
        else:
            datasets_meta["legal_corpus"] = download_legal_corpus(
                cfg,
                raw_dir=raw_dir,
                max_docs=args.max_legal_docs,
            )

    if run_all or "legal_qa" in selected:
        if cfg.base.datasets.legal_qa.gated and not _has_hf_token(cfg):
            msg = f"Bỏ qua `{cfg.base.datasets.legal_qa.hf_repo_id}` vì repo gated thiếu HF_TOKEN."
            if not run_all:
                raise RuntimeError(msg)
            print(msg, flush=True)
        else:
            datasets_meta["legal_qa"] = download_legal_qa(
                cfg,
                raw_dir=raw_dir,
                max_samples=args.max_legal_qa,
            )

    if run_all or "rag_benchmark" in selected:
        datasets_meta["rag_benchmark"] = download_rag_benchmark(
            cfg,
            raw_dir=raw_dir,
            max_samples=args.max_rag_benchmark,
        )

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nĐã cập nhật manifest tại: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

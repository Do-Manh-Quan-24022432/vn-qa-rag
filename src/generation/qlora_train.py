"""Script huấn luyện QLoRA 4-bit cho Verifiable Vietnamese RAG (chạy trên Google Colab GPU)."""

from __future__ import annotations

import argparse
import inspect
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.config import AppConfig, load_config
from src.extractive.dataset import load_viquad2_examples
from src.generation.prompt_builder import render_system_prompt
from src.generation.prompting import format_qlora_sft_example
from src.ingestion.hf_datasets import (
    VLSP2025QASample,
    load_vlsp_qa_non_reasoning,
    parse_thangvip_qa_row,
    parse_vlsp_qa_row,
    split_vlsp_qa_deterministic,
)
from src.ingestion.parser import SectionMetadata
from src.ingestion.text_norm import normalize_nfc
from src.retrieval.hybrid import RetrievedParent


class QLoRAOverfitReport(BaseModel):
    """Kết quả bài kiểm thử Overfit-1-Batch bắt buộc trước khi huấn luyện QLoRA thật."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    base_model: str
    num_steps: int = Field(ge=1)
    initial_loss: float
    final_loss: float
    target_max_loss: float


def build_qlora_sft_records_from_viquad(
    viquad_path: Path,
    cfg: AppConfig,
) -> list[dict[str, Any]]:
    """Chuyển đổi dữ liệu UIT-ViQuAD 2.0 thành mẫu SFT chat gắn trích dẫn `[1]` và abstention."""
    examples = load_viquad2_examples(viquad_path)
    gen_cfg = cfg.generation.generator
    records: list[dict[str, Any]] = []

    for ex in examples:
        parent = RetrievedParent(
            parent_id=f"{ex.id}:p0",
            doc_id=ex.title or ex.id,
            text=ex.context,
            char_start=0,
            char_end=len(ex.context),
            metadata=SectionMetadata(doc_id=ex.title or ex.id, title=ex.title),
            score=1.0,
            rank=1,
            matched_child_ids=[f"{ex.id}:c0"],
            matched_child_spans=[(0, len(ex.context))],
        )
        if ex.is_impossible or not ex.answers:
            target_answer = gen_cfg.abstention_message
        else:
            ans = ex.answers[0].text
            target_answer = (
                f"Theo tài liệu, {ans} [1]." if gen_cfg.require_inline_citations else ans
            )

        record = format_qlora_sft_example(ex.question, [parent], target_answer, gen_cfg)
        record["sample_id"] = ex.id
        record["is_impossible"] = ex.is_impossible
        records.append(record)

    return records


def build_qlora_sft_records_from_vlsp_qa(
    samples: Sequence[VLSP2025QASample],
    cfg: AppConfig,
) -> list[dict[str, Any]]:
    """Chuyển mẫu `longstnguyen/vlsp2025-qa-non-reasoning` sang SFT chat messages chuẩn NFC."""
    default_sys = render_system_prompt(cfg.generation.generator)
    records: list[dict[str, Any]] = []
    for sample in samples:
        sys_text = sample.system_prompt or default_sys
        records.append(
            {
                "sample_id": sample.sample_id,
                "question": sample.question,
                "cited_law_refs": sample.cited_law_refs,
                "messages": [
                    {"role": "system", "content": normalize_nfc(sys_text)},
                    {"role": "user", "content": sample.question},
                    {"role": "assistant", "content": sample.answer},
                ],
            }
        )
    return records


def load_vlsp_qa_jsonl(jsonl_path: Path) -> list[VLSP2025QASample]:
    """Đọc tệp JSONL QA pháp luật (`VLSP2025QASample`, `thangvip` hoặc ChatML `text`)."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu Legal QA JSONL: {jsonl_path}")
    samples: list[VLSP2025QASample] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if (
                isinstance(row, dict)
                and "sample_id" in row
                and "question" in row
                and "answer" in row
            ):
                samples.append(VLSP2025QASample.model_validate(row))
            elif isinstance(row, dict) and isinstance(row.get("generated_qa_pairs"), list):
                samples.extend(parse_thangvip_qa_row(row, row_index=idx))
            else:
                parsed = parse_vlsp_qa_row(row, index=idx)
                if parsed is not None:
                    samples.append(parsed)
    return samples


def resolve_sft_records(
    cfg: AppConfig,
    *,
    dataset_source: str = "viquad_json",
    dataset_path: Path | None = None,
    max_samples: int | None = None,
    no_resplit: bool = False,
) -> list[dict[str, Any]]:
    """Nạp mẫu SFT QLoRA theo nguồn cấu hình (`viquad_json`, `vlsp_qa_hf`, `vlsp_qa_jsonl`)."""
    if dataset_source == "viquad_json":
        path = dataset_path or cfg.resolve_path(cfg.base.paths.tiny_viquad_path)
        records = build_qlora_sft_records_from_viquad(path, cfg)
        return records[:max_samples] if max_samples is not None else records

    qa_cfg = cfg.base.datasets.legal_qa
    if dataset_source == "vlsp_qa_hf":
        all_samples = load_vlsp_qa_non_reasoning(cfg)
    elif dataset_source == "vlsp_qa_jsonl":
        if dataset_path is None:
            raise ValueError("Nguồn `vlsp_qa_jsonl` yêu cầu truyền --dataset-path.")
        all_samples = load_vlsp_qa_jsonl(dataset_path)
    else:
        raise ValueError(f"Nguồn dữ liệu QLoRA không hỗ trợ: {dataset_source}")

    if no_resplit:
        train_samples = all_samples
    else:
        train_samples, _, _ = split_vlsp_qa_deterministic(
            all_samples,
            val_ratio=qa_cfg.val_ratio,
            test_ratio=qa_cfg.test_ratio,
            seed=cfg.base.project.seed,
        )
    limit = max_samples if max_samples is not None else qa_cfg.max_train_samples
    if limit is not None:
        train_samples = train_samples[:limit]
    return build_qlora_sft_records_from_vlsp_qa(train_samples, cfg)


def save_sft_jsonl(records: Sequence[dict[str, Any]], output_path: Path) -> Path:
    """Lưu danh sách mẫu SFT QLoRA ra tệp JSONL chuẩn UTF-8."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return output_path


def _require_qlora_stack(*, load_in_4bit: bool = True) -> tuple[Any, Any, Any, Any, Any]:
    """Lazy-import stack QLoRA (chỉ yêu cầu trên Google Colab GPU hoặc khi cài [ml,qlora])."""
    try:
        import datasets
        import peft
        import torch
        import transformers
        import trl

        if load_in_4bit:
            import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Nhóm gói huấn luyện QLoRA (`torch`, `transformers`, `peft`, `trl`, `bitsandbytes`) "
            "chưa được cài đặt trong môi trường cục bộ. Hãy chạy trên Google Colab qua "
            "`notebooks/02_train_qlora_colab.ipynb`."
        ) from exc
    return torch, transformers, peft, trl, datasets


def _build_quant_and_lora_configs(
    cfg: AppConfig, torch_mod: Any, transformers_mod: Any, peft_mod: Any
) -> tuple[Any, Any]:
    qlora = cfg.generation.qlora
    compute_dtype = (
        torch_mod.bfloat16 if qlora.bnb_4bit_compute_dtype == "bfloat16" else torch_mod.float16
    )
    bnb_cfg = transformers_mod.BitsAndBytesConfig(
        load_in_4bit=qlora.load_in_4bit,
        bnb_4bit_quant_type=qlora.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=qlora.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    lora_cfg = peft_mod.LoraConfig(
        r=qlora.lora_r,
        lora_alpha=qlora.lora_alpha,
        lora_dropout=qlora.lora_dropout,
        target_modules=qlora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return bnb_cfg, lora_cfg


def _build_sft_config_kwargs(
    sft_config_cls: Any,
    *,
    cfg: AppConfig,
    target_dir: Path,
    overfit_only: bool,
) -> dict[str, Any]:
    """Tạo kwargs `trl.SFTConfig` tương thích cả `trl 0.12-0.14` (`max_seq_length`) và `0.15+`."""
    qlora = cfg.generation.qlora
    kwargs: dict[str, Any] = {
        "output_dir": str(target_dir),
        "num_train_epochs": 1 if overfit_only else qlora.num_train_epochs,
        "max_steps": qlora.overfit_one_batch_steps if overfit_only else -1,
        "per_device_train_batch_size": qlora.per_device_train_batch_size,
        "gradient_accumulation_steps": 1 if overfit_only else qlora.gradient_accumulation_steps,
        "learning_rate": qlora.learning_rate,
        "logging_steps": 1 if overfit_only else qlora.logging_steps,
        "save_strategy": "no" if overfit_only else qlora.save_strategy,
        "fp16": qlora.bnb_4bit_compute_dtype == "float16",
        "bf16": qlora.bnb_4bit_compute_dtype == "bfloat16",
        "seed": cfg.base.project.seed,
        "dataset_text_field": "text",
        "gradient_checkpointing": qlora.gradient_checkpointing,
        "report_to": "none",
    }
    try:
        params = inspect.signature(sft_config_cls.__init__).parameters
    except (TypeError, ValueError):
        params = {}
    if "max_length" in params:
        kwargs["max_length"] = qlora.max_seq_length
    elif "max_seq_length" in params:
        kwargs["max_seq_length"] = qlora.max_seq_length
    else:
        kwargs["max_length"] = qlora.max_seq_length
    return kwargs


def _build_sft_trainer_kwargs(
    sft_trainer_cls: Any,
    *,
    model: Any,
    sft_args: Any,
    train_dataset: Any,
    peft_config: Any,
    tokenizer: Any,
) -> dict[str, Any]:
    """Tạo kwargs cho `trl.SFTTrainer` tương thích cả `processing_class` và `tokenizer`."""
    kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_dataset,
        "peft_config": peft_config,
    }
    try:
        params = inspect.signature(sft_trainer_cls.__init__).parameters
    except (TypeError, ValueError):
        params = {}
    if "processing_class" in params:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:
        kwargs["tokenizer"] = tokenizer
    else:
        kwargs["processing_class"] = tokenizer
    return kwargs


def run_qlora_training(
    cfg: AppConfig,
    *,
    dataset_path: Path | None = None,
    dataset_source: str = "viquad_json",
    max_samples: int | None = None,
    output_dir: Path | None = None,
    overfit_only: bool = False,
    no_resplit: bool = False,
) -> dict[str, Any]:
    """Chạy huấn luyện hoặc Overfit-1-Batch QLoRA 4-bit trên Google Colab GPU."""
    qlora = cfg.generation.qlora
    torch, transformers, peft, trl, datasets = _require_qlora_stack(load_in_4bit=qlora.load_in_4bit)
    target_dir = output_dir or cfg.resolve_path(qlora.output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    records = resolve_sft_records(
        cfg,
        dataset_source=dataset_source,
        dataset_path=dataset_path,
        max_samples=max_samples,
        no_resplit=no_resplit,
    )
    if overfit_only:
        records = records[: max(2, qlora.per_device_train_batch_size)]

    token = cfg.env.hf_token.get_secret_value() if cfg.env.hf_token else None
    tokenizer = transformers.AutoTokenizer.from_pretrained(qlora.base_model, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg, lora_cfg = _build_quant_and_lora_configs(cfg, torch, transformers, peft)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        qlora.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        token=token,
    )
    model.config.use_cache = False
    if qlora.load_in_4bit:
        model = peft.prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=qlora.gradient_checkpointing,
        )

    def _render(rec: dict[str, Any]) -> dict[str, str]:
        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(rec["messages"], tokenize=False)
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in rec["messages"])
        return {"text": text}

    hf_ds = datasets.Dataset.from_list([_render(r) for r in records])

    sft_args = trl.SFTConfig(
        **_build_sft_config_kwargs(
            trl.SFTConfig,
            cfg=cfg,
            target_dir=target_dir,
            overfit_only=overfit_only,
        )
    )

    trainer = trl.SFTTrainer(
        **_build_sft_trainer_kwargs(
            trl.SFTTrainer,
            model=model,
            sft_args=sft_args,
            train_dataset=hf_ds,
            peft_config=lora_cfg,
            tokenizer=tokenizer,
        )
    )
    trainer.train()

    losses = [
        float(entry["loss"])
        for entry in trainer.state.log_history
        if isinstance(entry, dict) and "loss" in entry
    ]
    initial_loss = losses[0] if losses else 0.0
    final_loss = losses[-1] if losses else 0.0

    if overfit_only:
        report = QLoRAOverfitReport(
            passed=bool(losses)
            and final_loss < initial_loss
            and final_loss <= qlora.overfit_target_max_loss,
            base_model=qlora.base_model,
            num_steps=qlora.overfit_one_batch_steps,
            initial_loss=round(initial_loss, 6),
            final_loss=round(final_loss, 6),
            target_max_loss=qlora.overfit_target_max_loss,
        )
        return report.model_dump(mode="json")

    trainer.model.save_pretrained(target_dir)
    tokenizer.save_pretrained(target_dir)
    return {
        "base_model": qlora.base_model,
        "output_dir": str(target_dir.resolve()),
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(final_loss, 6),
        "num_examples": len(records),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI parser cho bước chuẩn bị SFT JSONL, Overfit-1-Batch và huấn luyện QLoRA trên Colab."""
    parser = argparse.ArgumentParser(
        description="CLI huấn luyện QLoRA 4-bit cho Verifiable Vietnamese RAG."
    )
    parser.add_argument(
        "--mode",
        choices=("prepare", "overfit", "train"),
        required=True,
        help="prepare: xuất tệp SFT JSONL; overfit: Overfit-1-Batch; train: huấn luyện QLoRA.",
    )
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument(
        "--dataset-source",
        choices=("viquad_json", "vlsp_qa_hf", "vlsp_qa_jsonl"),
        default="viquad_json",
        help="Nguồn dữ liệu SFT: viquad_json (tiny/SQuAD), vlsp_qa_hf (VLSP 2025), vlsp_qa_jsonl.",
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--no-resplit",
        action="store_true",
        help="Dùng trọn vẹn tệp JSONL đã tách sẵn (ví dụ data/raw/thangvip_legal_qa/train.jsonl).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config_dir)

    if args.mode == "prepare":
        records = resolve_sft_records(
            cfg,
            dataset_source=args.dataset_source,
            dataset_path=args.dataset_path,
            max_samples=args.max_samples,
            no_resplit=args.no_resplit,
        )
        out_file = (args.output_dir or cfg.resolve_path(cfg.base.paths.data_processed_dir)) / (
            "qlora_sft.jsonl"
        )
        saved = save_sft_jsonl(records, out_file)
        print(json.dumps({"saved": str(saved), "num_records": len(records)}, ensure_ascii=False))
        return 0

    result = run_qlora_training(
        cfg,
        dataset_path=args.dataset_path,
        dataset_source=args.dataset_source,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
        overfit_only=(args.mode == "overfit"),
        no_resplit=args.no_resplit,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.mode == "overfit":
        return 0 if result.get("passed") else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

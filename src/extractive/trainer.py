"""Pipeline huấn luyện, Overfit-1-Batch và đánh giá Extractive QA (CLI cho Local & Google Colab)."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.config import AppConfig, load_config
from src.evaluation.logger import (
    CitationSpanLog,
    EvalLogRecord,
    LatencyBreakdown,
    RegressionJSONLLogger,
)
from src.evaluation.metrics import (
    QAGroundTruth,
    ViQuAD2EvalResult,
    compute_exact_match,
    compute_f1,
    evaluate_viquad2,
    metric_max_over_ground_truths,
)
from src.extractive.dataset import (
    ExtractiveExample,
    SubwordTokenizerProtocol,
    WhitespaceSubwordTokenizer,
    build_extractive_features,
    load_viquad2_examples,
)
from src.extractive.model import (
    NumpyLinearSpanModel,
    TrainableExtractiveModelProtocol,
    load_hf_extractive_model_and_tokenizer,
    set_global_seed,
)
from src.extractive.predictor import ExtractivePrediction, postprocess_extractive_predictions
from src.extractive.threshold import (
    ThresholdSweepResult,
    optimize_no_answer_threshold,
    save_threshold_artifact,
)
from src.ingestion.hf_datasets import load_hf_viquad2_split
from src.ingestion.text_utils import WordSegmenter, create_word_segmenter


class OverfitOneBatchReport(BaseModel):
    """Báo cáo kết quả bài kiểm thử bắt buộc Overfit-1-Batch trước khi train thật."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    initial_loss: float
    final_loss: float
    num_steps: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    eval_result: ViQuAD2EvalResult
    log_path: str | None = None


class TrainingSummary(BaseModel):
    """Tóm tắt kết quả huấn luyện Extractive QA và tối ưu ngưỡng No-Answer."""

    model_config = ConfigDict(extra="forbid")

    backbone: str
    best_epoch: int = Field(ge=1)
    best_threshold: float
    best_eval: ViQuAD2EvalResult
    checkpoint_dir: str
    threshold_path: str
    log_path: str | None = None


def examples_to_ground_truths(examples: Sequence[ExtractiveExample]) -> list[QAGroundTruth]:
    """Chuyển danh sách ExtractiveExample thành QAGroundTruth cho hàm đánh giá EM/F1."""
    return [
        QAGroundTruth(
            id=ex.id,
            question=ex.question,
            answers=[ans.text for ans in ex.answers],
            is_impossible=ex.is_impossible,
        )
        for ex in examples
    ]


def select_balanced_tiny_batch(
    examples: Sequence[ExtractiveExample],
    batch_size: int,
) -> list[ExtractiveExample]:
    """Chọn 1 batch cân bằng cả câu trả lời được (`HasAns`) và không trả lời được (`NoAns`)."""
    if batch_size <= 0:
        raise ValueError("batch_size phải dương.")
    if not examples:
        raise ValueError("Danh sách examples không được rỗng.")

    has_ans = [ex for ex in examples if not ex.is_impossible]
    no_ans = [ex for ex in examples if ex.is_impossible]

    selected: list[ExtractiveExample] = []
    idx_h = 0
    idx_n = 0
    while len(selected) < min(batch_size, len(examples)):
        if idx_h < len(has_ans):
            selected.append(has_ans[idx_h])
            idx_h += 1
            if len(selected) >= min(batch_size, len(examples)):
                break
        if idx_n < len(no_ans):
            selected.append(no_ans[idx_n])
            idx_n += 1
    return selected


def evaluate_extractive_model(
    model: TrainableExtractiveModelProtocol,
    tokenizer: SubwordTokenizerProtocol,
    examples: Sequence[ExtractiveExample],
    cfg: AppConfig,
    *,
    segmenter: WordSegmenter | None = None,
    tune_threshold: bool = False,
    log_dir: Path | None = None,
    run_id: str | None = None,
    milestone: str = "milestone_2_extractive",
) -> tuple[ViQuAD2EvalResult, dict[str, ExtractivePrediction], ThresholdSweepResult | None]:
    """Đánh giá mô hình Extractive QA, tùy chọn quét ngưỡng No-Answer và ghi log JSONL."""
    active_segmenter = segmenter or create_word_segmenter(
        cfg.base.nlp, project_root=cfg.project_root
    )
    features = build_extractive_features(
        examples,
        tokenizer,
        cfg.extractive.model,
        segmenter=active_segmenter,
        is_training=False,
    )

    t0 = time.perf_counter()
    logits_list = model.predict_logits(features)
    infer_total_ms = (time.perf_counter() - t0) * 1000.0
    per_sample_ms = infer_total_ms / max(1, len(examples))

    predictions = postprocess_extractive_predictions(
        features,
        logits_list,
        cfg.extractive.model,
        no_answer_threshold=cfg.extractive.no_answer.threshold,
    )
    ground_truths = examples_to_ground_truths(examples)

    sweep_result: ThresholdSweepResult | None = None
    if tune_threshold:
        sweep_result = optimize_no_answer_threshold(
            ground_truths,
            predictions,
            cfg.extractive.no_answer,
            metric="f1",
            strip_punctuation=cfg.base.nlp.strip_punctuation_for_eval,
        )
        predictions = postprocess_extractive_predictions(
            features,
            logits_list,
            cfg.extractive.model,
            no_answer_threshold=sweep_result.best_threshold,
        )
        eval_result = sweep_result.eval_result
    else:
        eval_result = evaluate_viquad2(
            ground_truths,
            {ex_id: pred.answer for ex_id, pred in predictions.items()},
            strip_punctuation=cfg.base.nlp.strip_punctuation_for_eval,
        )

    if log_dir is not None:
        effective_run_id = run_id or f"extractive_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        logger = RegressionJSONLLogger(log_dir, effective_run_id)
        cfg_hash = cfg.config_hash()
        strip_punct = cfg.base.nlp.strip_punctuation_for_eval
        records: list[EvalLogRecord] = []

        for ex in examples:
            pred = predictions[ex.id]
            targets = [""] if ex.is_impossible else [a.text for a in ex.answers]
            sample_em = metric_max_over_ground_truths(
                compute_exact_match, pred.answer, targets, strip_punctuation=strip_punct
            )
            sample_f1 = metric_max_over_ground_truths(
                compute_f1, pred.answer, targets, strip_punctuation=strip_punct
            )

            citations: list[CitationSpanLog] = []
            if (
                not pred.is_unanswerable
                and pred.char_start is not None
                and pred.char_end is not None
            ):
                citations.append(
                    CitationSpanLog(
                        citation_id=1,
                        doc_id=ex.title or ex.id,
                        char_start=pred.char_start,
                        char_end=pred.char_end,
                        text=pred.answer,
                    )
                )

            records.append(
                EvalLogRecord(
                    run_id=effective_run_id,
                    milestone=milestone,
                    config_hash=cfg_hash,
                    sample_id=ex.id,
                    question=ex.question,
                    retrieved_chunks=[],
                    route="abstain" if pred.is_unanswerable else "extractive",
                    prompt=None,
                    answer=pred.answer,
                    citations=citations,
                    latency_ms=LatencyBreakdown(
                        inference_ms=round(per_sample_ms, 3),
                        total_ms=round(per_sample_ms, 3),
                    ),
                    metrics={
                        "em": sample_em,
                        "f1": sample_f1,
                        "is_impossible": ex.is_impossible,
                        "predicted_unanswerable": pred.is_unanswerable,
                        "confidence": round(pred.confidence, 4),
                        "score_diff": round(pred.score_diff, 4),
                    },
                )
            )
        logger.log_many(records)

    return eval_result, predictions, sweep_result


def run_overfit_one_batch_with_model(
    model: TrainableExtractiveModelProtocol,
    tokenizer: SubwordTokenizerProtocol,
    examples: Sequence[ExtractiveExample],
    cfg: AppConfig,
    *,
    segmenter: WordSegmenter | None = None,
    learning_rate_override: float | None = None,
    log_dir: Path | None = None,
    run_id: str | None = None,
) -> OverfitOneBatchReport:
    """Chạy kiểm thử Overfit-1-Batch trên đúng 1 batch nhỏ (dùng chung cho Local và Colab)."""
    overfit_cfg = cfg.extractive.overfit_one_batch
    active_segmenter = segmenter or create_word_segmenter(
        cfg.base.nlp, project_root=cfg.project_root
    )
    batch_examples = select_balanced_tiny_batch(examples, overfit_cfg.batch_size)
    features = build_extractive_features(
        batch_examples,
        tokenizer,
        cfg.extractive.model,
        segmenter=active_segmenter,
        is_training=True,
    )

    lr = learning_rate_override if learning_rate_override is not None else overfit_cfg.learning_rate
    losses: list[float] = []
    for _ in range(overfit_cfg.num_steps):
        loss = model.train_step(features, learning_rate=lr)
        losses.append(loss)

    effective_run_id = run_id or f"overfit_one_batch_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    eval_result, _, _ = evaluate_extractive_model(
        model,
        tokenizer,
        batch_examples,
        cfg,
        segmenter=active_segmenter,
        tune_threshold=False,
        log_dir=log_dir,
        run_id=effective_run_id,
        milestone="milestone_2_overfit_1_batch",
    )

    initial_loss = losses[0]
    final_loss = losses[-1]
    passed = (
        final_loss < initial_loss
        and final_loss <= overfit_cfg.target_max_loss
        and eval_result.overall.exact >= overfit_cfg.target_min_em
    )

    saved_log = (
        str((log_dir / f"{effective_run_id}.jsonl").resolve()) if log_dir is not None else None
    )
    return OverfitOneBatchReport(
        passed=passed,
        initial_loss=round(initial_loss, 6),
        final_loss=round(final_loss, 6),
        num_steps=overfit_cfg.num_steps,
        batch_size=len(batch_examples),
        eval_result=eval_result,
        log_path=saved_log,
    )


def run_numpy_overfit_one_batch(
    cfg: AppConfig,
    *,
    dataset_path: Path | None = None,
    learning_rate: float = 1.2,
) -> OverfitOneBatchReport:
    """Chạy Overfit-1-Batch offline bằng `NumpyLinearSpanModel` khi máy cục bộ chưa cài `[ml]`."""
    set_global_seed(cfg.base.project.seed)
    data_file = dataset_path or cfg.resolve_path(cfg.base.paths.tiny_viquad_path)
    examples = load_viquad2_examples(data_file)
    model = NumpyLinearSpanModel(feature_buckets=1024, seed=cfg.base.project.seed)
    tokenizer = WhitespaceSubwordTokenizer()
    log_dir = cfg.resolve_path(cfg.base.paths.eval_log_dir)
    return run_overfit_one_batch_with_model(
        model,
        tokenizer,
        examples,
        cfg,
        learning_rate_override=learning_rate,
        log_dir=log_dir,
    )


def run_hf_overfit_one_batch(
    cfg: AppConfig,
    *,
    dataset_path: Path | None = None,
    device: str | None = None,
    allow_numpy_fallback: bool = False,
) -> OverfitOneBatchReport:
    """Chạy Overfit-1-Batch với trọng số thật (PhoBERT-v2 / XLM-R) — thiết kế cho Google Colab."""
    set_global_seed(cfg.base.project.seed)
    data_file = dataset_path or cfg.resolve_path(cfg.base.paths.tiny_viquad_path)
    examples = load_viquad2_examples(data_file)
    try:
        model, tokenizer = load_hf_extractive_model_and_tokenizer(cfg, device=device)
    except RuntimeError:
        if not allow_numpy_fallback:
            raise
        return run_numpy_overfit_one_batch(cfg, dataset_path=data_file)
    log_dir = cfg.resolve_path(cfg.base.paths.eval_log_dir)
    return run_overfit_one_batch_with_model(
        model,
        tokenizer,
        examples,
        cfg,
        log_dir=log_dir,
    )


def run_hf_training(
    cfg: AppConfig,
    *,
    train_path: Path | None = None,
    eval_path: Path | None = None,
    use_hf_dataset: bool = False,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    output_dir: Path | None = None,
    device: str | None = None,
) -> TrainingSummary:
    """Huấn luyện đầy đủ Extractive QA trên Google Colab GPU + tối ưu ngưỡng No-Answer."""
    set_global_seed(cfg.base.project.seed)
    train_cfg = cfg.extractive.training
    target_dir = output_dir or cfg.resolve_path(train_cfg.output_dir)
    log_dir = cfg.resolve_path(cfg.base.paths.eval_log_dir)

    if use_hf_dataset:
        ds_cfg = cfg.base.datasets.extractive
        train_examples = load_hf_viquad2_split(
            cfg,
            split=ds_cfg.train_split,
            max_samples=max_train_samples,
        )
        eval_examples = load_hf_viquad2_split(
            cfg,
            split=ds_cfg.validation_split,
            max_samples=max_eval_samples,
        )
    else:
        if train_path is None or eval_path is None:
            raise ValueError(
                "Cần truyền --use-hf-dataset hoặc cả hai đường dẫn --train-path và --eval-path."
            )
        train_examples = load_viquad2_examples(train_path)
        eval_examples = load_viquad2_examples(eval_path)
        if max_train_samples is not None:
            train_examples = train_examples[:max_train_samples]
        if max_eval_samples is not None:
            eval_examples = eval_examples[:max_eval_samples]

    segmenter = create_word_segmenter(cfg.base.nlp, project_root=cfg.project_root)

    model, tokenizer = load_hf_extractive_model_and_tokenizer(cfg, device=device)
    train_features = build_extractive_features(
        train_examples,
        tokenizer,
        cfg.extractive.model,
        segmenter=segmenter,
        is_training=True,
    )

    best_f1 = -1.0
    best_epoch = 1
    best_sweep: ThresholdSweepResult | None = None
    best_run_id = f"train_extractive_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"

    batch_size = train_cfg.per_device_train_batch_size
    for epoch in range(1, train_cfg.num_train_epochs + 1):
        epoch_features = list(train_features)
        random.Random(cfg.base.project.seed + epoch).shuffle(epoch_features)
        model.train_epoch(
            epoch_features,
            batch_size=batch_size,
            learning_rate=train_cfg.learning_rate,
            weight_decay=train_cfg.weight_decay,
            gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
            warmup_ratio=train_cfg.warmup_ratio,
            total_epochs=train_cfg.num_train_epochs,
            current_epoch=epoch,
        )

        eval_res, _, sweep = evaluate_extractive_model(
            model,
            tokenizer,
            eval_examples,
            cfg,
            segmenter=segmenter,
            tune_threshold=True,
            log_dir=log_dir,
            run_id=f"{best_run_id}_epoch{epoch}",
            milestone=f"milestone_2_epoch_{epoch}",
        )
        assert sweep is not None
        if eval_res.overall.f1 > best_f1:
            best_f1 = eval_res.overall.f1
            best_epoch = epoch
            best_sweep = sweep
            model.save(target_dir)

    assert best_sweep is not None
    threshold_file = save_threshold_artifact(best_sweep, target_dir / "threshold.json")
    return TrainingSummary(
        backbone=cfg.extractive.model.backbone,
        best_epoch=best_epoch,
        best_threshold=best_sweep.best_threshold,
        best_eval=best_sweep.eval_result,
        checkpoint_dir=str(target_dir.resolve()),
        threshold_path=str(threshold_file.resolve()),
        log_path=str((log_dir / f"{best_run_id}_epoch{best_epoch}.jsonl").resolve()),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Khởi tạo CLI parser gọi từ thin Colab launcher hoặc terminal."""
    parser = argparse.ArgumentParser(
        description="CLI huấn luyện, Overfit-1-Batch và đánh giá Extractive QA tiếng Việt."
    )
    parser.add_argument(
        "--mode",
        choices=("overfit", "train", "eval"),
        required=True,
        help="Chế độ thực thi: overfit (Overfit-1-Batch), train, hoặc eval.",
    )
    parser.add_argument("--config-dir", type=Path, default=None, help="Thư mục chứa configs/*.yaml")
    parser.add_argument(
        "--train-path", type=Path, default=None, help="Đường dẫn dữ liệu train JSON"
    )
    parser.add_argument("--eval-path", type=Path, default=None, help="Đường dẫn dữ liệu eval JSON")
    parser.add_argument(
        "--use-hf-dataset",
        action="store_true",
        help="Tải trực tiếp bộ dữ liệu Hugging Face trong configs/base.yaml (UIT-ViQuAD2.0).",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default=None,
        help="Tên split Hugging Face khi --mode eval (mặc định validation; có thể chọn test).",
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục lưu checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint để đánh giá")
    parser.add_argument(
        "--threshold-file",
        type=Path,
        default=None,
        help="Tệp threshold.json đã tối ưu trên validation dùng khi --mode eval (tránh leakage).",
    )
    parser.add_argument(
        "--tune-threshold",
        action="store_true",
        help="Ép quét lại no_answer_threshold trên tập eval (KHÔNG khuyến nghị cho tập test).",
    )
    parser.add_argument(
        "--allow-numpy-fallback",
        action="store_true",
        help=(
            "Tự chuyển sang NumpyLinearSpanModel offline "
            "khi chạy cục bộ chưa cài torch/transformers."
        ),
    )
    parser.add_argument("--device", type=str, default=None, help="Thiết bị (cuda | cpu)")
    return parser


def resolve_eval_threshold(
    cfg: AppConfig,
    *,
    checkpoint: str | None = None,
    threshold_file: Path | None = None,
    tune_threshold_flag: bool = False,
    eval_split: str | None = None,
) -> tuple[float, bool, str]:
    """Xác định ngưỡng No-Answer cho `--mode eval` tránh rò rỉ nhãn tập `test`."""
    candidate_file: Path | None = threshold_file
    source_label = "cli_threshold_file"
    if candidate_file is None and checkpoint:
        ckpt_thr = Path(checkpoint) / "threshold.json"
        if ckpt_thr.is_file():
            candidate_file = ckpt_thr
            source_label = "checkpoint_threshold_json"

    if candidate_file is not None:
        if not candidate_file.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp threshold.json: {candidate_file}")
        raw = json.loads(candidate_file.read_text(encoding="utf-8"))
        saved_thr = float(raw["best_threshold"])
        return saved_thr, bool(tune_threshold_flag), source_label

    is_test_split = eval_split == cfg.base.datasets.extractive.test_split
    should_tune = True if tune_threshold_flag else (not is_test_split)
    label = "tuned_on_eval_split" if should_tune else "config_default"
    return cfg.extractive.no_answer.threshold, should_tune, label


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI cho Google Colab và kiểm thử."""
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config_dir)

    if args.mode == "overfit":
        report = run_hf_overfit_one_batch(
            cfg,
            dataset_path=args.train_path,
            device=args.device,
            allow_numpy_fallback=args.allow_numpy_fallback,
        )
        print(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0 if report.passed else 1

    if args.mode == "train":
        if not args.use_hf_dataset and (args.train_path is None or args.eval_path is None):
            raise ValueError(
                "Chế độ --mode train yêu cầu --use-hf-dataset hoặc cả --train-path và --eval-path."
            )
        summary = run_hf_training(
            cfg,
            train_path=args.train_path,
            eval_path=args.eval_path,
            use_hf_dataset=args.use_hf_dataset,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
            output_dir=args.output_dir,
            device=args.device,
        )
        print(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0

    if args.mode == "eval":
        split_name: str | None = None
        if args.use_hf_dataset:
            split_name = args.eval_split or cfg.base.datasets.extractive.validation_split
            examples = load_hf_viquad2_split(
                cfg,
                split=split_name,
                max_samples=args.max_eval_samples,
            )
        else:
            eval_file = args.eval_path or cfg.resolve_path(cfg.base.paths.tiny_viquad_path)
            examples = load_viquad2_examples(eval_file)
            if args.max_eval_samples is not None:
                examples = examples[: args.max_eval_samples]

        resolved_thr, should_tune, thr_source = resolve_eval_threshold(
            cfg,
            checkpoint=args.checkpoint,
            threshold_file=args.threshold_file,
            tune_threshold_flag=args.tune_threshold,
            eval_split=split_name,
        )
        eval_cfg = cfg.model_copy(
            update={
                "extractive": cfg.extractive.model_copy(
                    update={
                        "no_answer": cfg.extractive.no_answer.model_copy(
                            update={"threshold": resolved_thr}
                        )
                    }
                )
            }
        )
        model, tokenizer = load_hf_extractive_model_and_tokenizer(
            eval_cfg,
            model_path_or_id=args.checkpoint,
            device=args.device,
        )
        split_tag = split_name or "local"
        ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        eval_log_dir = eval_cfg.resolve_path(eval_cfg.base.paths.eval_log_dir)
        eval_res, preds_map, sweep = evaluate_extractive_model(
            model,
            tokenizer,
            examples,
            eval_cfg,
            tune_threshold=should_tune,
            log_dir=eval_log_dir,
            run_id=f"extractive_eval_{split_tag}_{ts_tag}",
            milestone=f"milestone_2_eval_{split_tag}",
        )
        is_blind_test = len(examples) > 0 and eval_res.has_ans.total == 0
        pred_file: str | None = None
        if is_blind_test:
            eval_log_dir.mkdir(parents=True, exist_ok=True)
            out_pred = eval_log_dir / f"predictions_{split_tag}_{ts_tag}.json"
            out_pred.write_text(
                json.dumps(
                    {ex_id: pred.answer for ex_id, pred in preds_map.items()},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            pred_file = str(out_pred.resolve())
        payload: dict[str, object] = {
            "eval_result": eval_res.model_dump(mode="json"),
            "best_threshold": sweep.best_threshold if sweep else resolved_thr,
            "threshold_source": "tuned_on_eval_split" if sweep else thr_source,
            "is_blind_test": is_blind_test,
        }
        if is_blind_test:
            payload["predictions_path"] = pred_file
            payload["warning"] = (
                "Tập đánh giá này là blind test (HasAns=0, không có nhãn vàng). "
                "Hãy dùng --eval-split validation để đo EM/F1 chính thức."
            )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Chế độ không hợp lệ: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())

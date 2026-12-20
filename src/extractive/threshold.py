"""Tối ưu ngưỡng No-Answer (`no_answer_threshold`) trên tập validation chuẩn UIT-ViQuAD 2.0."""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import NoAnswerConfig
from src.evaluation.metrics import QAGroundTruth, ViQuAD2EvalResult, evaluate_viquad2
from src.extractive.predictor import ExtractivePrediction, apply_no_answer_threshold

TargetMetric = Literal["f1", "exact"]


class ThresholdPoint(BaseModel):
    """Một điểm trong quá trình quét ngưỡng No-Answer."""

    model_config = ConfigDict(extra="forbid")

    threshold: float
    overall_exact: float = Field(ge=0.0, le=1.0)
    overall_f1: float = Field(ge=0.0, le=1.0)
    has_ans_f1: float = Field(ge=0.0, le=1.0)
    no_ans_f1: float = Field(ge=0.0, le=1.0)


class ThresholdSweepResult(BaseModel):
    """Kết quả tối ưu ngưỡng No-Answer kèm bảng phân tách HasAns / NoAns / Overall."""

    model_config = ConfigDict(extra="forbid")

    best_threshold: float
    metric_name: TargetMetric
    best_score: float = Field(ge=0.0, le=1.0)
    eval_result: ViQuAD2EvalResult
    sweep_points: list[ThresholdPoint] = Field(default_factory=list)


def generate_threshold_grid(
    no_answer_cfg: NoAnswerConfig,
    observed_diffs: Sequence[float] = (),
    *,
    include_observed_midpoints: bool = True,
) -> list[float]:
    """Sinh lưới giá trị ngưỡng từ cấu hình YAML, kết hợp trung điểm giữa các score_diff thực tế."""
    step = (no_answer_cfg.sweep_max - no_answer_cfg.sweep_min) / (no_answer_cfg.sweep_steps - 1)
    candidates: set[float] = {
        round(no_answer_cfg.sweep_min + idx * step, 6) for idx in range(no_answer_cfg.sweep_steps)
    }

    if include_observed_midpoints:
        finite_diffs = sorted(
            d
            for d in observed_diffs
            if math.isfinite(d) and no_answer_cfg.sweep_min <= d <= no_answer_cfg.sweep_max
        )
        for left, right in itertools.pairwise(finite_diffs):
            if right > left:
                candidates.add(round((left + right) / 2.0, 6))

    return sorted(candidates)


def optimize_no_answer_threshold(
    ground_truths: Sequence[QAGroundTruth],
    predictions: Mapping[str, ExtractivePrediction],
    no_answer_cfg: NoAnswerConfig,
    *,
    metric: TargetMetric = "f1",
    strip_punctuation: bool = True,
    include_observed_midpoints: bool = True,
) -> ThresholdSweepResult:
    """Quét tối ưu `no_answer_threshold` nhằm cực đại hóa Overall F1 hoặc Overall EM."""
    if not ground_truths:
        raise ValueError("Danh sách ground_truths không được rỗng khi tối ưu ngưỡng.")

    observed_diffs = [pred.score_diff for pred in predictions.values()]
    grid = generate_threshold_grid(
        no_answer_cfg,
        observed_diffs,
        include_observed_midpoints=include_observed_midpoints,
    )

    best_threshold = no_answer_cfg.threshold
    best_eval: ViQuAD2EvalResult | None = None
    best_key: tuple[float, float, float] | None = None
    sweep_points: list[ThresholdPoint] = []

    for thr in grid:
        pred_texts = {
            ex_id: apply_no_answer_threshold(pred, thr).answer
            for ex_id, pred in predictions.items()
        }
        eval_res = evaluate_viquad2(
            ground_truths,
            pred_texts,
            strip_punctuation=strip_punctuation,
        )
        sweep_points.append(
            ThresholdPoint(
                threshold=thr,
                overall_exact=eval_res.overall.exact,
                overall_f1=eval_res.overall.f1,
                has_ans_f1=eval_res.has_ans.f1,
                no_ans_f1=eval_res.no_ans.f1,
            )
        )

        primary = eval_res.overall.f1 if metric == "f1" else eval_res.overall.exact
        secondary = eval_res.overall.exact if metric == "f1" else eval_res.overall.f1
        # Ưu tiên metric chính cao nhất -> metric phụ cao nhất -> ngưỡng gần 0.0 nhất
        candidate_key = (primary, secondary, -abs(thr))
        if best_key is None or candidate_key > best_key:
            best_key = candidate_key
            best_threshold = thr
            best_eval = eval_res

    assert best_eval is not None
    best_score = best_eval.overall.f1 if metric == "f1" else best_eval.overall.exact
    return ThresholdSweepResult(
        best_threshold=best_threshold,
        metric_name=metric,
        best_score=best_score,
        eval_result=best_eval,
        sweep_points=sweep_points,
    )


def save_threshold_artifact(result: ThresholdSweepResult, path: Path) -> Path:
    """Lưu kết quả tối ưu ngưỡng No-Answer ra tệp JSON UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path

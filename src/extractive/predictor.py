"""Hậu xử lý suy luận Extractive QA qua nhiều cửa sổ doc_stride và ngưỡng No-Answer."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from src.config import ExtractiveModelConfig
from src.extractive.dataset import ExtractiveFeature


@dataclass(slots=True)
class FeatureLogits:
    """Logits dự đoán vị trí bắt đầu và kết thúc cho một cửa sổ ExtractiveFeature."""

    start_logits: Sequence[float]
    end_logits: Sequence[float]


class CandidateSpan(BaseModel):
    """Một span ứng viên hợp lệ đã quy đổi về tọa độ ký tự trên văn bản gốc NFC."""

    model_config = ConfigDict(extra="forbid")

    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    score: float
    feature_index: int = Field(ge=0)


class ExtractivePrediction(BaseModel):
    """Kết quả dự đoán hoàn chỉnh cho một mẫu hỏi đáp Extractive QA."""

    model_config = ConfigDict(extra="forbid")

    example_id: str = Field(min_length=1)
    answer: str
    is_unanswerable: bool
    char_start: int | None = None
    char_end: int | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    null_score: float
    best_non_null_score: float
    best_non_null_answer: str = ""
    best_non_null_char_start: int | None = None
    best_non_null_char_end: int | None = None
    score_diff: float
    top_candidates: list[CandidateSpan] = Field(default_factory=list)


def _top_k_indices(values: Sequence[float], k: int) -> list[int]:
    finite_indices = [idx for idx, val in enumerate(values) if math.isfinite(float(val))]
    finite_indices.sort(key=lambda idx: float(values[idx]), reverse=True)
    return finite_indices[:k]


def _compute_confidence(
    chosen_score: float,
    candidate_scores: Sequence[float],
    null_score: float,
) -> float:
    """Tính xác suất softmax ổn định số học giữa các span ứng viên và nhánh No-Answer."""
    all_scores = [float(s) for s in candidate_scores if math.isfinite(s)]
    if math.isfinite(null_score):
        all_scores.append(float(null_score))
    if not all_scores or not math.isfinite(chosen_score):
        return 0.0
    max_score = max(all_scores)
    denom = sum(math.exp(s - max_score) for s in all_scores)
    if denom <= 0.0:
        return 0.0
    prob = math.exp(chosen_score - max_score) / denom
    return max(0.0, min(1.0, prob))


def apply_no_answer_threshold(
    prediction: ExtractivePrediction,
    threshold: float,
) -> ExtractivePrediction:
    """Áp dụng ngưỡng `no_answer_threshold` lên kết quả dự đoán mà không cần tính lại logits."""
    has_valid_span = (
        prediction.best_non_null_char_start is not None
        and prediction.best_non_null_char_end is not None
        and math.isfinite(prediction.best_non_null_score)
    )
    is_unanswerable = (not has_valid_span) or (prediction.score_diff > threshold)
    cand_scores = [c.score for c in prediction.top_candidates]

    if is_unanswerable:
        conf = _compute_confidence(prediction.null_score, cand_scores, prediction.null_score)
        return prediction.model_copy(
            update={
                "answer": "",
                "is_unanswerable": True,
                "char_start": None,
                "char_end": None,
                "confidence": conf,
            }
        )

    conf = _compute_confidence(prediction.best_non_null_score, cand_scores, prediction.null_score)
    return prediction.model_copy(
        update={
            "answer": prediction.best_non_null_answer,
            "is_unanswerable": False,
            "char_start": prediction.best_non_null_char_start,
            "char_end": prediction.best_non_null_char_end,
            "confidence": conf,
        }
    )


def postprocess_extractive_predictions(
    features: Sequence[ExtractiveFeature],
    logits_list: Sequence[FeatureLogits],
    model_cfg: ExtractiveModelConfig,
    *,
    no_answer_threshold: float,
) -> dict[str, ExtractivePrediction]:
    """Hợp nhất logits qua tất cả cửa sổ `doc_stride` và trích xuất đáp án trên văn bản gốc NFC.

    Quy chuẩn SQuAD v2.0 / UIT-ViQuAD 2.0:
    - `null_score` = min qua các cửa sổ của `(start_logits[cls] + end_logits[cls])`.
    - `score_diff` = `null_score - best_non_null_score`.
    - Nếu `score_diff > no_answer_threshold` -> dự đoán No-Answer (`""`).
    """
    if len(features) != len(logits_list):
        raise ValueError(
            f"Số lượng features ({len(features)}) không khớp với logits_list ({len(logits_list)})."
        )

    grouped: dict[str, list[tuple[ExtractiveFeature, FeatureLogits]]] = defaultdict(list)
    for feat, logits in zip(features, logits_list, strict=True):
        if len(logits.start_logits) != len(feat.input_ids) or len(logits.end_logits) != len(
            feat.input_ids
        ):
            raise ValueError(
                f"Độ dài logits không khớp input_ids cho mẫu '{feat.example_id}' "
                f"(cửa sổ {feat.feature_index})."
            )
        grouped[feat.example_id].append((feat, logits))

    results: dict[str, ExtractivePrediction] = {}

    for example_id, pairs in grouped.items():
        min_null_score = math.inf
        best_by_span: dict[tuple[int, int], CandidateSpan] = {}

        for feat, logits in pairs:
            start_logits = logits.start_logits
            end_logits = logits.end_logits

            window_null = float(start_logits[feat.cls_index]) + float(end_logits[feat.cls_index])
            if math.isfinite(window_null) and window_null < min_null_score:
                min_null_score = window_null

            start_indices = _top_k_indices(start_logits, model_cfg.n_best_size)
            end_indices = _top_k_indices(end_logits, model_cfg.n_best_size)

            for s_idx in start_indices:
                start_span = feat.offset_mapping[s_idx]
                if start_span is None:
                    continue
                for e_idx in end_indices:
                    if e_idx < s_idx:
                        continue
                    if (e_idx - s_idx + 1) > model_cfg.max_answer_length:
                        continue
                    end_span = feat.offset_mapping[e_idx]
                    if end_span is None:
                        continue

                    orig_start = start_span[0]
                    orig_end = end_span[1]
                    if orig_start >= orig_end:
                        continue

                    span_text = feat.context_text[orig_start:orig_end]
                    if not span_text.strip():
                        continue

                    span_score = float(start_logits[s_idx]) + float(end_logits[e_idx])
                    if not math.isfinite(span_score):
                        continue
                    key = (orig_start, orig_end)
                    prev = best_by_span.get(key)
                    if prev is None or span_score > prev.score:
                        best_by_span[key] = CandidateSpan(
                            text=span_text,
                            char_start=orig_start,
                            char_end=orig_end,
                            score=span_score,
                            feature_index=feat.feature_index,
                        )

        ranked_candidates = sorted(
            best_by_span.values(),
            key=lambda c: c.score,
            reverse=True,
        )[: model_cfg.n_best_size]

        if ranked_candidates:
            best = ranked_candidates[0]
            best_non_null_score = best.score
            best_answer = best.text
            best_start: int | None = best.char_start
            best_end: int | None = best.char_end
            score_diff = min_null_score - best_non_null_score
        else:
            best_non_null_score = -math.inf
            best_answer = ""
            best_start = None
            best_end = None
            score_diff = math.inf

        base_pred = ExtractivePrediction(
            example_id=example_id,
            answer=best_answer,
            is_unanswerable=False,
            char_start=best_start,
            char_end=best_end,
            confidence=0.0,
            null_score=min_null_score,
            best_non_null_score=best_non_null_score,
            best_non_null_answer=best_answer,
            best_non_null_char_start=best_start,
            best_non_null_char_end=best_end,
            score_diff=score_diff,
            top_candidates=ranked_candidates,
        )
        results[example_id] = apply_no_answer_threshold(base_pred, no_answer_threshold)

    return results

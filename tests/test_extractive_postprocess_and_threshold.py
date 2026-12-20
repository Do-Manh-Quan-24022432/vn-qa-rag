"""Unit tests cho hậu xử lý Extractive QA qua nhiều cửa sổ và tối ưu No-Answer threshold."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import ExtractiveModelConfig, NoAnswerConfig
from src.evaluation.metrics import QAGroundTruth
from src.extractive.dataset import (
    AnswerSpan,
    ExtractiveExample,
    WhitespaceSubwordTokenizer,
    build_extractive_features,
)
from src.extractive.predictor import (
    ExtractivePrediction,
    FeatureLogits,
    apply_no_answer_threshold,
    postprocess_extractive_predictions,
)
from src.extractive.threshold import optimize_no_answer_threshold, save_threshold_artifact
from src.ingestion.text_utils import PyviWordSegmenter


def test_postprocess_multi_window_picks_min_null_and_clean_original_span() -> None:
    prefix = " ".join(f"điều_{i}" for i in range(20))
    answer = "110% mức học phí học kỳ"
    context = f"{prefix} học bổng loại Giỏi có mức hưởng bằng {answer} theo quy chế."
    ans_start = context.index(answer)

    example = ExtractiveExample(
        id="mw-01",
        context=context,
        question="Mức hưởng học bổng loại Giỏi là bao nhiêu?",
        answers=[AnswerSpan(text=answer, answer_start=ans_start)],
        is_impossible=False,
    )
    model_cfg = ExtractiveModelConfig(
        backbone="vinai/phobert-base-v2",
        use_word_segmentation=True,
        max_length=40,
        doc_stride=12,
        max_query_length=14,
        max_answer_length=15,
        n_best_size=10,
    )
    features = build_extractive_features(
        [example],
        WhitespaceSubwordTokenizer(),
        model_cfg,
        segmenter=PyviWordSegmenter(),
        is_training=True,
    )
    assert len(features) >= 2

    logits_list: list[FeatureLogits] = []
    for feat in features:
        s_logits = [-5.0] * len(feat.input_ids)
        e_logits = [-5.0] * len(feat.input_ids)
        if feat.start_position == feat.cls_index:
            # Cửa sổ không chứa đáp án -> điểm CLS cao
            s_logits[feat.cls_index] = 4.0
            e_logits[feat.cls_index] = 4.0
        else:
            # Cửa sổ chứa đáp án -> điểm CLS thấp, điểm span cao
            assert feat.start_position is not None and feat.end_position is not None
            s_logits[feat.cls_index] = -2.0
            e_logits[feat.cls_index] = -2.0
            s_logits[feat.start_position] = 6.0
            e_logits[feat.end_position] = 6.0
        logits_list.append(FeatureLogits(start_logits=s_logits, end_logits=e_logits))

    preds = postprocess_extractive_predictions(
        features,
        logits_list,
        model_cfg,
        no_answer_threshold=0.0,
    )
    pred = preds["mw-01"]
    assert pred.is_unanswerable is False
    assert pred.answer == answer
    assert "_" not in pred.answer
    assert pred.char_start == ans_start
    assert pred.char_end == ans_start + len(answer)
    assert pred.null_score == pytest.approx(-4.0)
    assert pred.best_non_null_score == pytest.approx(12.0)
    assert pred.score_diff == pytest.approx(-16.0)
    assert pred.confidence > 0.99


def test_apply_no_answer_threshold_toggles_prediction() -> None:
    pred = ExtractivePrediction(
        example_id="t-01",
        answer="8 năm",
        is_unanswerable=False,
        char_start=10,
        char_end=15,
        confidence=0.8,
        null_score=2.5,
        best_non_null_score=2.0,
        best_non_null_answer="8 năm",
        best_non_null_char_start=10,
        best_non_null_char_end=15,
        score_diff=0.5,
    )
    as_no_ans = apply_no_answer_threshold(pred, threshold=0.0)
    assert as_no_ans.is_unanswerable is True
    assert as_no_ans.answer == ""
    assert as_no_ans.char_start is None

    as_has_ans = apply_no_answer_threshold(pred, threshold=1.0)
    assert as_has_ans.is_unanswerable is False
    assert as_has_ans.answer == "8 năm"
    assert as_has_ans.char_start == 10


def test_postprocess_mismatched_lengths_fails_fast() -> None:
    model_cfg = ExtractiveModelConfig(
        backbone="vinai/phobert-base-v2",
        use_word_segmentation=False,
        max_length=64,
        doc_stride=16,
        max_query_length=16,
        max_answer_length=10,
        n_best_size=5,
    )
    with pytest.raises(ValueError, match="không khớp"):
        postprocess_extractive_predictions(
            [], [FeatureLogits([0.0], [0.0])], model_cfg, no_answer_threshold=0.0
        )


def test_optimize_no_answer_threshold_finds_optimal_boundary(tmp_path: Path) -> None:
    gts = [
        QAGroundTruth(id="h1", question="Câu 1?", answers=["4 năm học"]),
        QAGroundTruth(id="h2", question="Câu 2?", answers=["12 tín chỉ"]),
        QAGroundTruth(id="h3", question="Câu 3?", answers=["3,60"]),
        QAGroundTruth(id="n1", question="Câu 4?", answers=[], is_impossible=True),
        QAGroundTruth(id="n2", question="Câu 5?", answers=[], is_impossible=True),
        QAGroundTruth(id="n3", question="Câu 6?", answers=[], is_impossible=True),
    ]

    def _make_pred(ex_id: str, ans: str, diff: float) -> ExtractivePrediction:
        return ExtractivePrediction(
            example_id=ex_id,
            answer=ans,
            is_unanswerable=False,
            char_start=0,
            char_end=len(ans),
            confidence=0.5,
            null_score=diff,
            best_non_null_score=0.0,
            best_non_null_answer=ans,
            best_non_null_char_start=0,
            best_non_null_char_end=len(ans),
            score_diff=diff,
        )

    # Nhóm HasAns có score_diff trong [-2.5, 0.8], nhóm NoAns trong [1.6, 3.5]
    # Ngưỡng mặc định 0.0 sẽ đoán sai h3 (0.8 > 0.0), ngưỡng tối ưu nằm trong (0.8, 1.6)
    preds = {
        "h1": _make_pred("h1", "4 năm học", -2.5),
        "h2": _make_pred("h2", "12 tín chỉ", -0.2),
        "h3": _make_pred("h3", "3,60", 0.8),
        "n1": _make_pred("n1", "sai 1", 1.6),
        "n2": _make_pred("n2", "sai 2", 2.4),
        "n3": _make_pred("n3", "sai 3", 3.5),
    }

    sweep = optimize_no_answer_threshold(
        gts,
        preds,
        NoAnswerConfig(threshold=0.0, sweep_min=-5.0, sweep_max=5.0, sweep_steps=41),
        metric="f1",
    )

    assert 0.8 <= sweep.best_threshold < 1.6
    assert sweep.best_score == pytest.approx(1.0)
    assert sweep.eval_result.overall.exact == pytest.approx(1.0)
    assert sweep.eval_result.has_ans.f1 == pytest.approx(1.0)
    assert sweep.eval_result.no_ans.f1 == pytest.approx(1.0)

    saved = save_threshold_artifact(sweep, tmp_path / "threshold.json")
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["best_threshold"] == sweep.best_threshold
    assert loaded["eval_result"]["overall"]["f1"] == pytest.approx(1.0)

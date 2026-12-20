"""Unit tests cho hàm đánh giá EM và Token F1 tiếng Việt (chuẩn UIT-ViQuAD 2.0)."""

from __future__ import annotations

import unicodedata

import pytest
from pydantic import ValidationError

from src.evaluation.metrics import (
    QAGroundTruth,
    compute_exact_match,
    compute_f1,
    evaluate_viquad2,
    metric_max_over_ground_truths,
    normalize_vietnamese_answer,
)


def test_normalize_vietnamese_answer_nfc_case_punctuation() -> None:
    nfd_ans = unicodedata.normalize("NFD", "“Học bổng loại Xuất sắc!”")
    assert normalize_vietnamese_answer(nfd_ans) == "học bổng loại xuất sắc"

    # Không xóa chữ cái "a" như bài đánh giá tiếng Anh (tránh hỏng "Điểm A")
    assert normalize_vietnamese_answer("Điểm A") == "điểm a"

    # Đưa token ghép âm tiết của PhoBERT về dạng tự nhiên
    assert normalize_vietnamese_answer("học_bổng khuyến_khích") == "học bổng khuyến khích"

    # Số thập phân không bị gộp sai thành số nguyên
    assert normalize_vietnamese_answer("3,60.") == normalize_vietnamese_answer("3,60")
    assert normalize_vietnamese_answer("3,60") != normalize_vietnamese_answer("360")


def test_compute_exact_match_vietnamese() -> None:
    nfd_pred = unicodedata.normalize("NFD", "4 năm học.")
    assert compute_exact_match(nfd_pred, "4 năm học") == 1.0
    assert compute_exact_match("128 tín chỉ", "150 tín chỉ") == 0.0
    # No-Answer: chuỗi rỗng khớp chuỗi rỗng
    assert compute_exact_match("", "") == 1.0
    assert compute_exact_match("   ", "") == 1.0
    assert compute_exact_match("8 năm", "") == 0.0


def test_compute_f1_vietnamese_cases() -> None:
    assert compute_f1("110% mức học phí học kỳ", "110% mức học phí học kỳ.") == 1.0
    assert compute_f1("", "") == 1.0
    assert compute_f1("8 năm", "") == 0.0
    assert compute_f1("", "8 năm") == 0.0
    assert compute_f1("kỹ sư", "cử nhân") == 0.0

    # "7 ngày" (2 tokens) vs "7 ngày làm việc" (4 tokens) -> overlap=2, P=1.0, R=0.5, F1=2/3
    assert compute_f1("7 ngày", "7 ngày làm việc") == pytest.approx(2.0 / 3.0)

    # Kiểm tra đa tập (Counter): lặp token không tăng giả precision/recall
    # pred=["năm", "năm", "năm"] (3), gold=["năm", "học"] (2) -> common=1, P=1/3, R=1/2, F1=2/5
    assert compute_f1("năm năm năm", "năm học") == pytest.approx(0.4)


def test_metric_max_over_multiple_ground_truths() -> None:
    golds = ["4 năm", "4 năm học"]
    assert metric_max_over_ground_truths(compute_exact_match, "4 năm học", golds) == 1.0
    assert metric_max_over_ground_truths(compute_f1, "4 năm", golds) == 1.0
    assert metric_max_over_ground_truths(compute_exact_match, "", []) == 1.0


def test_qa_ground_truth_validation() -> None:
    with pytest.raises(ValidationError, match="unanswerable"):
        QAGroundTruth(id="q1", question="Câu hỏi?", answers=["Có"], is_impossible=True)

    with pytest.raises(ValidationError, match="answerable"):
        QAGroundTruth(id="q2", question="Câu hỏi?", answers=[], is_impossible=False)


def test_evaluate_viquad2_has_ans_and_no_ans_breakdown() -> None:
    gts = [
        QAGroundTruth(id="q1", question="Thời gian cử nhân?", answers=["4 năm học"]),
        QAGroundTruth(id="q2", question="Thời hạn phúc khảo?", answers=["7 ngày làm việc"]),
        QAGroundTruth(id="q3", question="Thời gian tiến sĩ?", answers=[], is_impossible=True),
        QAGroundTruth(id="q4", question="Lệ phí phúc khảo?", answers=[], is_impossible=True),
    ]
    preds = {
        "q1": "4 năm học.",  # EM=1.0, F1=1.0
        "q2": "7 ngày",  # EM=0.0, F1=2/3
        "q3": "",  # EM=1.0, F1=1.0 (NoAns đúng)
        "q4": "30 ngày",  # EM=0.0, F1=0.0 (NoAns sai)
    }

    res = evaluate_viquad2(gts, preds)

    assert res.missing_predictions == 0
    assert res.overall.total == 4
    assert res.overall.exact == pytest.approx(0.5)
    assert res.overall.f1 == pytest.approx((1.0 + 2.0 / 3.0 + 1.0 + 0.0) / 4.0)

    assert res.has_ans.total == 2
    assert res.has_ans.exact == pytest.approx(0.5)
    assert res.has_ans.f1 == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)

    assert res.no_ans.total == 2
    assert res.no_ans.exact == pytest.approx(0.5)
    assert res.no_ans.f1 == pytest.approx(0.5)


def test_evaluate_viquad2_missing_predictions_and_single_bucket() -> None:
    gts = [
        QAGroundTruth(id="q1", question="Câu 1?", answers=["12 tín chỉ"]),
        QAGroundTruth(id="q2", question="Câu 2?", answers=["8 năm"]),
    ]
    res = evaluate_viquad2(gts, {"q1": "12 tín chỉ"})

    assert res.missing_predictions == 1
    assert res.has_ans.total == 2
    assert res.has_ans.exact == pytest.approx(0.5)
    assert res.no_ans.total == 0
    assert res.no_ans.exact == 0.0
    assert res.no_ans.f1 == 0.0


def test_evaluate_viquad2_empty_ground_truths_raises() -> None:
    with pytest.raises(ValueError, match="ground_truths"):
        evaluate_viquad2([], {})

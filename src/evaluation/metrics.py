"""Đánh giá Exact Match (EM) và Token F1 tiếng Việt theo chuẩn UIT-ViQuAD 2.0 (HasAns / NoAns)."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.ingestion.text_utils import is_nfc, normalize_nfc, remap_char_offset_to_nfc


def normalize_vietnamese_answer(text: str, *, strip_punctuation: bool = True) -> str:
    """Chuẩn hóa câu trả lời tiếng Việt cho tính toán EM/F1.

    Quy trình chuẩn hóa:
    1. Bắt buộc chuẩn hóa Unicode NFC (tránh lệch NFD/NFC dấu thanh tiếng Việt).
    2. Chuyển toàn bộ về chữ thường.
    3. Nếu `strip_punctuation=True`: thay mọi ký tự dấu câu Unicode (nhóm `P*`, bao gồm `_`)
       bằng khoảng trắng để không gộp nhầm số thập phân (`3,60` != `360`) và đưa token ghép
       âm tiết (`học_bổng`) về dạng tự nhiên (`học bổng`).
    4. Thu gọn khoảng trắng liên tiếp.
    """
    normalized = normalize_nfc(text).lower()
    if strip_punctuation:
        normalized = "".join(
            " " if unicodedata.category(ch).startswith("P") else ch for ch in normalized
        )
    return " ".join(normalized.split())


def tokenize_vietnamese_answer(text: str, *, strip_punctuation: bool = True) -> list[str]:
    """Tách câu trả lời đã chuẩn hóa thành danh sách âm tiết/từ để tính Token F1."""
    normalized = normalize_vietnamese_answer(text, strip_punctuation=strip_punctuation)
    return normalized.split() if normalized else []


def compute_exact_match(
    prediction: str,
    ground_truth: str,
    *,
    strip_punctuation: bool = True,
) -> float:
    """Tính Exact Match (0.0 hoặc 1.0) giữa dự đoán và một đáp án vàng."""
    pred_norm = normalize_vietnamese_answer(prediction, strip_punctuation=strip_punctuation)
    gold_norm = normalize_vietnamese_answer(ground_truth, strip_punctuation=strip_punctuation)
    return 1.0 if pred_norm == gold_norm else 0.0


def compute_f1(
    prediction: str,
    ground_truth: str,
    *,
    strip_punctuation: bool = True,
) -> float:
    """Tính Token F1 trong đoạn [0.0, 1.0] theo đa tập (Counter) chuẩn SQuAD/UIT-ViQuAD 2.0."""
    pred_tokens = tokenize_vietnamese_answer(prediction, strip_punctuation=strip_punctuation)
    gold_tokens = tokenize_vietnamese_answer(ground_truth, strip_punctuation=strip_punctuation)

    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def metric_max_over_ground_truths(
    metric_fn: Callable[..., float],
    prediction: str,
    ground_truths: Sequence[str],
    *,
    strip_punctuation: bool = True,
) -> float:
    """Lấy giá trị lớn nhất của metric trên nhiều đáp án vàng (quy ước No-Answer là `[""]`)."""
    targets = list(ground_truths) if ground_truths else [""]
    return max(metric_fn(prediction, gold, strip_punctuation=strip_punctuation) for gold in targets)


class QAGroundTruth(BaseModel):
    """Bản ghi nhãn chuẩn cho một câu hỏi theo định dạng UIT-ViQuAD 2.0."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answers: list[str] = Field(default_factory=list)
    is_impossible: bool = False

    @model_validator(mode="after")
    def validate_consistency(self) -> QAGroundTruth:
        self.question = normalize_nfc(self.question)
        self.answers = [normalize_nfc(ans) for ans in self.answers]
        if self.is_impossible and self.answers:
            raise ValueError(f"Mẫu unanswerable '{self.id}' không được có danh sách answers.")
        if not self.is_impossible and not self.answers:
            raise ValueError(f"Mẫu answerable '{self.id}' phải có ít nhất một đáp án vàng.")
        return self


class QAMetricBreakdown(BaseModel):
    """Chỉ số EM và F1 trung bình (thang [0.0, 1.0]) cho một phân nhóm câu hỏi."""

    model_config = ConfigDict(extra="forbid")

    exact: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    total: int = Field(ge=0)


class ViQuAD2EvalResult(BaseModel):
    """Kết quả đánh giá tổng hợp theo chuẩn UIT-ViQuAD 2.0 (Overall, HasAns, NoAns)."""

    model_config = ConfigDict(extra="forbid")

    overall: QAMetricBreakdown
    has_ans: QAMetricBreakdown
    no_ans: QAMetricBreakdown
    missing_predictions: int = Field(default=0, ge=0)


def _aggregate_breakdown(em_scores: list[float], f1_scores: list[float]) -> QAMetricBreakdown:
    total = len(em_scores)
    if total == 0:
        return QAMetricBreakdown(exact=0.0, f1=0.0, total=0)
    return QAMetricBreakdown(
        exact=sum(em_scores) / total,
        f1=sum(f1_scores) / total,
        total=total,
    )


def evaluate_viquad2(
    ground_truths: Sequence[QAGroundTruth],
    predictions: Mapping[str, str],
    *,
    strip_punctuation: bool = True,
) -> ViQuAD2EvalResult:
    """Đánh giá tập dự đoán theo UIT-ViQuAD 2.0, báo cáo tách biệt Overall / HasAns / NoAns."""
    if not ground_truths:
        raise ValueError("Danh sách ground_truths không được rỗng.")

    overall_em: list[float] = []
    overall_f1: list[float] = []
    has_ans_em: list[float] = []
    has_ans_f1: list[float] = []
    no_ans_em: list[float] = []
    no_ans_f1: list[float] = []
    missing_predictions = 0

    for gt in ground_truths:
        if gt.id not in predictions:
            missing_predictions += 1
            pred = ""
        else:
            pred = predictions[gt.id]

        targets = [""] if gt.is_impossible else gt.answers
        em = metric_max_over_ground_truths(
            compute_exact_match, pred, targets, strip_punctuation=strip_punctuation
        )
        f1 = metric_max_over_ground_truths(
            compute_f1, pred, targets, strip_punctuation=strip_punctuation
        )

        overall_em.append(em)
        overall_f1.append(f1)
        if gt.is_impossible:
            no_ans_em.append(em)
            no_ans_f1.append(f1)
        else:
            has_ans_em.append(em)
            has_ans_f1.append(f1)

    return ViQuAD2EvalResult(
        overall=_aggregate_breakdown(overall_em, overall_f1),
        has_ans=_aggregate_breakdown(has_ans_em, has_ans_f1),
        no_ans=_aggregate_breakdown(no_ans_em, no_ans_f1),
        missing_predictions=missing_predictions,
    )


def _validate_span_offset(
    context: str,
    span_text: str,
    answer_start: int,
    *,
    qa_id: str,
    field_name: str,
) -> None:
    if not isinstance(answer_start, int) or answer_start < 0:
        raise ValueError(
            f"Mẫu '{qa_id}' ({field_name}) có answer_start không hợp lệ: {answer_start}"
        )
    extracted = context[answer_start : answer_start + len(span_text)]
    if extracted != span_text:
        raise ValueError(
            f"Lệch offset tại mẫu '{qa_id}' ({field_name}): "
            f"mong đợi {span_text!r} tại vị trí {answer_start}, thực tế là {extracted!r}."
        )


def load_viquad2_ground_truths(
    path: Path,
    *,
    validate_offsets: bool = True,
    require_nfc: bool = True,
) -> list[QAGroundTruth]:
    """Đọc và kiểm chứng dữ liệu chuẩn UIT-ViQuAD 2.0 (SQuAD v2.0 JSON)."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu UIT-ViQuAD 2.0: {path}")

    raw_text = path.read_text(encoding="utf-8")
    if require_nfc and not is_nfc(raw_text):
        raise ValueError(f"Tệp dữ liệu chưa được chuẩn hóa Unicode NFC: {path}")

    payload = json.loads(raw_text)
    if not isinstance(payload, dict) or "data" not in payload:
        raise ValueError(f"Cấu trúc JSON không đúng chuẩn UIT-ViQuAD 2.0: {path}")

    ground_truths: list[QAGroundTruth] = []
    seen_ids: set[str] = set()

    for article in payload["data"]:
        for paragraph in article["paragraphs"]:
            raw_context = paragraph["context"]
            context = normalize_nfc(raw_context)
            for qa in paragraph["qas"]:
                qa_id = str(qa["id"])
                if qa_id in seen_ids:
                    raise ValueError(f"Phát hiện mã câu hỏi trùng lặp trong dữ liệu: {qa_id}")
                seen_ids.add(qa_id)

                question = normalize_nfc(qa["question"])
                is_impossible = bool(qa.get("is_impossible", False))
                raw_answers = qa.get("answers", [])
                answer_texts: list[str] = []

                for ans in raw_answers:
                    ans_text = normalize_nfc(ans["text"])
                    if validate_offsets:
                        nfc_start = remap_char_offset_to_nfc(raw_context, ans["answer_start"])
                        _validate_span_offset(
                            context,
                            ans_text,
                            nfc_start,
                            qa_id=qa_id,
                            field_name="answers",
                        )
                    answer_texts.append(ans_text)

                if validate_offsets:
                    for plausible in qa.get("plausible_answers", []):
                        plausible_text = normalize_nfc(plausible["text"])
                        nfc_p_start = remap_char_offset_to_nfc(
                            raw_context, plausible["answer_start"]
                        )
                        _validate_span_offset(
                            context,
                            plausible_text,
                            nfc_p_start,
                            qa_id=qa_id,
                            field_name="plausible_answers",
                        )

                ground_truths.append(
                    QAGroundTruth(
                        id=qa_id,
                        question=question,
                        answers=answer_texts,
                        is_impossible=is_impossible,
                    )
                )

    return ground_truths

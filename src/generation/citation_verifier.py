"""Kiểm chứng trích dẫn nội tuyến [1][2], phát hiện số liệu ảo giác và ánh xạ tọa độ highlight."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.config import GeneratorConfig
from src.ingestion.text_utils import (
    WhitespaceWordSegmenter,
    WordSegmenter,
    normalize_nfc,
    tokenize_for_bm25,
)
from src.retrieval.hybrid import RetrievedParent

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*%?")
_THOUSAND_DOT_RE = re.compile(r"^[1-9]\d{0,2}(?:\.\d{3})+$")
_THOUSAND_COMMA_MULTI_RE = re.compile(r"^[1-9]\d{0,2}(?:,\d{3}){2,}$")
_ABSTENTION_HINTS = (
    "không đủ thông tin",
    "không có thông tin",
    "tài liệu không đề cập",
    "không được đề cập",
)
MONEY_QUERY_HINTS: tuple[str, ...] = (
    "lệ phí",
    "chi phí",
    "mức phí",
    "bao nhiêu tiền",
    "giá tiền",
    "số tiền",
    "đồng",
    "vnđ",
    "vnd",
    "mức phạt",
    "xử phạt",
    "tiền phạt",
    "kinh phí",
    "chi trả",
    "mức thuế",
    "mức bồi thường",
)
MONEY_CONTEXT_HINTS: tuple[str, ...] = (
    "lệ phí",
    "chi phí",
    "mức phí",
    "miễn phí",
    "tiền",
    "đồng",
    "vnđ",
    "vnd",
    "triệu",
    "nghìn",
    "ngàn",
    "tỷ đồng",
    "phạt tiền",
    "xử phạt",
    "mức phạt",
    "kinh phí",
    "ngân sách",
    "bồi thường",
    "mức thuế",
)
STRICT_QUANTITY_QUERY_HINTS: tuple[str, ...] = (
    "bao nhiêu",
    "mấy ngày",
    "mấy tháng",
    "mấy năm",
    "mấy lần",
    "mức phạt",
    "mức xử phạt",
    "mức phí",
    "mức kinh phí",
    "mức chi trả",
    "mức thuế",
    "tỷ lệ phần trăm",
    "thời hạn cụ thể",
)


def is_money_query(question: str) -> bool:
    """Kiểm tra câu hỏi có hỏi về mức tiền/lệ phí/chi phí/mức phạt hay không."""
    q_lower = normalize_nfc(question).lower()
    return any(hint in q_lower for hint in MONEY_QUERY_HINTS)


def has_money_context(text: str) -> bool:
    """Kiểm tra đoạn văn bản có chứa bằng chứng về tiền/lệ phí/xử phạt/kinh phí hay không."""
    t_lower = normalize_nfc(text).lower()
    return any(hint in t_lower for hint in MONEY_CONTEXT_HINTS)


def is_strict_quantity_query(question: str) -> bool:
    """Kiểm tra câu hỏi yêu cầu đích danh một định lượng/số liệu/thời hạn/mức phạt cụ thể."""
    q_lower = normalize_nfc(question).lower()
    return any(hint in q_lower for hint in STRICT_QUANTITY_QUERY_HINTS)


def has_numeric_fact(text: str) -> bool:
    """Kiểm tra đoạn văn bản có chứa ít nhất một con số cụ thể."""
    return bool(_NUMBER_TOKEN_RE.search(normalize_nfc(text)))


class VerifiedCitation(BaseModel):
    """Một trích dẫn [i] đã xác thực hợp lệ kèm tọa độ nguồn phục vụ highlight trên UI."""

    model_config = ConfigDict(extra="forbid")

    citation_id: int = Field(ge=1)
    doc_id: str = Field(min_length=1)
    parent_id: str = Field(min_length=1)
    section_path: str = ""
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    highlight_spans: list[tuple[int, int]] = Field(default_factory=list)
    excerpt: str = ""


class CitationVerificationResult(BaseModel):
    """Kết quả kiểm chứng tính có căn cứ của câu trả lời sinh ra."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    is_abstained: bool
    cited_ids: list[int] = Field(default_factory=list)
    invalid_ids: list[int] = Field(default_factory=list)
    missing_citations: bool = False
    unsupported_numbers: list[str] = Field(default_factory=list)
    support_ratio: float = Field(ge=0.0, le=1.0)
    verified_citations: list[VerifiedCitation] = Field(default_factory=list)
    final_answer: str
    warnings: list[str] = Field(default_factory=list)


def extract_citation_ids(text: str) -> list[int]:
    """Trích xuất tất cả chỉ số nguồn trong `[1]`, `[1][2]`, `[1, 2]` giữ thứ tự xuất hiện đầu."""
    seen: list[int] = []
    for match in _CITATION_GROUP_RE.finditer(text):
        for raw_num in match.group(1).split(","):
            num = int(raw_num.strip())
            if num not in seen:
                seen.append(num)
    return seen


def strip_inline_citations(text: str) -> str:
    """Xóa thẻ trích dẫn `[1][2]` để tách phần nội dung chữ phục vụ kiểm tra căn cứ."""
    cleaned = _CITATION_GROUP_RE.sub(" ", text)
    return " ".join(cleaned.split())


def is_abstention_answer(answer: str, abstention_message: str) -> bool:
    """Nhận diện câu trả lời từ chối có kiểm soát (Abstention)."""
    ans_norm = normalize_nfc(answer).strip().lower()
    if not ans_norm:
        return True
    msg_norm = normalize_nfc(abstention_message).strip().lower()
    if msg_norm in ans_norm:
        return True
    return any(hint in ans_norm for hint in _ABSTENTION_HINTS)


def normalize_vietnamese_number_token(token: str) -> str:
    """Chuẩn hóa số tiếng Việt/Anh về dạng chuẩn (`450.000` -> `450000`, `3,60` -> `3,6`)."""
    raw = token.strip()
    if not raw:
        return ""
    suffix = "%" if raw.endswith("%") else ""
    core = raw[:-1] if suffix else raw

    if "." in core and "," in core:
        if core.rfind(",") > core.rfind("."):
            core = core.replace(".", "")
        else:
            core = core.replace(",", "").replace(".", ",")
    elif _THOUSAND_DOT_RE.fullmatch(core):
        core = core.replace(".", "")
    elif _THOUSAND_COMMA_MULTI_RE.fullmatch(core):
        core = core.replace(",", "")
    elif core.count(".") == 1:
        core = core.replace(".", ",")

    if core.count(",") == 1:
        int_part, frac_part = core.split(",", 1)
        if int_part.isdigit():
            int_part = str(int(int_part))
        frac_trimmed = frac_part.rstrip("0")
        core = f"{int_part},{frac_trimmed}" if frac_trimmed else int_part
    elif core.isdigit():
        core = str(int(core))

    return f"{core}{suffix}"


def extract_normalized_numbers(text: str) -> list[str]:
    """Trích xuất mọi con số trong văn bản và chuẩn hóa về biểu diễn số học thống nhất."""
    return [
        norm
        for raw in _NUMBER_TOKEN_RE.findall(text)
        if (norm := normalize_vietnamese_number_token(raw))
    ]


def compute_grounding_support(
    answer: str,
    cited_texts: Sequence[str],
    *,
    segmenter: WordSegmenter | None = None,
) -> tuple[float, list[str]]:
    """Đo mức độ có căn cứ (từ khóa + số liệu) giữa câu trả lời và các nguồn đã trích dẫn."""
    active_seg = segmenter or WhitespaceWordSegmenter()
    clean_answer = strip_inline_citations(normalize_nfc(answer))
    if not clean_answer or not cited_texts:
        return 0.0, []

    combined_source = normalize_nfc("\n".join(cited_texts))
    ans_tokens = [
        t
        for t in tokenize_for_bm25(clean_answer, active_seg, lowercase=True, strip_punctuation=True)
        if len(t) >= 2 or t.isdigit()
    ]
    if not ans_tokens:
        return 0.0, []

    src_tokens = set(
        tokenize_for_bm25(combined_source, active_seg, lowercase=True, strip_punctuation=True)
    )
    token_overlap = sum(1 for t in ans_tokens if t in src_tokens) / len(ans_tokens)

    ans_numbers = extract_normalized_numbers(clean_answer)
    src_numbers = set(extract_normalized_numbers(combined_source))
    unsupported_numbers = [n for n in dict.fromkeys(ans_numbers) if n not in src_numbers]

    # Phạt mạnh nếu câu trả lời bịa đặt con số không tồn tại trong nguồn trích dẫn
    if ans_numbers:
        num_grounded_ratio = (len(ans_numbers) - len(unsupported_numbers)) / len(ans_numbers)
        support = 0.6 * token_overlap + 0.4 * max(0.0, num_grounded_ratio)
    else:
        support = token_overlap

    return round(max(0.0, min(1.0, support)), 6), unsupported_numbers


def verify_citations(
    answer: str,
    parents: Sequence[RetrievedParent],
    generator_cfg: GeneratorConfig,
    *,
    segmenter: WordSegmenter | None = None,
    min_support_ratio: float | None = None,
    enforce_abstention_on_failure: bool = False,
) -> CitationVerificationResult:
    """Kiểm chứng trích dẫn [1][2], đối chiếu số liệu và ánh xạ tọa độ highlight tài liệu gốc."""
    ans_nfc = normalize_nfc(answer).strip()
    abstention_msg = normalize_nfc(generator_cfg.abstention_message)
    effective_min_support = (
        min_support_ratio
        if min_support_ratio is not None
        else generator_cfg.min_citation_support_ratio
    )

    if is_abstention_answer(ans_nfc, abstention_msg):
        return CitationVerificationResult(
            is_valid=True,
            is_abstained=True,
            support_ratio=1.0,
            final_answer=ans_nfc or abstention_msg,
        )

    all_ids = extract_citation_ids(ans_nfc)
    max_id = len(parents)
    valid_ids = [cid for cid in all_ids if 1 <= cid <= max_id]
    invalid_ids = [cid for cid in all_ids if cid < 1 or cid > max_id]

    warnings: list[str] = []
    if invalid_ids:
        warnings.append(f"Phát hiện chỉ số trích dẫn ngoài phạm vi (1..{max_id}): {invalid_ids}")

    missing_citations = generator_cfg.require_inline_citations and len(valid_ids) == 0
    if missing_citations:
        warnings.append("Câu trả lời thiếu trích dẫn nội tuyến [i] bắt buộc.")

    verified_citations: list[VerifiedCitation] = []
    cited_texts: list[str] = []
    for cid in valid_ids:
        parent = parents[cid - 1]
        cited_texts.append(parent.text)
        spans = (
            list(parent.matched_child_spans)
            if parent.matched_child_spans
            else [(parent.char_start, parent.char_end)]
        )
        verified_citations.append(
            VerifiedCitation(
                citation_id=cid,
                doc_id=parent.doc_id,
                parent_id=parent.parent_id,
                section_path=parent.metadata.section_path,
                char_start=parent.char_start,
                char_end=parent.char_end,
                highlight_spans=spans,
                excerpt=parent.text[:240],
            )
        )

    support_sources = cited_texts if cited_texts else [p.text for p in parents]
    support_ratio, unsupported_numbers = compute_grounding_support(
        ans_nfc,
        support_sources,
        segmenter=segmenter,
    )
    if unsupported_numbers:
        warnings.append(
            f"Phát hiện con số không xuất hiện trong nguồn trích dẫn: {unsupported_numbers}"
        )
    if support_ratio < effective_min_support:
        warnings.append(
            f"Độ bám sát nguồn thấp ({support_ratio:.2f} < {effective_min_support:.2f}), "
            "nguy cơ ảo giác."
        )

    is_valid = (
        not invalid_ids
        and not missing_citations
        and not unsupported_numbers
        and support_ratio >= effective_min_support
    )

    final_answer = ans_nfc
    is_abstained = False
    if enforce_abstention_on_failure and not is_valid:
        final_answer = abstention_msg
        is_abstained = True
        verified_citations = []

    return CitationVerificationResult(
        is_valid=is_valid,
        is_abstained=is_abstained,
        cited_ids=valid_ids,
        invalid_ids=invalid_ids,
        missing_citations=missing_citations,
        unsupported_numbers=unsupported_numbers,
        support_ratio=support_ratio,
        verified_citations=verified_citations,
        final_answer=final_answer,
        warnings=warnings,
    )

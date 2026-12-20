"""Span Grounder Combo 1: tách trích dẫn `[n]` và định vị `(start_char, end_char)` trên Parent."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import GeneratorConfig, SpanGroundingConfig
from src.generation.citation_verifier import (
    compute_grounding_support,
    extract_citation_ids,
    is_abstention_answer,
    strip_inline_citations,
)
from src.generation.router import ExtractiveReaderProtocol
from src.ingestion.text_norm import (
    WhitespaceWordSegmenter,
    WordSegmenter,
    normalize_nfc,
    tokenize_for_bm25,
)
from src.retrieval.hybrid_retriever import ExpandedParentResult

GroundingMethod = Literal["extractive_qa", "vietnamese_sentence_match", "parent_fallback"]

_CLAIM_SENTENCE_RE = re.compile(r"(?:[^\n.]|\.(?=\d))+(?:\.|$)")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
_TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|$")


class GroundedCitationSpan(BaseModel):
    """Tọa độ chứng minh `(start_char, end_char)` chính xác trên `raw_text` của Parent Chunk."""

    model_config = ConfigDict(extra="forbid")

    citation_id: int = Field(ge=1)
    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    hierarchy_path: str = ""
    page_no: int = Field(default=1, ge=1)
    has_table: bool = False
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    global_start_char: int = Field(ge=0)
    global_end_char: int = Field(ge=0)
    quote: str = ""
    claim_text: str = ""
    grounding_method: GroundingMethod = "vietnamese_sentence_match"
    grounding_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def enforce_nfc_and_bounds(self) -> GroundedCitationSpan:
        self.parent_id = normalize_nfc(self.parent_id)
        self.doc_id = normalize_nfc(self.doc_id)
        self.hierarchy_path = normalize_nfc(self.hierarchy_path)
        self.quote = normalize_nfc(self.quote)
        self.claim_text = normalize_nfc(self.claim_text)
        if self.end_char < self.start_char:
            raise ValueError(f"end_char ({self.end_char}) phải >= start_char ({self.start_char}).")
        if self.global_end_char < self.global_start_char:
            raise ValueError(
                f"global_end_char ({self.global_end_char}) phải >= "
                f"global_start_char ({self.global_start_char})."
            )
        return self


class SpanGroundingResult(BaseModel):
    """Kết quả kiểm chứng trích dẫn `[n]` và ánh xạ tọa độ tô sáng trên tài liệu nguồn."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    is_abstained: bool
    cited_ids: list[int] = Field(default_factory=list)
    invalid_citation_ids: list[int] = Field(default_factory=list)
    grounded_spans: list[GroundedCitationSpan] = Field(default_factory=list)
    unsupported_numbers: list[str] = Field(default_factory=list)
    support_ratio: float = Field(ge=0.0, le=1.0)
    is_valid: bool
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_nfc(self) -> SpanGroundingResult:
        self.answer = normalize_nfc(self.answer)
        self.warnings = [normalize_nfc(w) for w in self.warnings]
        return self


def extract_claim_citations(answer: str) -> list[tuple[str, list[int]]]:
    """Tách từng câu khẳng định trong câu trả lời LLM kèm các mã trích dẫn `[n]` gắn trên câu đó."""
    nfc_answer = normalize_nfc(answer)
    claims: list[tuple[str, list[int]]] = []
    for match in _CLAIM_SENTENCE_RE.finditer(nfc_answer):
        raw_sent = match.group(0).strip()
        if not raw_sent:
            continue
        ids = extract_citation_ids(raw_sent)
        if ids:
            claims.append((strip_inline_citations(raw_sent), ids))
    return claims


def _iter_source_candidate_spans(raw_text: str) -> list[tuple[int, int, str]]:
    """Tách `raw_text` của Parent Chunk thành các dòng bảng hoặc câu tiếng Việt kèm tọa độ gốc."""
    candidates: list[tuple[int, int, str]] = []
    lines = raw_text.splitlines(keepends=True)
    line_records: list[tuple[int, int, str]] = []
    pos = 0
    for raw_line in lines:
        body = raw_line.rstrip("\r\n")
        line_records.append((pos, pos + len(body), body))
        pos += len(raw_line)

    idx = 0
    while idx < len(line_records):
        line_start, line_end, body = line_records[idx]
        stripped = body.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        if _TABLE_SEP_RE.match(stripped):
            idx += 1
            continue
        # Bỏ qua hàng tiêu đề cột bảng (hàng ngay trước |---|)
        if (
            stripped.startswith("|")
            and idx + 1 < len(line_records)
            and _TABLE_SEP_RE.match(line_records[idx + 1][2].strip())
        ):
            idx += 2
            continue
        # Hàng dữ liệu bảng giữ nguyên trọn hàng làm 1 đơn vị tọa độ (bỏ qua hàng ô trống `| | |`)
        if stripped.startswith("|") and stripped.endswith("|"):
            if not any(ch.isalnum() for ch in stripped):
                idx += 1
                continue
            lead = len(body) - len(body.lstrip())
            trail = len(body) - len(body.rstrip())
            s_idx = line_start + lead
            e_idx = line_end - trail
            if e_idx > s_idx:
                candidates.append((s_idx, e_idx, raw_text[s_idx:e_idx]))
            idx += 1
            continue

        # Văn xuôi: tách câu an toàn với số thập phân `3.60`
        for sm in _CLAIM_SENTENCE_RE.finditer(body):
            seg = sm.group(0)
            trimmed = seg.strip()
            if not trimmed or (trimmed.startswith("**Bảng") and trimmed.endswith("**")):
                continue
            lead = len(seg) - len(seg.lstrip())
            trail = len(seg) - len(seg.rstrip())
            s_idx = line_start + sm.start() + lead
            e_idx = line_start + sm.end() - trail
            if e_idx > s_idx:
                candidates.append((s_idx, e_idx, raw_text[s_idx:e_idx]))
        idx += 1

    return candidates


def _normalize_num(num: str) -> str:
    return num.replace(".", ",").strip()


class SpanGrounder:
    """Ánh xạ trích dẫn `[n]` từ câu trả lời LLM về `(start_char, end_char)` trên Parent Chunk."""

    def __init__(
        self,
        generator_cfg: GeneratorConfig,
        grounding_cfg: SpanGroundingConfig,
        *,
        segmenter: WordSegmenter | None = None,
        extractive_reader: ExtractiveReaderProtocol | None = None,
    ) -> None:
        self.generator_cfg = generator_cfg
        self.grounding_cfg = grounding_cfg
        self.segmenter = segmenter or WhitespaceWordSegmenter()
        self.extractive_reader = extractive_reader

    def _match_vietnamese_sentence(
        self,
        query_or_claim: str,
        raw_text: str,
    ) -> tuple[int, int, float]:
        """Fallback đối khớp câu/dòng bảng tiếng Việt bằng `pyvi` + đối chiếu số liệu chính xác."""
        candidates = _iter_source_candidate_spans(raw_text)
        if not candidates:
            end = min(len(raw_text), self.grounding_cfg.max_span_chars)
            return 0, end, 0.0

        claim_tokens = {
            t
            for t in tokenize_for_bm25(
                query_or_claim, self.segmenter, lowercase=True, strip_punctuation=True
            )
            if len(t) >= 2 or t.isdigit()
        }
        claim_nums = {_normalize_num(n) for n in _NUMBER_RE.findall(query_or_claim)}

        best: tuple[float, int, int] = (
            -1.0,
            0,
            min(len(raw_text), self.grounding_cfg.max_span_chars),
        )
        for start, end, snippet in candidates:
            snip_tokens = set(
                tokenize_for_bm25(snippet, self.segmenter, lowercase=True, strip_punctuation=True)
            )
            token_cov = (
                (len(claim_tokens & snip_tokens) / len(claim_tokens)) if claim_tokens else 0.0
            )

            if claim_nums:
                snip_nums = {_normalize_num(n) for n in _NUMBER_RE.findall(snippet)}
                num_cov = len(claim_nums & snip_nums) / len(claim_nums)
                score = 0.6 * token_cov + 0.4 * num_cov
            else:
                score = token_cov

            if score > best[0]:
                best = (score, start, end)

        return best[1], best[2], round(max(0.0, min(1.0, best[0])), 6)

    def _ground_single_citation(
        self,
        citation_id: int,
        claim_text: str,
        question: str,
        parent: ExpandedParentResult,
    ) -> GroundedCitationSpan:
        raw_text = normalize_nfc(parent.text)
        anchor_query = normalize_nfc(claim_text or question)

        # Ưu tiên 1: Dùng PhoBERT Extractive QA để tìm span chứng minh tinh gọn
        if self.extractive_reader is not None and self.grounding_cfg.prefer_extractive_grounder:
            pred = self.extractive_reader.extract(
                anchor_query,
                raw_text,
                example_id=f"ground:{parent.parent_id}:{citation_id}",
            )
            if (
                not pred.is_unanswerable
                and pred.char_start is not None
                and pred.char_end is not None
                and 0 <= pred.char_start < pred.char_end <= len(raw_text)
                and raw_text[pred.char_start : pred.char_end].strip()
            ):
                s_idx, e_idx = pred.char_start, pred.char_end
                return GroundedCitationSpan(
                    citation_id=citation_id,
                    parent_id=parent.parent_id,
                    doc_id=parent.doc_id,
                    hierarchy_path=parent.hierarchy_path,
                    page_no=parent.page_no,
                    has_table=parent.has_table,
                    start_char=s_idx,
                    end_char=e_idx,
                    global_start_char=parent.start_char + s_idx,
                    global_end_char=parent.start_char + e_idx,
                    quote=raw_text[s_idx:e_idx],
                    claim_text=claim_text,
                    grounding_method="extractive_qa",
                    grounding_score=round(pred.confidence, 6),
                )

        # Ưu tiên 2: Fallback đối khớp câu / hàng bảng tiếng Việt trên raw_text
        s_idx, e_idx, score = self._match_vietnamese_sentence(anchor_query, raw_text)
        if score >= self.grounding_cfg.min_sentence_overlap and e_idx > s_idx:
            return GroundedCitationSpan(
                citation_id=citation_id,
                parent_id=parent.parent_id,
                doc_id=parent.doc_id,
                hierarchy_path=parent.hierarchy_path,
                page_no=parent.page_no,
                has_table=parent.has_table,
                start_char=s_idx,
                end_char=e_idx,
                global_start_char=parent.start_char + s_idx,
                global_end_char=parent.start_char + e_idx,
                quote=raw_text[s_idx:e_idx],
                claim_text=claim_text,
                grounding_method="vietnamese_sentence_match",
                grounding_score=score,
            )

        # Fallback cuối cùng: neo đầu đoạn Parent Chunk (vẫn đảm bảo tọa độ hợp lệ trên raw_text)
        fallback_end = min(len(raw_text), self.grounding_cfg.max_span_chars)
        return GroundedCitationSpan(
            citation_id=citation_id,
            parent_id=parent.parent_id,
            doc_id=parent.doc_id,
            hierarchy_path=parent.hierarchy_path,
            page_no=parent.page_no,
            has_table=parent.has_table,
            start_char=0,
            end_char=fallback_end,
            global_start_char=parent.start_char,
            global_end_char=parent.start_char + fallback_end,
            quote=raw_text[:fallback_end],
            claim_text=claim_text,
            grounding_method="parent_fallback",
            grounding_score=score,
        )

    def ground(
        self,
        question: str,
        answer: str,
        parents: Sequence[ExpandedParentResult],
    ) -> SpanGroundingResult:
        """Tách mọi trích dẫn `[n]` và định vị `(start_char, end_char)` trên `raw_text` nguồn."""
        q_nfc = normalize_nfc(question)
        ans_nfc = normalize_nfc(answer).strip()
        abstention_msg = normalize_nfc(self.generator_cfg.abstention_message)

        if is_abstention_answer(ans_nfc, abstention_msg):
            return SpanGroundingResult(
                answer=ans_nfc or abstention_msg,
                is_abstained=True,
                support_ratio=1.0,
                is_valid=True,
            )

        all_ids = extract_citation_ids(ans_nfc)
        max_id = len(parents)
        valid_ids = [cid for cid in all_ids if 1 <= cid <= max_id]
        invalid_ids = [cid for cid in all_ids if cid < 1 or cid > max_id]

        warnings: list[str] = []
        if invalid_ids:
            warnings.append(f"Chỉ số trích dẫn ngoài phạm vi (1..{max_id}): {invalid_ids}")
        missing_cit = self.generator_cfg.require_inline_citations and not valid_ids
        if missing_cit:
            warnings.append("Câu trả lời thiếu trích dẫn nội tuyến [n] bắt buộc.")

        # Ghép câu khẳng định đầu tiên tương ứng với mỗi mã trích dẫn [n]
        claim_by_id: dict[int, str] = {}
        for claim_text, ids in extract_claim_citations(ans_nfc):
            for cid in ids:
                claim_by_id.setdefault(cid, claim_text)

        grounded_spans: list[GroundedCitationSpan] = []
        cited_texts: list[str] = []
        for cid in valid_ids:
            parent = parents[cid - 1]
            cited_texts.append(parent.text)
            grounded_spans.append(
                self._ground_single_citation(
                    cid,
                    claim_by_id.get(cid, strip_inline_citations(ans_nfc)),
                    q_nfc,
                    parent,
                )
            )

        support_sources = cited_texts if cited_texts else [p.text for p in parents]
        support_ratio, unsupported_numbers = compute_grounding_support(
            ans_nfc,
            support_sources,
            segmenter=self.segmenter,
        )
        if unsupported_numbers:
            warnings.append(f"Con số không có trong nguồn trích dẫn: {unsupported_numbers}")
        min_support = self.generator_cfg.min_citation_support_ratio
        if support_ratio < min_support:
            warnings.append(f"Độ bám sát nguồn thấp ({support_ratio:.2f} < {min_support:.2f}).")

        is_valid = (
            not invalid_ids
            and not missing_cit
            and not unsupported_numbers
            and support_ratio >= min_support
        )

        return SpanGroundingResult(
            answer=ans_nfc,
            is_abstained=False,
            cited_ids=valid_ids,
            invalid_citation_ids=invalid_ids,
            grounded_spans=grounded_spans,
            unsupported_numbers=unsupported_numbers,
            support_ratio=support_ratio,
            is_valid=is_valid,
            warnings=warnings,
        )


def should_abstain_from_grounding(
    grounding: SpanGroundingResult,
    grounding_cfg: SpanGroundingConfig,
) -> bool:
    """Quyết định ép từ chối khi câu trả lời LLM vi phạm kiểm chứng trích dẫn/số liệu."""
    if grounding.is_abstained:
        return True
    if not grounding_cfg.abstain_on_invalid_grounding:
        return False
    return not grounding.is_valid

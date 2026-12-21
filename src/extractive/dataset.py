"""Tiền xử lý Extractive QA tiếng Việt: ánh xạ ký tự PhoBERT, doc_stride và nhãn CLS."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import ExtractiveModelConfig
from src.ingestion.text_utils import (
    WhitespaceWordSegmenter,
    WordSegmenter,
    is_nfc,
    normalize_nfc,
    remap_char_offset_to_nfc,
)

_NON_WS_RE = re.compile(r"\S+")


class AnswerSpan(BaseModel):
    """Đáp án vàng với tọa độ ký tự trên văn bản gốc (đã chuẩn hóa NFC)."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    answer_start: int = Field(ge=0)

    @model_validator(mode="after")
    def enforce_nfc(self) -> AnswerSpan:
        self.text = normalize_nfc(self.text)
        return self

    @property
    def answer_end(self) -> int:
        return self.answer_start + len(self.text)


class ExtractiveExample(BaseModel):
    """Một mẫu hỏi đáp chuẩn UIT-ViQuAD 2.0 dùng cho huấn luyện và suy luận Extractive QA."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    title: str = ""
    context: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answers: list[AnswerSpan] = Field(default_factory=list)
    is_impossible: bool = False
    plausible_answers: list[AnswerSpan] = Field(default_factory=list)

    @model_validator(mode="after")
    def normalize_and_validate(self) -> ExtractiveExample:
        raw_context = self.context
        self.title = normalize_nfc(self.title)
        self.context = normalize_nfc(raw_context)
        self.question = normalize_nfc(self.question)

        if self.is_impossible and self.answers:
            raise ValueError(f"Mẫu unanswerable '{self.id}' không được chứa answers.")

        for ans in self.answers:
            ans.text = normalize_nfc(ans.text)
            ans.answer_start = remap_char_offset_to_nfc(raw_context, ans.answer_start)
            actual = self.context[ans.answer_start : ans.answer_end]
            if actual != ans.text:
                raise ValueError(
                    f"Lệch offset tại mẫu '{self.id}': mong đợi {ans.text!r} tại "
                    f"{ans.answer_start}, thực tế là {actual!r}."
                )

        for plausible in self.plausible_answers:
            plausible.text = normalize_nfc(plausible.text)
            clamped_p = min(max(0, plausible.answer_start), len(raw_context))
            plausible.answer_start = remap_char_offset_to_nfc(raw_context, clamped_p)

        return self


@dataclass(slots=True)
class SegmentedAlignment:
    """Ánh xạ 2 chiều giữa văn bản gốc NFC và văn bản đã tách từ tiếng Việt (có dấu `_`)."""

    original_text: str
    segmented_text: str
    seg_to_orig: tuple[int | None, ...]

    def seg_span_to_orig(self, seg_start: int, seg_end: int) -> tuple[int, int] | None:
        """Quy đổi đoạn ký tự [seg_start, seg_end) trên chuỗi tách từ về chuỗi gốc NFC."""
        if seg_start < 0 or seg_end > len(self.seg_to_orig) or seg_start >= seg_end:
            return None
        mapped = [
            orig_idx
            for idx in range(seg_start, seg_end)
            if (orig_idx := self.seg_to_orig[idx]) is not None
        ]
        if not mapped:
            return None
        return mapped[0], mapped[-1] + 1

    def orig_span_to_seg(self, orig_start: int, orig_end: int) -> tuple[int, int] | None:
        """Quy đổi đoạn ký tự [orig_start, orig_end) trên chuỗi gốc NFC sang chuỗi tách từ."""
        if orig_start < 0 or orig_end > len(self.original_text) or orig_start >= orig_end:
            return None
        first_seg: int | None = None
        last_seg: int | None = None
        for seg_idx, orig_idx in enumerate(self.seg_to_orig):
            if orig_idx is None:
                continue
            if orig_start <= orig_idx < orig_end:
                if first_seg is None:
                    first_seg = seg_idx
                last_seg = seg_idx
        if first_seg is None or last_seg is None:
            return None
        return first_seg, last_seg + 1


def build_segmented_alignment(
    original_text: str,
    segmented_text: str,
    *,
    lookahead: int = 8,
) -> SegmentedAlignment:
    """Dựng bảng ánh xạ ký tự chính xác từ chuỗi đã tách từ (`pyvi`/`vncorenlp`) về chuỗi gốc.

    Xử lý chuẩn xác các tình huống biên của tiếng Việt:
    - Dấu `_` được bộ tách từ chèn vào vị trí khoảng trắng (`học bổng` -> `học_bổng`).
    - Dấu `_` có sẵn trong văn bản gốc (`A_1` -> `A_1`).
    - Khoảng trắng bộ tách từ tự chèn quanh dấu câu (`(A_1):` -> `( A_1 ) :`, `120%` -> `120 %`).
    - Nhiều khoảng trắng liên tiếp bị gộp thành một khoảng trắng.
    """
    orig = normalize_nfc(original_text)
    seg = normalize_nfc(segmented_text)

    n_orig = len(orig)
    n_seg = len(seg)
    seg_to_orig: list[int | None] = [None] * n_seg

    i = 0
    j = 0
    while j < n_seg:
        ch_s = seg[j]

        # Bỏ qua khoảng trắng thừa trong văn bản gốc khi phía tách từ đang ở ký tự nội dung
        if not ch_s.isspace() and ch_s != "_":
            while i < n_orig and orig[i].isspace():
                i += 1

        if i >= n_orig:
            seg_to_orig[j] = None
            j += 1
            continue

        ch_o = orig[i]

        # Ca 1: Khớp trực tiếp ký tự (bao gồm cả dấu `_` vốn có trong văn bản gốc)
        if ch_s == ch_o:
            seg_to_orig[j] = i
            i += 1
            j += 1
            continue

        # Ca 2: Bộ tách từ ghép âm tiết bằng `_` thay cho khoảng trắng ở bản gốc
        if ch_s == "_" and ch_o.isspace():
            seg_to_orig[j] = i
            while i < n_orig and orig[i].isspace():
                i += 1
            j += 1
            continue

        # Ca 3: Khoảng trắng ở chuỗi tách từ
        if ch_s.isspace():
            if ch_o.isspace():
                seg_to_orig[j] = i
                while i < n_orig and orig[i].isspace():
                    i += 1
            else:
                # Khoảng trắng tổng hợp do bộ tách từ chèn quanh dấu câu
                seg_to_orig[j] = None
            j += 1
            continue

        # Ca 4: Dấu `_` xuất hiện nhưng bản gốc không có khoảng trắng (ví dụ sau dấu câu)
        if ch_s == "_":
            next_ws = next(
                (k for k in range(i, min(n_orig, i + lookahead)) if orig[k].isspace()),
                None,
            )
            if next_ws is not None:
                seg_to_orig[j] = next_ws
                i = next_ws
                while i < n_orig and orig[i].isspace():
                    i += 1
            else:
                seg_to_orig[j] = None
            j += 1
            continue

        # Ca 5: Đồng bộ cục bộ có giới hạn khi bộ tách từ thay đổi nhỏ một ký tự
        found_orig = orig.find(ch_s, i, min(n_orig, i + lookahead))
        if found_orig != -1:
            seg_to_orig[j] = found_orig
            i = found_orig + 1
            j += 1
            continue

        found_seg = seg.find(ch_o, j + 1, min(n_seg, j + lookahead))
        if found_seg != -1:
            seg_to_orig[j] = None
            j += 1
            continue

        seg_to_orig[j] = i
        i += 1
        j += 1

    return SegmentedAlignment(
        original_text=orig,
        segmented_text=seg,
        seg_to_orig=tuple(seg_to_orig),
    )


def segment_text_with_alignment(
    text: str,
    segmenter: WordSegmenter | None,
    *,
    use_word_segmentation: bool = True,
) -> SegmentedAlignment:
    """Chuẩn hóa NFC, tùy chọn tách từ tiếng Việt và trả về ánh xạ ký tự về văn bản gốc."""
    orig = normalize_nfc(text)
    if not use_word_segmentation or segmenter is None:
        return SegmentedAlignment(
            original_text=orig,
            segmented_text=orig,
            seg_to_orig=tuple(range(len(orig))),
        )
    segmented = segmenter.segment(orig)
    return build_segmented_alignment(orig, segmented)


@runtime_checkable
class SubwordTokenizerProtocol(Protocol):
    """Giao diện tokenizer chuẩn hóa để dùng chung giữa PhoBERT, XLM-R và unit test offline."""

    @property
    def cls_token_id(self) -> int: ...

    @property
    def sep_token_id(self) -> int: ...

    @property
    def pad_token_id(self) -> int: ...

    @property
    def num_pair_sep_tokens(self) -> int:
        """Số token ngăn cách giữa question và context (2 cho RoBERTa/PhoBERT/XLM-R, 1 cho BERT)."""
        ...

    def tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Trả về `(token_ids, [(char_start, char_end), ...])` không gồm special tokens."""
        ...


class WhitespaceSubwordTokenizer:
    """Tokenizer xác định chạy hoàn toàn offline cho Unit Test và Smoke Test trên CPU."""

    def __init__(
        self, vocab: dict[str, int] | None = None, *, num_pair_sep_tokens: int = 2
    ) -> None:
        self._vocab: dict[str, int] = {
            "<cls>": 0,
            "<pad>": 1,
            "<sep>": 2,
            "<unk>": 3,
        }
        if vocab:
            for token, idx in vocab.items():
                self._vocab[token] = idx
        self._num_pair_sep_tokens = num_pair_sep_tokens

    @property
    def cls_token_id(self) -> int:
        return self._vocab["<cls>"]

    @property
    def sep_token_id(self) -> int:
        return self._vocab["<sep>"]

    @property
    def pad_token_id(self) -> int:
        return self._vocab["<pad>"]

    @property
    def num_pair_sep_tokens(self) -> int:
        return self._num_pair_sep_tokens

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def _get_or_add(self, token: str) -> int:
        if token not in self._vocab:
            self._vocab[token] = len(self._vocab)
        return self._vocab[token]

    def tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        normalized = normalize_nfc(text)
        token_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for match in _NON_WS_RE.finditer(normalized):
            token_ids.append(self._get_or_add(match.group(0).lower()))
            offsets.append((match.start(), match.end()))
        return token_ids, offsets


def reconstruct_bpe_word_offsets(
    word: str,
    word_start: int,
    pieces: Sequence[str],
    *,
    continuation_suffix: str = "@@",
) -> list[tuple[int, int]]:
    """Ánh xạ từng mảnh BPE của một từ (kiểu PhoBERT `@@`) về tọa độ ký tự trong chuỗi tách từ."""
    if not pieces:
        return []

    word_end = word_start + len(word)
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for idx, piece in enumerate(pieces):
        cleaned = piece.removesuffix(continuation_suffix)
        is_special = cleaned.startswith("<") and cleaned.endswith(">")
        if cleaned and not is_special:
            pos = word.find(cleaned, cursor)
            if pos != -1:
                start = word_start + pos
                end = start + len(cleaned)
                offsets.append((start, end))
                cursor = pos + len(cleaned)
                continue

        # Fallback lookahead cho <unk> / ký tự đặc biệt: neo vào vị trí mảnh kế tiếp khớp trong word
        fallback_start = word_start + min(cursor, len(word))
        if idx == len(pieces) - 1:
            offsets.append((fallback_start, word_end))
            cursor = len(word)
            continue

        next_anchor: int | None = None
        for nxt in pieces[idx + 1 :]:
            nxt_clean = nxt.removesuffix(continuation_suffix)
            if nxt_clean and not (nxt_clean.startswith("<") and nxt_clean.endswith(">")):
                found = word.find(nxt_clean, cursor)
                if found != -1:
                    next_anchor = found
                    break

        if next_anchor is not None and next_anchor > cursor:
            fallback_end = word_start + next_anchor
        else:
            step = 1 if is_special else max(1, len(cleaned))
            fallback_end = min(fallback_start + step, word_end)
        offsets.append((fallback_start, fallback_end))
        cursor = fallback_end - word_start
    return offsets


@dataclass(slots=True)
class ExtractiveFeature:
    """Một cửa sổ `doc_stride` đã tokenize kèm offset mapping về văn bản gốc NFC."""

    example_id: str
    feature_index: int
    input_ids: list[int]
    attention_mask: list[int]
    offset_mapping: list[tuple[int, int] | None]
    cls_index: int
    context_text: str
    start_position: int | None = None
    end_position: int | None = None


def build_extractive_features(
    examples: Sequence[ExtractiveExample],
    tokenizer: SubwordTokenizerProtocol,
    model_cfg: ExtractiveModelConfig,
    *,
    segmenter: WordSegmenter | None = None,
    is_training: bool = True,
    pad_to_max_length: bool = False,
) -> list[ExtractiveFeature]:
    """Tạo danh sách cửa sổ trượt `doc_stride` cho PhoBERT-v2 / XLM-R, bảo toàn offset gốc."""
    active_segmenter = segmenter
    if model_cfg.use_word_segmentation and active_segmenter is None:
        active_segmenter = WhitespaceWordSegmenter()

    features: list[ExtractiveFeature] = []
    sep_block = [tokenizer.sep_token_id] * tokenizer.num_pair_sep_tokens
    special_count = 2 + tokenizer.num_pair_sep_tokens

    for example in examples:
        q_align = segment_text_with_alignment(
            example.question,
            active_segmenter,
            use_word_segmentation=model_cfg.use_word_segmentation,
        )
        c_align = segment_text_with_alignment(
            example.context,
            active_segmenter,
            use_word_segmentation=model_cfg.use_word_segmentation,
        )

        q_ids, _ = tokenizer.tokenize_with_offsets(q_align.segmented_text)
        q_ids = q_ids[: model_cfg.max_query_length]

        c_ids, c_seg_offsets = tokenizer.tokenize_with_offsets(c_align.segmented_text)
        c_orig_offsets: list[tuple[int, int] | None] = [
            c_align.seg_span_to_orig(seg_start, seg_end) for seg_start, seg_end in c_seg_offsets
        ]

        max_ctx_tokens = model_cfg.max_length - len(q_ids) - special_count
        if max_ctx_tokens <= 0:
            raise ValueError(
                f"max_length={model_cfg.max_length} quá nhỏ cho câu hỏi dài {len(q_ids)} token."
            )
        if model_cfg.doc_stride >= max_ctx_tokens:
            raise ValueError(
                f"doc_stride={model_cfg.doc_stride} phải nhỏ hơn số token ngữ cảnh tối đa "
                f"của cửa sổ ({max_ctx_tokens})."
            )

        step = max_ctx_tokens - model_cfg.doc_stride
        window_starts: list[int] = [0]
        if len(c_ids) > max_ctx_tokens:
            pos = step
            while pos < len(c_ids):
                window_starts.append(pos)
                if pos + max_ctx_tokens >= len(c_ids):
                    break
                pos += step

        for feat_idx, win_start in enumerate(window_starts):
            win_end = min(win_start + max_ctx_tokens, len(c_ids))
            win_ctx_ids = c_ids[win_start:win_end]
            win_ctx_offsets = c_orig_offsets[win_start:win_end]

            prefix_ids = [tokenizer.cls_token_id, *q_ids, *sep_block]
            ctx_token_offset = len(prefix_ids)

            input_ids = [*prefix_ids, *win_ctx_ids, tokenizer.sep_token_id]
            offset_mapping: list[tuple[int, int] | None] = [
                *([None] * len(prefix_ids)),
                *win_ctx_offsets,
                None,
            ]
            attention_mask = [1] * len(input_ids)

            if pad_to_max_length and len(input_ids) < model_cfg.max_length:
                pad_len = model_cfg.max_length - len(input_ids)
                input_ids.extend([tokenizer.pad_token_id] * pad_len)
                attention_mask.extend([0] * pad_len)
                offset_mapping.extend([None] * pad_len)

            cls_index = 0
            start_pos: int | None = None
            end_pos: int | None = None

            if is_training:
                start_pos, end_pos = _compute_window_labels(
                    example=example,
                    win_ctx_offsets=win_ctx_offsets,
                    ctx_token_offset=ctx_token_offset,
                    cls_index=cls_index,
                )

            features.append(
                ExtractiveFeature(
                    example_id=example.id,
                    feature_index=feat_idx,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    offset_mapping=offset_mapping,
                    cls_index=cls_index,
                    context_text=example.context,
                    start_position=start_pos,
                    end_position=end_pos,
                )
            )

    return features


def _compute_window_labels(
    *,
    example: ExtractiveExample,
    win_ctx_offsets: Sequence[tuple[int, int] | None],
    ctx_token_offset: int,
    cls_index: int,
) -> tuple[int, int]:
    """Gán nhãn (start_position, end_position) hoặc (cls_index, cls_index) cho No-Answer."""
    if example.is_impossible or not example.answers:
        return cls_index, cls_index

    valid_tokens = [(idx, span) for idx, span in enumerate(win_ctx_offsets) if span is not None]
    if not valid_tokens:
        return cls_index, cls_index

    win_char_start = valid_tokens[0][1][0]
    win_char_end = valid_tokens[-1][1][1]

    for gold in example.answers:
        gold_start = gold.answer_start
        gold_end = gold.answer_end
        if gold_start < win_char_start or gold_end > win_char_end:
            continue

        start_tok: int | None = None
        end_tok: int | None = None
        for idx, (tok_start, tok_end) in valid_tokens:
            if start_tok is None and tok_end > gold_start:
                start_tok = idx
            if tok_start < gold_end:
                end_tok = idx

        if start_tok is not None and end_tok is not None and start_tok <= end_tok:
            return ctx_token_offset + start_tok, ctx_token_offset + end_tok

    return cls_index, cls_index


def load_viquad2_examples(
    path: Path,
    *,
    require_nfc: bool = True,
) -> list[ExtractiveExample]:
    """Đọc bộ dữ liệu chuẩn UIT-ViQuAD 2.0 (SQuAD v2.0 JSON) thành danh sách ExtractiveExample."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu UIT-ViQuAD 2.0: {path}")

    raw_text = path.read_text(encoding="utf-8")
    if require_nfc and not is_nfc(raw_text):
        raise ValueError(f"Tệp dữ liệu chưa chuẩn hóa Unicode NFC: {path}")

    payload = json.loads(raw_text)
    if not isinstance(payload, dict) or "data" not in payload:
        raise ValueError(f"Cấu trúc JSON không đúng chuẩn UIT-ViQuAD 2.0: {path}")

    examples: list[ExtractiveExample] = []
    seen_ids: set[str] = set()

    for article in payload["data"]:
        title = normalize_nfc(str(article.get("title", "")))
        for paragraph in article["paragraphs"]:
            raw_context = paragraph["context"]
            context = normalize_nfc(raw_context)
            for qa in paragraph["qas"]:
                qa_id = str(qa["id"])
                if qa_id in seen_ids:
                    raise ValueError(f"Trùng lặp mã câu hỏi '{qa_id}' trong {path}")
                seen_ids.add(qa_id)

                answers = [
                    AnswerSpan(
                        text=normalize_nfc(a["text"]),
                        answer_start=remap_char_offset_to_nfc(raw_context, int(a["answer_start"])),
                    )
                    for a in qa.get("answers", [])
                ]
                plausible = [
                    AnswerSpan(
                        text=normalize_nfc(a["text"]),
                        answer_start=remap_char_offset_to_nfc(raw_context, int(a["answer_start"])),
                    )
                    for a in qa.get("plausible_answers", [])
                ]
                examples.append(
                    ExtractiveExample(
                        id=qa_id,
                        title=title,
                        context=context,
                        question=normalize_nfc(qa["question"]),
                        answers=answers,
                        is_impossible=bool(qa.get("is_impossible", False)),
                        plausible_answers=plausible,
                    )
                )
    return examples

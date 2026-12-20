"""Unit tests cho tiền xử lý Extractive QA: ánh xạ `_` PhoBERT, doc_stride và nhãn CLS."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

import pytest

from src.config import ExtractiveModelConfig, load_config
from src.extractive.dataset import (
    AnswerSpan,
    ExtractiveExample,
    WhitespaceSubwordTokenizer,
    build_extractive_features,
    build_segmented_alignment,
    load_viquad2_examples,
    reconstruct_bpe_word_offsets,
    segment_text_with_alignment,
)
from src.extractive.model import HFTokenizerAdapter
from src.ingestion.text_utils import PyviWordSegmenter


def test_segmented_alignment_handles_phobert_underscores_and_punctuation() -> None:
    original = "Học bổng  loại Xuất sắc (A_1): 120% học phí."
    segmented = "Học_bổng loại Xuất_sắc ( A_1 ) : 120 % học_phí ."

    align = build_segmented_alignment(original, segmented)

    for target in ("Học bổng", "Xuất sắc", "A_1", "(A_1)", "120% học phí"):
        orig_start = original.index(target)
        orig_end = orig_start + len(target)
        seg_span = align.orig_span_to_seg(orig_start, orig_end)
        assert seg_span is not None
        roundtrip = align.seg_span_to_orig(*seg_span)
        assert roundtrip == (orig_start, orig_end)
        assert original[roundtrip[0] : roundtrip[1]] == target


def test_segment_text_with_real_pyvi_preserves_original_spans() -> None:
    segmenter = PyviWordSegmenter()
    original = unicodedata.normalize(
        "NFD",
        "Sinh viên nhận học bổng loại Giỏi hưởng 110% mức học phí học kỳ (mã HB_02).",
    )
    align = segment_text_with_alignment(original, segmenter, use_word_segmentation=True)
    orig_nfc = align.original_text

    assert "học_bổng" in align.segmented_text.lower()
    for target in ("110% mức học phí học kỳ", "HB_02", "Sinh viên"):
        s = orig_nfc.index(target)
        e = s + len(target)
        seg_span = align.orig_span_to_seg(s, e)
        assert seg_span is not None
        mapped = align.seg_span_to_orig(*seg_span)
        assert mapped == (s, e)
        assert orig_nfc[mapped[0] : mapped[1]] == target


def test_duplicate_answer_spans_label_exact_second_occurrence() -> None:
    context = (
        "Học kỳ phụ đăng ký tối thiểu 12 tín chỉ cho hệ đặc biệt. "
        "Trong học kỳ chính sinh viên phải đăng ký tối thiểu 12 tín chỉ theo quy chế."
    )
    first_idx = context.index("12 tín chỉ")
    second_idx = context.index("12 tín chỉ", first_idx + 1)
    assert second_idx > first_idx

    example = ExtractiveExample(
        id="dup-01",
        context=context,
        question="Học kỳ chính đăng ký tối thiểu bao nhiêu tín chỉ?",
        answers=[AnswerSpan(text="12 tín chỉ", answer_start=second_idx)],
        is_impossible=False,
    )
    model_cfg = ExtractiveModelConfig(
        backbone="vinai/phobert-base-v2",
        use_word_segmentation=True,
        max_length=128,
        doc_stride=32,
        max_query_length=32,
        max_answer_length=20,
        n_best_size=10,
    )
    features = build_extractive_features(
        [example],
        WhitespaceSubwordTokenizer(),
        model_cfg,
        segmenter=PyviWordSegmenter(),
        is_training=True,
    )
    assert len(features) == 1
    feat = features[0]
    assert feat.start_position is not None and feat.end_position is not None
    assert feat.start_position > feat.cls_index

    start_span = feat.offset_mapping[feat.start_position]
    end_span = feat.offset_mapping[feat.end_position]
    assert start_span is not None and end_span is not None
    assert start_span[0] == second_idx
    assert context[start_span[0] : end_span[1]] == "12 tín chỉ"


def test_doc_stride_sliding_window_boundary_and_cls_for_out_of_window() -> None:
    prefix = " ".join(f"từ_{i}" for i in range(25))
    answer = "7 ngày làm việc"
    suffix = " ".join(f"sau_{i}" for i in range(25))
    context = f"{prefix} thời hạn nộp đơn là {answer} kể từ ngày công bố {suffix}."
    ans_start = context.index(answer)

    example = ExtractiveExample(
        id="stride-01",
        context=context,
        question="Thời hạn nộp đơn là bao lâu?",
        answers=[AnswerSpan(text=answer, answer_start=ans_start)],
        is_impossible=False,
    )
    model_cfg = ExtractiveModelConfig(
        backbone="vinai/phobert-base-v2",
        use_word_segmentation=False,
        max_length=36,
        doc_stride=10,
        max_query_length=12,
        max_answer_length=10,
        n_best_size=10,
    )
    features = build_extractive_features(
        [example],
        WhitespaceSubwordTokenizer(),
        model_cfg,
        is_training=True,
    )

    assert len(features) >= 3
    positive_windows = [f for f in features if f.start_position != f.cls_index]
    cls_windows = [f for f in features if f.start_position == f.cls_index]
    assert len(positive_windows) >= 1
    assert len(cls_windows) >= 1

    for feat in positive_windows:
        assert feat.start_position is not None and feat.end_position is not None
        s_off = feat.offset_mapping[feat.start_position]
        e_off = feat.offset_mapping[feat.end_position]
        assert s_off is not None and e_off is not None
        assert context[s_off[0] : e_off[1]] == answer


def test_impossible_example_maps_all_windows_to_cls() -> None:
    context = " ".join(f"nội_dung_{i}" for i in range(40)) + " học phí 30 ngày."
    example = ExtractiveExample(
        id="noans-01",
        context=context,
        question="Lệ phí phúc khảo là bao nhiêu?",
        answers=[],
        is_impossible=True,
        plausible_answers=[AnswerSpan(text="30 ngày", answer_start=context.index("30 ngày"))],
    )
    model_cfg = ExtractiveModelConfig(
        backbone="vinai/phobert-base-v2",
        use_word_segmentation=False,
        max_length=34,
        doc_stride=8,
        max_query_length=10,
        max_answer_length=10,
        n_best_size=10,
    )
    features = build_extractive_features(
        [example],
        WhitespaceSubwordTokenizer(),
        model_cfg,
        is_training=True,
    )
    assert len(features) >= 2
    for feat in features:
        assert feat.start_position == feat.cls_index
        assert feat.end_position == feat.cls_index


def test_reconstruct_bpe_word_offsets_and_hf_adapters() -> None:
    offsets = reconstruct_bpe_word_offsets("Học_bổng", 10, ["Học_@@", "bổng"])
    assert offsets == [(10, 14), (14, 18)]

    unk_offsets = reconstruct_bpe_word_offsets("XYZ", 5, ["<unk>"])
    assert unk_offsets == [(5, 8)]

    class FakeSlowPhobertTokenizer:
        is_fast = False
        cls_token_id = 0
        pad_token_id = 1
        sep_token_id = 2

        def build_inputs_with_special_tokens(
            self,
            ids_0: list[int],
            ids_1: list[int],
        ) -> list[int]:
            return [0, *ids_0, 2, 2, *ids_1, 2]

        def tokenize(self, word: str) -> list[str]:
            if word == "Học_bổng":
                return ["Học_@@", "bổng"]
            return [word]

        def convert_tokens_to_ids(self, pieces: list[str]) -> list[int]:
            return [10 + idx for idx, _ in enumerate(pieces)]

    class FakeFastXLMRTokenizer:
        is_fast = True
        cls_token_id = 0
        pad_token_id = 1
        sep_token_id = 2

        def build_inputs_with_special_tokens(
            self,
            ids_0: list[int],
            ids_1: list[int],
        ) -> list[int]:
            return [0, *ids_0, 2, 2, *ids_1, 2]

        def __call__(self, text: str, **_: Any) -> dict[str, Any]:
            return {"input_ids": [10, 11], "offset_mapping": [(0, 3), (4, 8)]}

    slow_adapter = HFTokenizerAdapter(FakeSlowPhobertTokenizer())
    assert slow_adapter.num_pair_sep_tokens == 2
    slow_ids, slow_offs = slow_adapter.tokenize_with_offsets("Học_bổng tốt")
    assert len(slow_ids) == 3
    assert slow_offs == [(0, 4), (4, 8), (9, 12)]

    fast_adapter = HFTokenizerAdapter(FakeFastXLMRTokenizer())
    fast_ids, fast_offs = fast_adapter.tokenize_with_offsets("Học bổng")
    assert fast_ids == [10, 11]
    assert fast_offs == [(0, 3), (4, 8)]


def test_build_features_on_tiny_viquad_with_real_pyvi(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    tiny_path = cfg.resolve_path(cfg.base.paths.tiny_viquad_path)
    examples = load_viquad2_examples(tiny_path)
    assert len(examples) == 10

    features = build_extractive_features(
        examples,
        WhitespaceSubwordTokenizer(),
        cfg.extractive.model,
        segmenter=PyviWordSegmenter(),
        is_training=True,
    )
    by_id = {feat.example_id: feat for feat in features}
    for ex in examples:
        feat = by_id[ex.id]
        if ex.is_impossible:
            assert feat.start_position == feat.cls_index
            assert feat.end_position == feat.cls_index
        else:
            assert feat.start_position is not None and feat.end_position is not None
            assert feat.start_position > feat.cls_index
            s_off = feat.offset_mapping[feat.start_position]
            e_off = feat.offset_mapping[feat.end_position]
            assert s_off is not None and e_off is not None
            extracted = ex.context[s_off[0] : e_off[1]]
            assert ex.answers[0].text in extracted


def test_extractive_example_rejects_bad_offset() -> None:
    with pytest.raises(ValueError, match="Lệch offset"):
        ExtractiveExample(
            id="bad-1",
            context="Thời gian học là 4 năm.",
            question="Bao lâu?",
            answers=[AnswerSpan(text="4 năm", answer_start=0)],
        )

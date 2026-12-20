"""Unit tests cho chuẩn hóa Unicode NFC và bộ tách từ tiếng Việt thống nhất."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from src.config import NLPConfig, load_config
from src.ingestion.text_utils import (
    PyviWordSegmenter,
    VnCoreNLPWordSegmenter,
    WhitespaceWordSegmenter,
    WordSegmenter,
    create_word_segmenter,
    is_nfc,
    normalize_nfc,
    tokenize_for_bm25,
)


def test_normalize_nfc_converts_nfd_vietnamese() -> None:
    nfc_text = "Học bổng khuyến khích học tập tiếng Việt"
    nfd_text = unicodedata.normalize("NFD", nfc_text)

    assert nfd_text != nfc_text
    assert not is_nfc(nfd_text)
    assert is_nfc(nfc_text)
    assert normalize_nfc(nfd_text) == nfc_text


def test_normalize_nfc_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        normalize_nfc(123)  # type: ignore[arg-type]


def test_pyvi_segmenter_compounds_vietnamese_and_normalizes_nfc() -> None:
    segmenter = PyviWordSegmenter()
    assert isinstance(segmenter, WordSegmenter)
    assert segmenter.name == "pyvi"

    raw = unicodedata.normalize("NFD", "Học bổng khuyến khích học tập dành cho sinh viên đại học")
    segmented = segmenter.segment(raw)

    assert is_nfc(segmented)
    assert "Học_bổng" in segmented
    assert "sinh_viên" in segmented
    assert segmenter.segment("   ") == ""
    assert segmenter.tokenize("   ") == []


def test_create_word_segmenter_from_config(configs_dir: Path, project_root: Path) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    segmenter = create_word_segmenter(cfg.base.nlp, project_root=project_root)

    assert isinstance(segmenter, PyviWordSegmenter)
    assert segmenter.name == "pyvi"


def test_create_whitespace_segmenter() -> None:
    nlp_cfg = NLPConfig(word_segmenter="whitespace")
    segmenter = create_word_segmenter(nlp_cfg)

    assert isinstance(segmenter, WhitespaceWordSegmenter)
    assert segmenter.tokenize("  Quy   chế   đào tạo ") == ["Quy", "chế", "đào", "tạo"]


def test_vncorenlp_adapter_fails_fast_when_unavailable(tmp_path: Path) -> None:
    segmenter = VnCoreNLPWordSegmenter(save_dir=tmp_path / "missing_vncorenlp")
    assert segmenter.name == "vncorenlp"
    with pytest.raises((RuntimeError, FileNotFoundError)):
        segmenter.segment("Sinh viên đại học")


def test_bm25_tokenizer_shares_segmenter_and_preserves_compounds() -> None:
    segmenter = PyviWordSegmenter()
    text = "Học bổng loại Xuất sắc yêu cầu điểm từ 3,60 trở lên (120% học phí)."

    phobert_tokens = [t.lower() for t in segmenter.tokenize(text)]
    bm25_tokens = tokenize_for_bm25(text, segmenter, lowercase=True, strip_punctuation=True)

    assert "học_bổng" in phobert_tokens
    assert "học_bổng" in bm25_tokens
    assert "3,60" in bm25_tokens
    assert "." not in bm25_tokens
    assert "(" not in bm25_tokens
    assert ")" not in bm25_tokens

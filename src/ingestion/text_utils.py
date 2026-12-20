"""Module tương thích ngược tái xuất chuẩn hóa NFC và tách từ từ `src/ingestion/text_norm.py`."""

from src.ingestion.text_norm import (
    PyviWordSegmenter,
    UnicodeForm,
    VnCoreNLPWordSegmenter,
    WhitespaceWordSegmenter,
    WordSegmenter,
    create_word_segmenter,
    is_nfc,
    normalize_nfc,
    normalize_unicode,
    remap_char_offset_to_nfc,
    tokenize_for_bm25,
)

__all__ = [
    "PyviWordSegmenter",
    "UnicodeForm",
    "VnCoreNLPWordSegmenter",
    "WhitespaceWordSegmenter",
    "WordSegmenter",
    "create_word_segmenter",
    "is_nfc",
    "normalize_nfc",
    "normalize_unicode",
    "remap_char_offset_to_nfc",
    "tokenize_for_bm25",
]

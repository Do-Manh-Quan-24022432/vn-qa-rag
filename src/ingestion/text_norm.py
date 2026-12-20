"""Chuẩn hóa Unicode NFC và bộ tách từ tiếng Việt thống nhất (`pyvi` / `vncorenlp`) cho Combo 1."""

from __future__ import annotations

import unicodedata
import warnings
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from src.config import NLPConfig

UnicodeForm = Literal["NFC", "NFD", "NFKC", "NFKD"]


def normalize_unicode(text: str, form: UnicodeForm = "NFC") -> str:
    """Chuẩn hóa chuỗi Unicode theo dạng chỉ định (mặc định NFC cho tiếng Việt)."""
    if not isinstance(text, str):
        raise TypeError(f"Đầu vào phải là str, nhận được {type(text).__name__}.")
    return unicodedata.normalize(form, text)


def normalize_nfc(text: str) -> str:
    """Chuẩn hóa bắt buộc chuỗi tiếng Việt sang dạng Unicode dựng sẵn (NFC)."""
    return normalize_unicode(text, "NFC")


def is_nfc(text: str) -> bool:
    """Kiểm tra chuỗi đã ở dạng chuẩn Unicode NFC hay chưa."""
    return text == normalize_nfc(text)


def remap_char_offset_to_nfc(raw_text: str, raw_offset: int) -> int:
    """Quy đổi chỉ số ký tự trên chuỗi đầu vào (kể cả NFD) sang vị trí chính xác trên chuỗi NFC."""
    if raw_offset < 0 or raw_offset > len(raw_text):
        raise ValueError(f"Chỉ số ký tự ngoài phạm vi chuỗi (len={len(raw_text)}): {raw_offset}")
    if is_nfc(raw_text):
        return raw_offset
    return len(normalize_nfc(raw_text[:raw_offset]))


@runtime_checkable
class WordSegmenter(Protocol):
    """Giao diện chung cho bộ tách từ tiếng Việt (dùng chung cho PhoBERT và BM25)."""

    @property
    def name(self) -> str:
        """Tên định danh của backend tách từ."""
        ...

    def segment(self, text: str) -> str:
        """Chuẩn hóa NFC và ghép âm tiết từ ghép tiếng Việt bằng dấu gạch dưới `_`."""
        ...

    def tokenize(self, text: str) -> list[str]:
        """Trả về danh sách token sau khi chuẩn hóa NFC và tách từ."""
        ...


class PyviWordSegmenter:
    """Adapter tách từ tiếng Việt sử dụng thư viện pyvi (thuần Python, không cần JVM)."""

    def __init__(self) -> None:
        self._tokenizer: object | None = None

    @property
    def name(self) -> str:
        return "pyvi"

    def _load_tokenizer(self) -> object:
        if self._tokenizer is None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"pyvi\..*")
                from pyvi import ViTokenizer

            self._tokenizer = ViTokenizer
        return self._tokenizer

    def segment(self, text: str) -> str:
        normalized = normalize_nfc(text)
        if not normalized.strip():
            return ""
        tokenizer = self._load_tokenizer()
        segmented: str = tokenizer.tokenize(normalized)  # type: ignore[attr-defined]
        return normalize_nfc(segmented)

    def tokenize(self, text: str) -> list[str]:
        segmented = self.segment(text)
        return segmented.split() if segmented else []


class VnCoreNLPWordSegmenter:
    """Adapter tùy chọn sử dụng py_vncorenlp (phù hợp trên Google Colab/Linux có Java JDK)."""

    def __init__(self, save_dir: Path | str) -> None:
        self._save_dir = Path(save_dir)
        self._model: object | None = None

    @property
    def name(self) -> str:
        return "vncorenlp"

    def _load_model(self) -> object:
        if self._model is None:
            try:
                import py_vncorenlp
            except ImportError as exc:
                raise RuntimeError(
                    "Backend 'vncorenlp' yêu cầu cài đặt `py_vncorenlp` và Java JDK. "
                    "Hãy cài đặt trên Colab/Linux hoặc đổi `nlp.word_segmenter: pyvi` "
                    "trong configs/base.yaml."
                ) from exc

            if not self._save_dir.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy thư mục mô hình VnCoreNLP tại: {self._save_dir}"
                )
            self._model = py_vncorenlp.VnCoreNLP(
                annotators=["wseg"],
                save_dir=str(self._save_dir.resolve()),
            )
        return self._model

    def segment(self, text: str) -> str:
        normalized = normalize_nfc(text)
        if not normalized.strip():
            return ""
        model = self._load_model()
        sentences: list[str] = model.word_segment(normalized)  # type: ignore[attr-defined]
        return normalize_nfc(" ".join(sentences))

    def tokenize(self, text: str) -> list[str]:
        segmented = self.segment(text)
        return segmented.split() if segmented else []


class WhitespaceWordSegmenter:
    """Bộ tách theo khoảng trắng đơn giản (chỉ dùng cho test hoặc mô hình không tách từ)."""

    @property
    def name(self) -> str:
        return "whitespace"

    def segment(self, text: str) -> str:
        normalized = normalize_nfc(text)
        return " ".join(normalized.split())

    def tokenize(self, text: str) -> list[str]:
        segmented = self.segment(text)
        return segmented.split() if segmented else []


def create_word_segmenter(
    nlp_config: NLPConfig,
    *,
    project_root: Path | None = None,
) -> WordSegmenter:
    """Khởi tạo bộ tách từ tiếng Việt thống nhất dựa theo cấu hình configs/base.yaml."""
    backend = nlp_config.word_segmenter
    if backend == "pyvi":
        return PyviWordSegmenter()
    if backend == "vncorenlp":
        save_dir = Path(nlp_config.vncorenlp_save_dir)
        if project_root is not None and not save_dir.is_absolute():
            save_dir = (project_root / save_dir).resolve()
        return VnCoreNLPWordSegmenter(save_dir=save_dir)
    if backend == "whitespace":
        return WhitespaceWordSegmenter()
    raise ValueError(f"Backend tách từ không được hỗ trợ: {backend!r}")


def _is_boundary_punctuation(char: str) -> bool:
    """Kiểm tra ký tự dấu câu ở rìa token (giữ nguyên `_` của từ ghép tiếng Việt)."""
    if char == "_":
        return False
    category = unicodedata.category(char)
    return category.startswith("P") or category.startswith("S")


def _strip_token_edge_punctuation(token: str) -> str:
    start = 0
    end = len(token)
    while start < end and _is_boundary_punctuation(token[start]):
        start += 1
    while end > start and _is_boundary_punctuation(token[end - 1]):
        end -= 1
    return token[start:end]


def tokenize_for_bm25(
    text: str,
    segmenter: WordSegmenter,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
) -> list[str]:
    """Chuẩn hóa NFC và tách token cho BM25, bảo toàn từ ghép tiếng Việt nối bằng `_`."""
    raw_tokens = segmenter.tokenize(normalize_nfc(text))
    tokens: list[str] = []
    for tok in raw_tokens:
        cleaned = _strip_token_edge_punctuation(tok) if strip_punctuation else tok
        if not cleaned:
            continue
        if lowercase:
            cleaned = cleaned.lower()
        tokens.append(cleaned)
    return tokens

"""Parser tài liệu Combo 1 dùng Docling cho PDF/DOCX/Markdown, chuẩn hóa NFC và giữ bảng biểu."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import DoclingConfig
from src.ingestion.text_norm import normalize_nfc

_MD_HEADING_RE = re.compile(r"^#+\s+(.+)$")
_TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|$")
_PAGE_MARKER_RE = re.compile(r"<!--\s*page\s*:\s*(\d+)\s*-->", re.IGNORECASE)


class DoclingPage(BaseModel):
    """Một trang tài liệu sau phân tích kèm phạm vi ký tự trên `markdown_content`."""

    model_config = ConfigDict(extra="forbid")

    page_no: int = Field(ge=1)
    text: str
    has_table: bool = False
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)

    @model_validator(mode="after")
    def enforce_nfc(self) -> DoclingPage:
        self.text = normalize_nfc(self.text)
        return self


class ParsedDoclingDocument(BaseModel):
    """Tài liệu đã chuẩn hóa NFC từ Docling, làm nguồn chuẩn duy nhất cho tọa độ highlight."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    title: str = ""
    source_path: str | None = None
    markdown_content: str = Field(min_length=1)
    pages: list[DoclingPage] = Field(min_length=1)
    has_tables: bool = False
    parser_backend: Literal["docling", "markdown_native"] = "docling"

    @model_validator(mode="after")
    def enforce_nfc(self) -> ParsedDoclingDocument:
        self.doc_id = normalize_nfc(self.doc_id)
        self.title = normalize_nfc(self.title)
        self.markdown_content = normalize_nfc(self.markdown_content)
        return self

    def page_for_char_offset(self, char_offset: int) -> int:
        """Tra cứu số trang (`page_no`) chứa vị trí ký tự `char_offset` trên `markdown_content`."""
        for page in self.pages:
            if page.start_char <= char_offset < page.end_char:
                return page.page_no
        return self.pages[-1].page_no


@runtime_checkable
class DoclingConverterProtocol(Protocol):
    """Giao diện chuyển đổi tài liệu cho phép tiêm giả lập Docling khi test offline."""

    def convert_to_pages(self, path: Path) -> list[tuple[int, str]]:
        """Chuyển tệp PDF/DOCX/Markdown thành danh sách `(page_no, markdown_text)`."""
        ...


def contains_markdown_table(text: str) -> bool:
    """Kiểm tra đoạn văn bản có chứa bảng Markdown hợp lệ (header + dòng phân cách `|---|`)."""
    lines = [ln.strip() for ln in text.splitlines()]
    for idx in range(len(lines) - 1):
        if (
            lines[idx].startswith("|")
            and lines[idx].endswith("|")
            and lines[idx].count("|") >= 2
            and _TABLE_SEP_RE.match(lines[idx + 1]) is not None
        ):
            return True
    return False


def extract_markdown_table_spans(text: str) -> list[tuple[int, int]]:
    """Trả về danh sách khoảng ký tự `(start_char, end_char)` của từng bảng Markdown nguyên vẹn."""
    spans: list[tuple[int, int]] = []
    raw_lines = text.splitlines(keepends=True)
    offsets: list[tuple[int, int, str]] = []
    pos = 0
    for raw in raw_lines:
        body = raw.rstrip("\r\n")
        offsets.append((pos, pos + len(body), body.strip()))
        pos += len(raw)

    idx = 0
    while idx < len(offsets) - 1:
        start, _, stripped = offsets[idx]
        _, _, next_stripped = offsets[idx + 1]
        if (
            stripped.startswith("|")
            and stripped.endswith("|")
            and stripped.count("|") >= 2
            and _TABLE_SEP_RE.match(next_stripped) is not None
        ):
            j = idx + 2
            while (
                j < len(offsets)
                and offsets[j][2].startswith("|")
                and offsets[j][2].endswith("|")
                and offsets[j][2].count("|") >= 2
            ):
                j += 1
            spans.append((start, offsets[j - 1][1]))
            idx = j
            continue
        idx += 1
    return spans


def _extract_title(markdown_text: str, fallback: str) -> str:
    for line in markdown_text.splitlines():
        match = _MD_HEADING_RE.match(line.strip())
        if match:
            return normalize_nfc(match.group(1).strip())
    return normalize_nfc(fallback)


class RealDoclingConverter:
    """Bộ chuyển đổi Docling chính thức (lazy-import `docling` để chạy nhẹ trên máy cục bộ)."""

    def __init__(self, docling_cfg: DoclingConfig) -> None:
        self.cfg = docling_cfg
        self._converter: Any | None = None

    def _load_converter(self) -> Any:
        if self._converter is None:
            try:
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import DocumentConverter, PdfFormatOption
            except ImportError as exc:
                raise RuntimeError(
                    "Thư viện `docling` chưa được cài đặt trong môi trường cục bộ. "
                    "Hãy chạy phân tích PDF/DOCX trên Google Colab hoặc hỏi xác nhận trước khi "
                    "cài đặt `docling`."
                ) from exc

            pdf_options = PdfPipelineOptions(
                do_ocr=self.cfg.do_ocr,
                do_table_structure=self.cfg.do_table_structure,
            )
            self._converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
                }
            )
        return self._converter

    def convert_to_pages(self, path: Path) -> list[tuple[int, str]]:
        converter = self._load_converter()
        result = converter.convert(str(path))
        doc = result.document

        pages_attr = getattr(doc, "pages", None)
        if isinstance(pages_attr, dict) and len(pages_attr) > 1:
            rendered_pages: list[tuple[int, str]] = []
            for page_no in sorted(pages_attr.keys()):
                try:
                    page_md = doc.export_to_markdown(page_no=int(page_no))
                except TypeError:
                    page_md = doc.export_to_markdown()
                    return [(1, normalize_nfc(page_md))]
                rendered_pages.append((int(page_no), normalize_nfc(page_md)))
            return rendered_pages

        full_md = doc.export_to_markdown()
        return [(1, normalize_nfc(full_md))]


def _split_markdown_into_pages(raw_markdown: str) -> list[tuple[int, str]]:
    """Tách văn bản Markdown theo dấu phân trang `<!-- page: N -->` hoặc `\\f` (nếu có)."""
    text = normalize_nfc(raw_markdown)
    if "\f" in text:
        parts = [p.strip() for p in text.split("\f") if p.strip()]
        return [(idx, part) for idx, part in enumerate(parts, start=1)] or [(1, text)]

    markers = list(_PAGE_MARKER_RE.finditer(text))
    if not markers:
        return [(1, text)]

    pages: list[tuple[int, str]] = []
    if markers[0].start() > 0 and text[: markers[0].start()].strip():
        pages.append((1, text[: markers[0].start()].strip()))
    for idx, match in enumerate(markers):
        page_no = max(1, int(match.group(1)))
        seg_start = match.end()
        seg_end = markers[idx + 1].start() if idx + 1 < len(markers) else len(text)
        body = text[seg_start:seg_end].strip()
        if body:
            pages.append((page_no, body))
    return pages or [(1, text)]


class DoclingDocumentParser:
    """Bộ phân tích tài liệu PDF/DOCX/Markdown theo chuẩn Combo 1 Production."""

    def __init__(
        self,
        docling_cfg: DoclingConfig,
        *,
        converter: DoclingConverterProtocol | None = None,
    ) -> None:
        self.cfg = docling_cfg
        self._converter: DoclingConverterProtocol = converter or RealDoclingConverter(docling_cfg)
        self._has_custom_converter = converter is not None

    def parse_file(
        self,
        path: Path,
        *,
        doc_id: str | None = None,
    ) -> ParsedDoclingDocument:
        """Phân tích tệp PDF/DOCX/Markdown, chuẩn hóa NFC và giữ nguyên bảng Markdown."""
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp tài liệu: {path}")

        suffix = path.suffix.lower()
        allowed = {ext.lower() for ext in self.cfg.supported_extensions}
        if suffix not in allowed:
            raise ValueError(
                f"Định dạng tệp '{suffix}' không nằm trong danh sách hỗ trợ {sorted(allowed)}."
            )

        resolved_doc_id = normalize_nfc(doc_id or path.stem)

        # Với PDF/DOCX bắt buộc đi qua Docling; với Markdown/TXT hỗ trợ đọc trực tiếp NFC
        if suffix in (".pdf", ".docx") or self._has_custom_converter:
            if not self.cfg.enabled and not self._has_custom_converter:
                raise RuntimeError("Docling đang bị tắt trong configs/rag.yaml.")
            raw_pages = self._converter.convert_to_pages(path)
            backend: Literal["docling", "markdown_native"] = "docling"
        else:
            try:
                raw_text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"Tệp '{path.name}' không đúng mã hóa UTF-8 hợp lệ nên không thể đọc văn bản."
                ) from exc
            if not raw_text.strip():
                raise ValueError(f"Tệp '{path.name}' chỉ chứa khoảng trắng, không có nội dung.")
            raw_pages = _split_markdown_into_pages(raw_text)
            backend = "markdown_native"

        return self._assemble_document(
            doc_id=resolved_doc_id,
            raw_pages=raw_pages,
            source_path=str(path),
            parser_backend=backend,
        )

    def parse_markdown_text(
        self,
        markdown_text: str,
        *,
        doc_id: str,
        title: str | None = None,
        source_path: str | None = None,
    ) -> ParsedDoclingDocument:
        """Phân tích trực tiếp chuỗi Markdown (hữu ích cho ingest trực tuyến và unit test)."""
        raw_pages = _split_markdown_into_pages(markdown_text)
        return self._assemble_document(
            doc_id=normalize_nfc(doc_id),
            raw_pages=raw_pages,
            source_path=source_path,
            parser_backend="markdown_native",
            title_override=title,
        )

    @staticmethod
    def _assemble_document(
        *,
        doc_id: str,
        raw_pages: list[tuple[int, str]],
        source_path: str | None,
        parser_backend: Literal["docling", "markdown_native"],
        title_override: str | None = None,
    ) -> ParsedDoclingDocument:
        if not raw_pages:
            raise ValueError(f"Tài liệu '{doc_id}' không có nội dung sau khi phân tích.")

        pieces: list[str] = []
        pages: list[DoclingPage] = []
        cursor = 0
        sep = "\n\n"

        for idx, (page_no, page_text) in enumerate(raw_pages):
            nfc_page = normalize_nfc(page_text)
            if idx > 0:
                pieces.append(sep)
                cursor += len(sep)
            start_char = cursor
            pieces.append(nfc_page)
            cursor += len(nfc_page)
            pages.append(
                DoclingPage(
                    page_no=max(1, int(page_no)),
                    text=nfc_page,
                    has_table=contains_markdown_table(nfc_page),
                    start_char=start_char,
                    end_char=cursor,
                )
            )

        full_markdown = normalize_nfc("".join(pieces))
        title = (
            normalize_nfc(title_override)
            if title_override
            else _extract_title(full_markdown, doc_id)
        )
        return ParsedDoclingDocument(
            doc_id=doc_id,
            title=title,
            source_path=source_path,
            markdown_content=full_markdown,
            pages=pages,
            has_tables=any(p.has_table for p in pages) or contains_markdown_table(full_markdown),
            parser_backend=parser_backend,
        )

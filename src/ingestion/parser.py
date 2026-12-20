"""Parser tài liệu tiếng Việt bảo toàn bảng Markdown và phân cấp Chương / Điều / Khoản / Điểm."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import IngestionConfig
from src.ingestion.text_utils import normalize_nfc

BlockType = Literal["heading", "paragraph", "table"]

_TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|$")
_CHUONG_RE = re.compile(r"^(?:#+\s*)?(Chương\s+[IVXLCDM\d]+.*)$", re.IGNORECASE)
_DIEU_RE = re.compile(r"^(?:#+\s*)?(Điều\s+\d+.*)$", re.IGNORECASE)
_KHOAN_RE = re.compile(r"^(?:#+\s*)?(Khoản\s+\d+)\b\.?", re.IGNORECASE)
_DIEM_RE = re.compile(r"^(?:#+\s*)?(Điểm\s+[a-zđ])\b\.?", re.IGNORECASE)
_TABLE_CAPTION_RE = re.compile(r"^(?:\*\*)?(Bảng\s+\d+\s*[:.].+?)(?:\*\*)?$", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^#+\s+(.+)$")


class Document(BaseModel):
    """Tài liệu nguồn đã chuẩn hóa Unicode NFC làm nguồn chuẩn duy nhất cho tọa độ highlight."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    title: str = ""
    content: str = Field(min_length=1)
    source_path: str | None = None

    @model_validator(mode="after")
    def enforce_nfc(self) -> Document:
        self.title = normalize_nfc(self.title)
        self.content = normalize_nfc(self.content)
        return self


class SectionMetadata(BaseModel):
    """Metadata phân cấp văn bản quy chế/pháp quy tiếng Việt và đánh dấu bảng biểu."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    title: str = ""
    chuong: str | None = None
    dieu: str | None = None
    khoan: str | None = None
    diem: str | None = None
    section_path: str = ""
    is_table: bool = False
    table_caption: str | None = None


class ParsedBlock(BaseModel):
    """Một khối ngữ nghĩa đã phân tích với tọa độ ký tự chính xác trên `document.content`."""

    model_config = ConfigDict(extra="forbid")

    block_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    block_type: BlockType
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    metadata: SectionMetadata
    table_header: list[str] = Field(default_factory=list)
    table_rows: list[str] = Field(default_factory=list)


@dataclass(slots=True)
class _LineSpan:
    raw: str
    stripped: str
    start: int
    end: int  # Không bao gồm ký tự xuống dòng cuối dòng


def _split_lines_with_offsets(text: str) -> list[_LineSpan]:
    lines: list[_LineSpan] = []
    pos = 0
    for raw in text.splitlines(keepends=True):
        body = raw.rstrip("\r\n")
        start = pos
        end = pos + len(body)
        lines.append(_LineSpan(raw=raw, stripped=body.strip(), start=start, end=end))
        pos += len(raw)
    return lines


def _is_table_row(stripped_line: str) -> bool:
    return (
        len(stripped_line) >= 3
        and stripped_line.startswith("|")
        and stripped_line.endswith("|")
        and stripped_line.count("|") >= 2
    )


def _build_section_path(
    chuong: str | None,
    dieu: str | None,
    khoan: str | None,
    diem: str | None,
) -> str:
    parts: list[str] = []
    for item in (chuong, dieu, khoan, diem):
        if not item:
            continue
        # Rút gọn nhãn dài ở dấu hai chấm / dấu chấm để đường dẫn gọn gàng
        short = item.split(":", 1)[0].split(".", 1)[0].strip()
        parts.append(short or item.strip())
    return " > ".join(parts)


def load_markdown_document(path: Path, *, doc_id: str | None = None) -> Document:
    """Nạp tệp Markdown/văn bản UTF-8, chuẩn hóa Unicode NFC và tự trích xuất tiêu đề."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tài liệu nguồn: {path}")

    content = normalize_nfc(path.read_text(encoding="utf-8"))
    resolved_id = doc_id or path.stem
    title = resolved_id
    for line in content.splitlines():
        m = _MD_HEADING_RE.match(line.strip())
        if m:
            title = m.group(1).strip()
            break

    return Document(
        doc_id=resolved_id,
        title=title,
        content=content,
        source_path=str(path),
    )


def parse_document(
    document: Document,
    ingestion_cfg: IngestionConfig,
) -> list[ParsedBlock]:
    """Phân tách tài liệu thành các khối ngữ nghĩa, bảo toàn bảng Markdown và phân cấp Việt Nam."""
    content = document.content
    lines = _split_lines_with_offsets(content)
    blocks: list[ParsedBlock] = []

    chuong: str | None = None
    dieu: str | None = None
    khoan: str | None = None
    diem: str | None = None
    pending_caption: str | None = None

    idx = 0
    total_lines = len(lines)

    while idx < total_lines:
        line = lines[idx]
        if not line.stripped:
            idx += 1
            continue

        # 1. Nhận diện khối bảng Markdown nguyên vẹn (header + separator + các dòng dữ liệu)
        if (
            ingestion_cfg.preserve_markdown_tables
            and _is_table_row(line.stripped)
            and idx + 1 < total_lines
            and _TABLE_SEP_RE.match(lines[idx + 1].stripped) is not None
        ):
            table_start = line.start
            header_lines = [lines[idx].stripped, lines[idx + 1].stripped]
            data_rows: list[str] = []
            j = idx + 2
            while j < total_lines and _is_table_row(lines[j].stripped):
                data_rows.append(lines[j].stripped)
                j += 1
            table_end = lines[j - 1].end

            meta = SectionMetadata(
                doc_id=document.doc_id,
                title=document.title,
                chuong=chuong,
                dieu=dieu,
                khoan=khoan,
                diem=diem,
                section_path=_build_section_path(chuong, dieu, khoan, diem),
                is_table=True,
                table_caption=pending_caption,
            )
            blocks.append(
                ParsedBlock(
                    block_id=f"{document.doc_id}:b{len(blocks):04d}",
                    doc_id=document.doc_id,
                    text=content[table_start:table_end],
                    block_type="table",
                    char_start=table_start,
                    char_end=table_end,
                    metadata=meta,
                    table_header=header_lines,
                    table_rows=data_rows,
                )
            )
            pending_caption = None
            idx = j
            continue

        # 2. Cập nhật ngữ cảnh phân cấp Chương / Điều / Khoản / Điểm
        is_heading_line = False
        if ingestion_cfg.detect_vietnamese_hierarchy:
            m_chuong = _CHUONG_RE.match(line.stripped)
            m_dieu = _DIEU_RE.match(line.stripped)
            m_khoan = _KHOAN_RE.match(line.stripped)
            m_diem = _DIEM_RE.match(line.stripped)

            if m_chuong:
                chuong = m_chuong.group(1).strip()
                dieu = None
                khoan = None
                diem = None
                pending_caption = None
                is_heading_line = True
            elif m_dieu:
                dieu = m_dieu.group(1).strip()
                khoan = None
                diem = None
                pending_caption = None
                is_heading_line = True
            elif m_khoan:
                khoan = m_khoan.group(1).strip()
                diem = None
                pending_caption = None
            elif m_diem:
                diem = m_diem.group(1).strip()

        if is_heading_line or _MD_HEADING_RE.match(line.stripped):
            meta = SectionMetadata(
                doc_id=document.doc_id,
                title=document.title,
                chuong=chuong,
                dieu=dieu,
                khoan=khoan,
                diem=diem,
                section_path=_build_section_path(chuong, dieu, khoan, diem),
                is_table=False,
            )
            blocks.append(
                ParsedBlock(
                    block_id=f"{document.doc_id}:b{len(blocks):04d}",
                    doc_id=document.doc_id,
                    text=content[line.start : line.end],
                    block_type="heading",
                    char_start=line.start,
                    char_end=line.end,
                    metadata=meta,
                )
            )
            idx += 1
            continue

        # 3. Nhận diện chú thích bảng (ví dụ: "**Bảng 1: ...**") tách thành block riêng
        m_caption = _TABLE_CAPTION_RE.match(line.stripped)
        if m_caption:
            pending_caption = m_caption.group(1).strip()
            meta = SectionMetadata(
                doc_id=document.doc_id,
                title=document.title,
                chuong=chuong,
                dieu=dieu,
                khoan=khoan,
                diem=diem,
                section_path=_build_section_path(chuong, dieu, khoan, diem),
                is_table=False,
                table_caption=pending_caption,
            )
            blocks.append(
                ParsedBlock(
                    block_id=f"{document.doc_id}:b{len(blocks):04d}",
                    doc_id=document.doc_id,
                    text=content[line.start : line.end],
                    block_type="paragraph",
                    char_start=line.start,
                    char_end=line.end,
                    metadata=meta,
                )
            )
            idx += 1
            continue

        # 4. Gom đoạn văn liên tiếp (dừng tại dòng trống, tiêu đề, chú thích bảng hoặc đầu bảng)
        para_start = line.start
        j = idx + 1
        while j < total_lines:
            nxt = lines[j]
            if not nxt.stripped:
                break
            if _MD_HEADING_RE.match(nxt.stripped) or _TABLE_CAPTION_RE.match(nxt.stripped):
                break
            if (
                ingestion_cfg.preserve_markdown_tables
                and _is_table_row(nxt.stripped)
                and j + 1 < total_lines
                and _TABLE_SEP_RE.match(lines[j + 1].stripped) is not None
            ):
                break
            if ingestion_cfg.detect_vietnamese_hierarchy and (
                _CHUONG_RE.match(nxt.stripped)
                or _DIEU_RE.match(nxt.stripped)
                or _KHOAN_RE.match(nxt.stripped)
            ):
                break
            j += 1

        para_end = lines[j - 1].end
        meta = SectionMetadata(
            doc_id=document.doc_id,
            title=document.title,
            chuong=chuong,
            dieu=dieu,
            khoan=khoan,
            diem=diem,
            section_path=_build_section_path(chuong, dieu, khoan, diem),
            is_table=False,
        )
        blocks.append(
            ParsedBlock(
                block_id=f"{document.doc_id}:b{len(blocks):04d}",
                doc_id=document.doc_id,
                text=content[para_start:para_end],
                block_type="paragraph",
                char_start=para_start,
                char_end=para_end,
                metadata=meta,
            )
        )
        idx = j

    return blocks

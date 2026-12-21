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
_PHAN_RE = re.compile(
    r"^(?:#+\s*)?((?i:Phần)\s+(?:(?i:thứ\s+(?:nhất|hai|ba|tư|bốn|năm|sáu|bảy|tám|chín|mười))"
    r"|[IVXLCDM]+|\d+)\b.*)$"
)
_CHUONG_RE = re.compile(r"^(?:#+\s*)?((?i:Chương)\s+(?:[IVXLCDM]+|\d+[A-Za-z]?)\b.*)$")
_PHU_LUC_RE = re.compile(
    r"^(?:(?:#+\s*)((?i:Phụ\s+lục)\b.*)"
    r"|((?i:Phụ\s+lục)\s+(?:(?i:số)\s+)?(?:[IVXLCDM]+|\d+[A-Za-z]?)\b(?:\s*[:.–—-].*|\s*$)))"
)
_MUC_RE = re.compile(r"^(?:#+\s*)?((?i:Mục)\s+(?:[IVXLCDM]+|\d+[A-Za-z]?)\b.*)$")
_TIEU_MUC_RE = re.compile(r"^(?:#+\s*)?((?i:Tiểu\s+mục)\s+(?:[IVXLCDM]+|\d+[A-Za-z]?)\b.*)$")
_DIEU_RE = re.compile(r"^(?:#+\s*)?((?i:Điều)\s+\d+[a-zđA-ZĐ]?\b.*)$")
_KHOAN_RE = re.compile(r"^(?:#+\s*)?((?i:Khoản)\s+\d+[a-zđA-ZĐ]?)\b\.?")
_NUMBERED_KHOAN_RE = re.compile(r"^(\d{1,3}[a-zđ]?)\.\s+\S")
_DIEM_RE = re.compile(r"^(?:#+\s*)?((?i:Điểm)\s+[a-zđA-ZĐ])\b[.)]?")
_LETTERED_DIEM_RE = re.compile(r"^([a-zđ])\)\s+\S")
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
    """Metadata phân cấp văn bản quy chế/pháp quy tiếng Việt 7 tầng và đánh dấu bảng biểu."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    title: str = ""
    phan: str | None = None
    chuong: str | None = None
    muc: str | None = None
    tieu_muc: str | None = None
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
    *,
    phan: str | None = None,
    muc: str | None = None,
    tieu_muc: str | None = None,
) -> str:
    parts: list[str] = []
    for item in (phan, chuong, muc, tieu_muc, dieu, khoan, diem):
        if not item:
            continue
        # Rút gọn nhãn dài ở dấu hai chấm / dấu chấm / dấu gạch ngang để đường dẫn gọn gàng
        short = re.split(r"[:.]|\s+[–—-]\s+", item, maxsplit=1)[0].strip()
        parts.append(short or item.strip())
    return " > ".join(parts)


def _is_hierarchy_boundary(
    stripped_line: str,
    *,
    has_active_dieu: bool,
    has_active_khoan: bool,
) -> bool:
    if (
        _PHAN_RE.match(stripped_line)
        or _CHUONG_RE.match(stripped_line)
        or _PHU_LUC_RE.match(stripped_line)
        or _MUC_RE.match(stripped_line)
        or _TIEU_MUC_RE.match(stripped_line)
        or _DIEU_RE.match(stripped_line)
        or _KHOAN_RE.match(stripped_line)
        or _DIEM_RE.match(stripped_line)
    ):
        return True
    if has_active_dieu and _NUMBERED_KHOAN_RE.match(stripped_line):
        return True
    return bool((has_active_khoan or has_active_dieu) and _LETTERED_DIEM_RE.match(stripped_line))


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

    phan: str | None = None
    chuong: str | None = None
    muc: str | None = None
    tieu_muc: str | None = None
    dieu: str | None = None
    khoan: str | None = None
    diem: str | None = None
    pending_caption: str | None = None

    def _make_meta(*, is_table: bool = False, caption: str | None = None) -> SectionMetadata:
        return SectionMetadata(
            doc_id=document.doc_id,
            title=document.title,
            phan=phan,
            chuong=chuong,
            muc=muc,
            tieu_muc=tieu_muc,
            dieu=dieu,
            khoan=khoan,
            diem=diem,
            section_path=_build_section_path(
                chuong,
                dieu,
                khoan,
                diem,
                phan=phan,
                muc=muc,
                tieu_muc=tieu_muc,
            ),
            is_table=is_table,
            table_caption=caption,
        )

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

            meta = _make_meta(is_table=True, caption=pending_caption)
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

        # 2. Cập nhật ngữ cảnh phân cấp 7 tầng Phần / Chương / Mục / Tiểu mục / Điều / Khoản / Điểm
        is_heading_line = False
        if ingestion_cfg.detect_vietnamese_hierarchy:
            m_phan = _PHAN_RE.match(line.stripped)
            m_chuong = _CHUONG_RE.match(line.stripped)
            m_phu_luc = _PHU_LUC_RE.match(line.stripped)
            m_muc = _MUC_RE.match(line.stripped)
            m_tieu_muc = _TIEU_MUC_RE.match(line.stripped)
            m_dieu = _DIEU_RE.match(line.stripped)
            m_khoan = _KHOAN_RE.match(line.stripped)
            m_num_khoan = _NUMBERED_KHOAN_RE.match(line.stripped) if dieu is not None else None
            m_diem = _DIEM_RE.match(line.stripped)
            m_let_diem = (
                _LETTERED_DIEM_RE.match(line.stripped)
                if (khoan is not None or dieu is not None)
                else None
            )

            if m_phan:
                phan = m_phan.group(1).strip()
                chuong = None
                muc = None
                tieu_muc = None
                dieu = None
                khoan = None
                diem = None
                pending_caption = None
                is_heading_line = True
            elif m_chuong:
                chuong = m_chuong.group(1).strip()
                muc = None
                tieu_muc = None
                dieu = None
                khoan = None
                diem = None
                pending_caption = None
                is_heading_line = True
            elif m_phu_luc:
                phan = None
                chuong = (m_phu_luc.group(1) or m_phu_luc.group(2) or "").strip()
                muc = None
                tieu_muc = None
                dieu = None
                khoan = None
                diem = None
                pending_caption = None
                is_heading_line = True
            elif m_muc:
                muc = m_muc.group(1).strip()
                tieu_muc = None
                dieu = None
                khoan = None
                diem = None
                pending_caption = None
                is_heading_line = True
            elif m_tieu_muc:
                tieu_muc = m_tieu_muc.group(1).strip()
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
            elif m_num_khoan:
                khoan = f"Khoản {m_num_khoan.group(1)}"
                diem = None
                pending_caption = None
            elif m_diem:
                diem = m_diem.group(1).strip()
            elif m_let_diem:
                diem = f"Điểm {m_let_diem.group(1).lower()}"

        if is_heading_line or _MD_HEADING_RE.match(line.stripped):
            meta = _make_meta(is_table=False)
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
            meta = _make_meta(is_table=False, caption=pending_caption)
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
            if ingestion_cfg.detect_vietnamese_hierarchy and _is_hierarchy_boundary(
                nxt.stripped,
                has_active_dieu=dieu is not None,
                has_active_khoan=khoan is not None,
            ):
                break
            j += 1

        para_end = lines[j - 1].end
        meta = _make_meta(is_table=False)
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

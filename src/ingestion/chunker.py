"""Parent-Child Chunker bảo toàn bảng Markdown và tọa độ ký tự chính xác trên tài liệu gốc."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.config import IngestionConfig
from src.ingestion.parser import Document, ParsedBlock, SectionMetadata, parse_document


class ParentChunk(BaseModel):
    """Chunk cha chứa ngữ cảnh đầy đủ cho Generator và neo tọa độ highlight tài liệu gốc."""

    model_config = ConfigDict(extra="forbid")

    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    metadata: SectionMetadata


class ChildChunk(BaseModel):
    """Chunk con kích thước nhỏ tối ưu cho truy hồi BM25 và Dense Embedding."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    metadata: SectionMetadata


class ChunkedDocument(BaseModel):
    """Kết quả hoàn chỉnh của tầng Ingestion cho một tài liệu."""

    model_config = ConfigDict(extra="forbid")

    document: Document
    parents: list[ParentChunk]
    children: list[ChildChunk]


def _section_group_key(
    block: ParsedBlock,
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    meta = block.metadata
    return (meta.phan, meta.chuong, meta.muc, meta.tieu_muc, meta.dieu)


def _group_blocks_into_parents(
    document: Document,
    blocks: Sequence[ParsedBlock],
    ingestion_cfg: IngestionConfig,
) -> list[tuple[ParentChunk, list[ParsedBlock]]]:
    """Gom các khối cùng mục (`Chương`, `Điều`) thành `ParentChunk`, không cắt ngang bảng."""
    if not blocks:
        return []

    max_size = ingestion_cfg.parent_chunk_size
    grouped: list[tuple[ParentChunk, list[ParsedBlock]]] = []
    current_blocks: list[ParsedBlock] = []

    def _flush() -> None:
        if not current_blocks:
            return
        # Nếu chỉ có 1 khối văn xuôi vượt quá parent_chunk_size -> tách theo parent_chunk_overlap
        if (
            len(current_blocks) == 1
            and current_blocks[0].block_type == "paragraph"
            and (current_blocks[0].char_end - current_blocks[0].char_start) > max_size
        ):
            oversized = current_blocks[0]
            p_spans = _split_text_with_offsets(
                document.content,
                oversized.char_start,
                oversized.char_end,
                chunk_size=max_size,
                chunk_overlap=ingestion_cfg.parent_chunk_overlap,
            )
            for p_start, p_end in p_spans:
                sub_block = oversized.model_copy(
                    update={
                        "text": document.content[p_start:p_end],
                        "char_start": p_start,
                        "char_end": p_end,
                    }
                )
                parent = ParentChunk(
                    parent_id=f"{document.doc_id}:p{len(grouped):04d}",
                    doc_id=document.doc_id,
                    text=document.content[p_start:p_end],
                    char_start=p_start,
                    char_end=p_end,
                    metadata=oversized.metadata,
                )
                grouped.append((parent, [sub_block]))
            current_blocks.clear()
            return

        p_start = current_blocks[0].char_start
        p_end = current_blocks[-1].char_end
        has_table = any(b.block_type == "table" for b in current_blocks)
        table_caption = next(
            (b.metadata.table_caption for b in current_blocks if b.metadata.table_caption),
            None,
        )
        # Chọn metadata đại diện giàu thông tin nhất (ưu tiên khối nội dung đầu tiên)
        rep = next((b for b in current_blocks if b.block_type != "heading"), current_blocks[0])
        meta = rep.metadata.model_copy(
            update={"is_table": has_table, "table_caption": table_caption}
        )
        parent = ParentChunk(
            parent_id=f"{document.doc_id}:p{len(grouped):04d}",
            doc_id=document.doc_id,
            text=document.content[p_start:p_end],
            char_start=p_start,
            char_end=p_end,
            metadata=meta,
        )
        grouped.append((parent, list(current_blocks)))
        current_blocks.clear()

    for block in blocks:
        if not current_blocks:
            current_blocks.append(block)
            continue

        same_section = _section_group_key(current_blocks[-1]) == _section_group_key(block)
        projected_len = block.char_end - current_blocks[0].char_start

        # Giữ tiêu đề và chú thích bảng gắn liền với khối nội dung/bảng tiếp theo nếu cùng section
        only_headings = all(b.block_type == "heading" for b in current_blocks)
        prev_is_caption = (
            block.block_type == "table"
            and block.metadata.table_caption is not None
            and current_blocks[-1].block_type == "paragraph"
            and current_blocks[-1].metadata.table_caption == block.metadata.table_caption
        )
        if same_section and (
            projected_len <= max_size
            or only_headings
            or (len(current_blocks) == 1 and prev_is_caption)
        ):
            current_blocks.append(block)
        else:
            carried_caption: ParsedBlock | None = None
            if prev_is_caption and len(current_blocks) > 1:
                carried_caption = current_blocks.pop()
            _flush()
            if carried_caption is not None:
                current_blocks.append(carried_caption)
            current_blocks.append(block)

    _flush()
    return grouped


def _split_text_with_offsets(
    full_content: str,
    span_start: int,
    span_end: int,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    """Cắt đoạn văn bản theo ranh giới câu/dòng/từ, trả về tọa độ gốc `(char_start, char_end)`."""
    if span_end <= span_start:
        return []
    if span_end - span_start <= chunk_size:
        return [(span_start, span_end)]

    spans: list[tuple[int, int]] = []
    cursor = span_start

    while cursor < span_end:
        while cursor < span_end and full_content[cursor].isspace():
            cursor += 1
        if cursor >= span_end:
            break

        hard_end = min(cursor + chunk_size, span_end)
        if hard_end >= span_end:
            end = span_end
        else:
            window = full_content[cursor:hard_end]
            # Ưu tiên cắt tại xuống dòng -> dấu kết câu -> khoảng trắng để không cắt giữa từ
            split_offset = -1
            min_cut = max(1, chunk_size // 3)
            for sep in ("\n\n", "\n", ". ", "; ", " "):
                found = window.rfind(sep)
                if found >= min_cut:
                    split_offset = found + (len(sep) if sep != " " else 0)
                    break
            end = cursor + split_offset if split_offset > 0 else hard_end

        # Loại bỏ khoảng trắng thừa ở cuối chunk
        trimmed_end = end
        while trimmed_end > cursor and full_content[trimmed_end - 1].isspace():
            trimmed_end -= 1
        if trimmed_end > cursor:
            spans.append((cursor, trimmed_end))

        if end >= span_end:
            break

        next_cursor = max(cursor + 1, end - chunk_overlap)
        # Tránh bắt đầu ở giữa một từ khi lùi overlap
        if next_cursor > cursor and not full_content[next_cursor - 1].isspace():
            ws = full_content.find(" ", next_cursor, end)
            if ws != -1:
                next_cursor = ws + 1
        cursor = next_cursor

    return spans


def _split_table_block_to_children(
    document: Document,
    parent: ParentChunk,
    block: ParsedBlock,
    ingestion_cfg: IngestionConfig,
    start_child_idx: int,
) -> list[ChildChunk]:
    """Tạo child chunks từ khối bảng Markdown, bảo toàn toàn vẹn từng hàng và lặp lại header."""
    max_size = ingestion_cfg.child_chunk_size
    caption_prefix = f"{block.metadata.table_caption}\n" if block.metadata.table_caption else ""

    if len(block.text) <= max_size or not ingestion_cfg.repeat_table_header_on_split:
        child_text = f"{caption_prefix}{block.text}" if caption_prefix else block.text
        return [
            ChildChunk(
                chunk_id=f"{parent.parent_id}:c{start_child_idx:03d}",
                parent_id=parent.parent_id,
                doc_id=document.doc_id,
                text=child_text,
                char_start=block.char_start,
                char_end=block.char_end,
                metadata=block.metadata,
            )
        ]

    # Tìm tọa độ gốc chính xác của từng dòng dữ liệu trong bảng
    header_block = "\n".join(block.table_header)
    prefix = f"{caption_prefix}{header_block}"
    row_offsets: list[tuple[str, int, int]] = []
    search_cursor = block.char_start
    for row in block.table_rows:
        pos = document.content.find(row, search_cursor, block.char_end)
        if pos == -1:
            pos = search_cursor
        row_end = min(block.char_end, pos + len(row))
        row_offsets.append((row, pos, row_end))
        search_cursor = row_end

    if not row_offsets:
        return [
            ChildChunk(
                chunk_id=f"{parent.parent_id}:c{start_child_idx:03d}",
                parent_id=parent.parent_id,
                doc_id=document.doc_id,
                text=f"{caption_prefix}{block.text}" if caption_prefix else block.text,
                char_start=block.char_start,
                char_end=block.char_end,
                metadata=block.metadata,
            )
        ]

    children: list[ChildChunk] = []
    current_rows: list[tuple[str, int, int]] = []
    current_len = len(prefix)

    for row_entry in row_offsets:
        row_text = row_entry[0]
        projected = current_len + 1 + len(row_text)
        if current_rows and projected > max_size:
            body = "\n".join(r[0] for r in current_rows)
            c_start = block.char_start if not children else current_rows[0][1]
            c_end = current_rows[-1][2]
            children.append(
                ChildChunk(
                    chunk_id=f"{parent.parent_id}:c{start_child_idx + len(children):03d}",
                    parent_id=parent.parent_id,
                    doc_id=document.doc_id,
                    text=f"{prefix}\n{body}",
                    char_start=c_start,
                    char_end=c_end,
                    metadata=block.metadata,
                )
            )
            current_rows = [row_entry]
            current_len = len(prefix) + 1 + len(row_text)
        else:
            current_rows.append(row_entry)
            current_len = projected

    if current_rows:
        body = "\n".join(r[0] for r in current_rows)
        c_start = block.char_start if not children else current_rows[0][1]
        c_end = current_rows[-1][2]
        children.append(
            ChildChunk(
                chunk_id=f"{parent.parent_id}:c{start_child_idx + len(children):03d}",
                parent_id=parent.parent_id,
                doc_id=document.doc_id,
                text=f"{prefix}\n{body}",
                char_start=c_start,
                char_end=c_end,
                metadata=block.metadata,
            )
        )

    return children


def chunk_document(
    document: Document,
    ingestion_cfg: IngestionConfig,
) -> ChunkedDocument:
    """Thực thi trọn gói tầng Ingestion: Parse bảng/phân cấp -> ParentChunk -> ChildChunk."""
    blocks = parse_document(document, ingestion_cfg)
    parent_groups = _group_blocks_into_parents(document, blocks, ingestion_cfg)

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    for parent, p_blocks in parent_groups:
        parents.append(parent)
        local_child_idx = 0

        for block in p_blocks:
            if block.block_type == "heading" and len(p_blocks) > 1:
                # Tiêu đề đã nằm trong parent text và metadata.section_path; tránh tạo child rỗng ý
                continue

            if block.block_type == "table":
                table_children = _split_table_block_to_children(
                    document,
                    parent,
                    block,
                    ingestion_cfg,
                    local_child_idx,
                )
                children.extend(table_children)
                local_child_idx += len(table_children)
                continue

            spans = _split_text_with_offsets(
                document.content,
                block.char_start,
                block.char_end,
                chunk_size=ingestion_cfg.child_chunk_size,
                chunk_overlap=ingestion_cfg.child_chunk_overlap,
            )
            for c_start, c_end in spans:
                snippet = document.content[c_start:c_end]
                if not snippet.strip():
                    continue
                children.append(
                    ChildChunk(
                        chunk_id=f"{parent.parent_id}:c{local_child_idx:03d}",
                        parent_id=parent.parent_id,
                        doc_id=document.doc_id,
                        text=snippet,
                        char_start=c_start,
                        char_end=c_end,
                        metadata=block.metadata,
                    )
                )
                local_child_idx += 1

    return ChunkedDocument(document=document, parents=parents, children=children)

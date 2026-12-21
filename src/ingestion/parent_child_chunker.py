"""Parent-Child Chunker Combo 1 (bảo toàn bảng biểu + Chương/Điều/Khoản) & SQLite Docstore."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import Combo1ChunkingConfig, IngestionConfig
from src.ingestion.docling_parser import DoclingPage, ParsedDoclingDocument
from src.ingestion.parser import Document, ParsedBlock, parse_document
from src.ingestion.text_norm import normalize_nfc


class Combo1ParentChunk(BaseModel):
    """Parent Chunk lưu trong SQLite Docstore, bảo toàn tuyệt đối bảng Markdown nguyên vẹn."""

    model_config = ConfigDict(extra="forbid")

    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    hierarchy_path: str = ""
    page_no: int = Field(ge=1)
    has_table: bool = False
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    table_caption: str | None = None

    @model_validator(mode="after")
    def enforce_nfc(self) -> Combo1ParentChunk:
        self.text = normalize_nfc(self.text)
        self.hierarchy_path = normalize_nfc(self.hierarchy_path)
        if self.table_caption is not None:
            self.table_caption = normalize_nfc(self.table_caption)
        return self


class Combo1ChildChunk(BaseModel):
    """Child Chunk lập chỉ mục vào BM25 và Qdrant kèm đủ metadata Combo 1."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    hierarchy_path: str = ""
    page_no: int = Field(ge=1)
    has_table: bool = False
    char_offset_in_parent: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    table_caption: str | None = None

    @model_validator(mode="after")
    def enforce_nfc(self) -> Combo1ChildChunk:
        self.text = normalize_nfc(self.text)
        self.hierarchy_path = normalize_nfc(self.hierarchy_path)
        if self.table_caption is not None:
            self.table_caption = normalize_nfc(self.table_caption)
        return self


class Combo1ChunkedDocument(BaseModel):
    """Kết quả trọn vẹn của bước Parent-Child Chunking Combo 1."""

    model_config = ConfigDict(extra="forbid")

    document: ParsedDoclingDocument
    parents: list[Combo1ParentChunk]
    children: list[Combo1ChildChunk]


class SQLiteParentDocstore:
    """Kho lưu trữ bền vững Parent Chunks bằng SQLite (`data/processed/docstore.db`)."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if str(db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    parent_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    hierarchy_path TEXT NOT NULL,
                    page_no INTEGER NOT NULL,
                    has_table INTEGER NOT NULL,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,
                    table_caption TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc_id ON parent_chunks (doc_id)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_path TEXT,
                    markdown_content TEXT NOT NULL,
                    pages_json TEXT NOT NULL,
                    has_tables INTEGER NOT NULL,
                    parser_backend TEXT NOT NULL
                )
                """
            )

    def __enter__(self) -> SQLiteParentDocstore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_parents(self, parents: Sequence[Combo1ParentChunk]) -> int:
        if not parents:
            return 0
        rows = [
            (
                p.parent_id,
                p.doc_id,
                p.text,
                p.hierarchy_path,
                p.page_no,
                int(p.has_table),
                p.start_char,
                p.end_char,
                p.table_caption,
            )
            for p in parents
        ]
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO parent_chunks (
                    parent_id, doc_id, text, hierarchy_path, page_no,
                    has_table, start_char, end_char, table_caption
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(parent_id) DO UPDATE SET
                    doc_id=excluded.doc_id,
                    text=excluded.text,
                    hierarchy_path=excluded.hierarchy_path,
                    page_no=excluded.page_no,
                    has_table=excluded.has_table,
                    start_char=excluded.start_char,
                    end_char=excluded.end_char,
                    table_caption=excluded.table_caption
                """,
                rows,
            )
        return len(rows)

    @staticmethod
    def _row_to_parent(row: sqlite3.Row) -> Combo1ParentChunk:
        return Combo1ParentChunk(
            parent_id=str(row["parent_id"]),
            doc_id=str(row["doc_id"]),
            text=str(row["text"]),
            hierarchy_path=str(row["hierarchy_path"]),
            page_no=int(row["page_no"]),
            has_table=bool(row["has_table"]),
            start_char=int(row["start_char"]),
            end_char=int(row["end_char"]),
            table_caption=row["table_caption"],
        )

    def get_parent(self, parent_id: str) -> Combo1ParentChunk | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM parent_chunks WHERE parent_id = ?",
                (parent_id,),
            )
            row = cur.fetchone()
        return self._row_to_parent(row) if row is not None else None

    def get_parents(self, parent_ids: Sequence[str]) -> list[Combo1ParentChunk]:
        """Lấy danh sách ParentChunk theo đúng thứ tự `parent_ids` đầu vào (đã khử trùng)."""
        unique_ids = list(dict.fromkeys(parent_ids))
        if not unique_ids:
            return []
        placeholders = ",".join("?" for _ in unique_ids)
        with self._lock:
            cur = self._conn.execute(
                f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})",
                unique_ids,
            )
            rows = cur.fetchall()
        by_id = {str(r["parent_id"]): self._row_to_parent(r) for r in rows}
        return [by_id[pid] for pid in unique_ids if pid in by_id]

    def list_by_doc(self, doc_id: str) -> list[Combo1ParentChunk]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM parent_chunks WHERE doc_id = ? ORDER BY start_char ASC",
                (doc_id,),
            )
            rows = cur.fetchall()
        return [self._row_to_parent(r) for r in rows]

    def upsert_document(self, doc: ParsedDoclingDocument) -> None:
        """Lưu bền vững toàn văn `ParsedDoclingDocument` để tự khôi phục sau khi restart."""
        pages_json = json.dumps(
            [p.model_dump(mode="json") for p in doc.pages],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, title, source_path, markdown_content,
                    pages_json, has_tables, parser_backend
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title=excluded.title,
                    source_path=excluded.source_path,
                    markdown_content=excluded.markdown_content,
                    pages_json=excluded.pages_json,
                    has_tables=excluded.has_tables,
                    parser_backend=excluded.parser_backend
                """,
                (
                    doc.doc_id,
                    doc.title,
                    doc.source_path,
                    doc.markdown_content,
                    pages_json,
                    int(doc.has_tables),
                    doc.parser_backend,
                ),
            )

    def list_documents(self) -> list[ParsedDoclingDocument]:
        """Tải lại toàn bộ `ParsedDoclingDocument` đã lưu trong SQLite (khôi phục khi restart)."""
        with self._lock:
            cur = self._conn.execute("SELECT * FROM documents ORDER BY doc_id ASC")
            rows = cur.fetchall()
        docs: list[ParsedDoclingDocument] = []
        for row in rows:
            pages = [DoclingPage.model_validate(p) for p in json.loads(str(row["pages_json"]))]
            docs.append(
                ParsedDoclingDocument(
                    doc_id=str(row["doc_id"]),
                    title=str(row["title"]),
                    source_path=row["source_path"],
                    markdown_content=str(row["markdown_content"]),
                    pages=pages,
                    has_tables=bool(row["has_tables"]),
                    parser_backend=row["parser_backend"],
                )
            )
        return docs

    def replace_document(
        self,
        doc: ParsedDoclingDocument,
        parents: Sequence[Combo1ParentChunk],
    ) -> int:
        """Thay thế nguyên tử tài liệu + toàn bộ Parent Chunks trong đúng 1 transaction SQLite."""
        pages_json = json.dumps(
            [p.model_dump(mode="json") for p in doc.pages],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        rows = [
            (
                p.parent_id,
                p.doc_id,
                p.text,
                p.hierarchy_path,
                p.page_no,
                int(p.has_table),
                p.start_char,
                p.end_char,
                p.table_caption,
            )
            for p in parents
        ]
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc.doc_id,))
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc.doc_id,))
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, title, source_path, markdown_content,
                    pages_json, has_tables, parser_backend
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.doc_id,
                    doc.title,
                    doc.source_path,
                    doc.markdown_content,
                    pages_json,
                    int(doc.has_tables),
                    doc.parser_backend,
                ),
            )
            if rows:
                self._conn.executemany(
                    """
                    INSERT INTO parent_chunks (
                        parent_id, doc_id, text, hierarchy_path, page_no,
                        has_table, start_char, end_char, table_caption
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        return len(rows)

    def delete_doc(self, doc_id: str) -> int:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            cur = self._conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
        return int(cur.rowcount)

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM parent_chunks")
            row = cur.fetchone()
        return int(row[0]) if row is not None else 0


def _split_text_spans(
    content: str,
    span_start: int,
    span_end: int,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    if span_end <= span_start:
        return []
    if span_end - span_start <= chunk_size:
        return [(span_start, span_end)]

    spans: list[tuple[int, int]] = []
    cursor = span_start
    while cursor < span_end:
        while cursor < span_end and content[cursor].isspace():
            cursor += 1
        if cursor >= span_end:
            break

        hard_end = min(cursor + chunk_size, span_end)
        if hard_end >= span_end:
            end = span_end
        else:
            window = content[cursor:hard_end]
            split_offset = -1
            min_cut = max(1, chunk_size // 3)
            for sep in ("\n\n", "\n", ". ", "; ", " "):
                found = window.rfind(sep)
                if found >= min_cut:
                    split_offset = found + (len(sep) if sep != " " else 0)
                    break
            end = cursor + split_offset if split_offset > 0 else hard_end

        trimmed_end = end
        while trimmed_end > cursor and content[trimmed_end - 1].isspace():
            trimmed_end -= 1
        if trimmed_end > cursor:
            spans.append((cursor, trimmed_end))

        if end >= span_end:
            break

        next_cursor = max(cursor + 1, end - chunk_overlap)
        if next_cursor > cursor and not content[next_cursor - 1].isspace():
            ws = content.find(" ", next_cursor, end)
            if ws != -1:
                next_cursor = ws + 1
        cursor = next_cursor
    return spans


def _section_key(
    block: ParsedBlock,
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    meta = block.metadata
    return (meta.phan, meta.chuong, meta.muc, meta.tieu_muc, meta.dieu)


def _split_table_to_combo1_children(
    parsed_doc: ParsedDoclingDocument,
    parent: Combo1ParentChunk,
    block: ParsedBlock,
    cfg: Combo1ChunkingConfig,
    start_child_idx: int,
) -> list[Combo1ChildChunk]:
    """Tạo child chunks từ khối bảng trong Parent Chunk, giữ nguyên hàng & lặp header khi tách."""
    content = parsed_doc.markdown_content
    caption_prefix = f"{block.metadata.table_caption}\n" if block.metadata.table_caption else ""

    if len(block.text) <= cfg.child_chunk_size or not cfg.repeat_table_header_on_split:
        child_text = f"{caption_prefix}{block.text}" if caption_prefix else block.text
        return [
            Combo1ChildChunk(
                chunk_id=f"{parent.parent_id}:c{start_child_idx:03d}",
                parent_id=parent.parent_id,
                doc_id=parsed_doc.doc_id,
                text=child_text,
                hierarchy_path=block.metadata.section_path or parent.hierarchy_path,
                page_no=parsed_doc.page_for_char_offset(block.char_start),
                has_table=True,
                char_offset_in_parent=max(0, block.char_start - parent.start_char),
                start_char=block.char_start,
                end_char=block.char_end,
                table_caption=block.metadata.table_caption,
            )
        ]

    header_block = "\n".join(block.table_header)
    prefix = f"{caption_prefix}{header_block}"
    row_offsets: list[tuple[str, int, int]] = []
    search_cursor = block.char_start
    for row in block.table_rows:
        pos = content.find(row, search_cursor, block.char_end)
        if pos == -1:
            pos = search_cursor
        row_end = min(block.char_end, pos + len(row))
        row_offsets.append((row, pos, row_end))
        search_cursor = row_end

    if not row_offsets:
        return [
            Combo1ChildChunk(
                chunk_id=f"{parent.parent_id}:c{start_child_idx:03d}",
                parent_id=parent.parent_id,
                doc_id=parsed_doc.doc_id,
                text=f"{caption_prefix}{block.text}" if caption_prefix else block.text,
                hierarchy_path=block.metadata.section_path or parent.hierarchy_path,
                page_no=parsed_doc.page_for_char_offset(block.char_start),
                has_table=True,
                char_offset_in_parent=max(0, block.char_start - parent.start_char),
                start_char=block.char_start,
                end_char=block.char_end,
                table_caption=block.metadata.table_caption,
            )
        ]

    children: list[Combo1ChildChunk] = []
    current_rows: list[tuple[str, int, int]] = []
    current_len = len(prefix)

    def _emit_table_child() -> None:
        if not current_rows:
            return
        body = "\n".join(r[0] for r in current_rows)
        c_start = block.char_start if not children else current_rows[0][1]
        c_end = current_rows[-1][2]
        children.append(
            Combo1ChildChunk(
                chunk_id=f"{parent.parent_id}:c{start_child_idx + len(children):03d}",
                parent_id=parent.parent_id,
                doc_id=parsed_doc.doc_id,
                text=f"{prefix}\n{body}",
                hierarchy_path=block.metadata.section_path or parent.hierarchy_path,
                page_no=parsed_doc.page_for_char_offset(c_start),
                has_table=True,
                char_offset_in_parent=max(0, c_start - parent.start_char),
                start_char=c_start,
                end_char=c_end,
                table_caption=block.metadata.table_caption,
            )
        )

    for row_entry in row_offsets:
        projected = current_len + 1 + len(row_entry[0])
        if current_rows and projected > cfg.child_chunk_size:
            _emit_table_child()
            current_rows = [row_entry]
            current_len = len(prefix) + 1 + len(row_entry[0])
        else:
            current_rows.append(row_entry)
            current_len = projected
    _emit_table_child()
    return children


class ParentChildChunker:
    """Bộ phân mảnh Parent-Child chuẩn Combo 1: giữ bảng nguyên khối + lưu SQLite Parent Store."""

    def __init__(
        self,
        chunking_cfg: Combo1ChunkingConfig,
        *,
        docstore: SQLiteParentDocstore | None = None,
    ) -> None:
        self.cfg = chunking_cfg
        self.docstore = docstore

    def chunk(
        self,
        parsed_doc: ParsedDoclingDocument,
        *,
        persist_parents: bool = True,
    ) -> Combo1ChunkedDocument:
        """Tạo Parent Chunks (nguyên bảng) + Child Chunks (Chương > Điều > Khoản) + lưu SQLite."""
        content = parsed_doc.markdown_content
        compat_cfg = IngestionConfig(
            preserve_markdown_tables=self.cfg.preserve_markdown_tables,
            repeat_table_header_on_split=self.cfg.repeat_table_header_on_split,
            detect_vietnamese_hierarchy=self.cfg.detect_vietnamese_hierarchy,
            parent_chunk_size=self.cfg.parent_chunk_size,
            parent_chunk_overlap=self.cfg.parent_chunk_overlap,
            child_chunk_size=self.cfg.child_chunk_size,
            child_chunk_overlap=self.cfg.child_chunk_overlap,
        )
        base_doc = Document(
            doc_id=parsed_doc.doc_id,
            title=parsed_doc.title,
            content=content,
            source_path=parsed_doc.source_path,
        )
        blocks = parse_document(base_doc, compat_cfg)
        parent_groups = self._group_blocks_into_parents(parsed_doc, blocks)

        parents: list[Combo1ParentChunk] = []
        children: list[Combo1ChildChunk] = []

        for parent, p_blocks in parent_groups:
            parents.append(parent)
            local_idx = 0

            for block in p_blocks:
                if block.block_type == "heading" and len(p_blocks) > 1:
                    continue

                if block.block_type == "table":
                    t_children = _split_table_to_combo1_children(
                        parsed_doc,
                        parent,
                        block,
                        self.cfg,
                        local_idx,
                    )
                    children.extend(t_children)
                    local_idx += len(t_children)
                    continue

                spans = _split_text_spans(
                    content,
                    block.char_start,
                    block.char_end,
                    chunk_size=self.cfg.child_chunk_size,
                    chunk_overlap=self.cfg.child_chunk_overlap,
                )
                for c_start, c_end in spans:
                    snippet = content[c_start:c_end]
                    if not snippet.strip():
                        continue
                    children.append(
                        Combo1ChildChunk(
                            chunk_id=f"{parent.parent_id}:c{local_idx:03d}",
                            parent_id=parent.parent_id,
                            doc_id=parsed_doc.doc_id,
                            text=snippet,
                            hierarchy_path=block.metadata.section_path or parent.hierarchy_path,
                            page_no=parsed_doc.page_for_char_offset(c_start),
                            has_table=False,
                            char_offset_in_parent=max(0, c_start - parent.start_char),
                            start_char=c_start,
                            end_char=c_end,
                        )
                    )
                    local_idx += 1

        if persist_parents and self.docstore is not None:
            self.docstore.upsert_parents(parents)

        return Combo1ChunkedDocument(
            document=parsed_doc,
            parents=parents,
            children=children,
        )

    def _group_blocks_into_parents(
        self,
        parsed_doc: ParsedDoclingDocument,
        blocks: Sequence[ParsedBlock],
    ) -> list[tuple[Combo1ParentChunk, list[ParsedBlock]]]:
        """Gom khối cùng mục (`Chương`, `Điều`) thành `Combo1ParentChunk`, không cắt bảng."""
        if not blocks:
            return []

        content = parsed_doc.markdown_content
        max_size = self.cfg.parent_chunk_size
        grouped: list[tuple[Combo1ParentChunk, list[ParsedBlock]]] = []
        current: list[ParsedBlock] = []

        def _flush() -> None:
            if not current:
                return
            # Tách đoạn văn xuôi quá khổ theo parent_chunk_overlap; bảng luôn giữ nguyên 1 Parent
            if (
                len(current) == 1
                and current[0].block_type == "paragraph"
                and (current[0].char_end - current[0].char_start) > max_size
            ):
                oversized = current[0]
                p_spans = _split_text_spans(
                    content,
                    oversized.char_start,
                    oversized.char_end,
                    chunk_size=max_size,
                    chunk_overlap=self.cfg.parent_chunk_overlap,
                )
                for p_start, p_end in p_spans:
                    sub_block = oversized.model_copy(
                        update={
                            "text": content[p_start:p_end],
                            "char_start": p_start,
                            "char_end": p_end,
                        }
                    )
                    parent = Combo1ParentChunk(
                        parent_id=f"{parsed_doc.doc_id}:p{len(grouped):04d}",
                        doc_id=parsed_doc.doc_id,
                        text=content[p_start:p_end],
                        hierarchy_path=oversized.metadata.section_path,
                        page_no=parsed_doc.page_for_char_offset(p_start),
                        has_table=False,
                        start_char=p_start,
                        end_char=p_end,
                    )
                    grouped.append((parent, [sub_block]))
                current.clear()
                return

            p_start = current[0].char_start
            p_end = current[-1].char_end
            has_table = any(b.block_type == "table" for b in current)
            captions = [
                b.metadata.table_caption
                for b in current
                if b.block_type == "table" and b.metadata.table_caption
            ]
            table_caption = " | ".join(dict.fromkeys(captions)) if captions else None
            rep = next((b for b in current if b.block_type != "heading"), current[0])
            parent = Combo1ParentChunk(
                parent_id=f"{parsed_doc.doc_id}:p{len(grouped):04d}",
                doc_id=parsed_doc.doc_id,
                text=content[p_start:p_end],
                hierarchy_path=rep.metadata.section_path,
                page_no=parsed_doc.page_for_char_offset(p_start),
                has_table=has_table,
                start_char=p_start,
                end_char=p_end,
                table_caption=table_caption,
            )
            grouped.append((parent, list(current)))
            current.clear()

        for block in blocks:
            if not current:
                current.append(block)
                continue

            same_section = _section_key(current[-1]) == _section_key(block)
            projected_len = block.char_end - current[0].char_start
            only_headings = all(b.block_type == "heading" for b in current)
            prev_is_caption = (
                block.block_type == "table"
                and block.metadata.table_caption is not None
                and current[-1].block_type == "paragraph"
                and current[-1].metadata.table_caption == block.metadata.table_caption
            )

            # Giữ bảng trọn vẹn trong 1 Parent (và luôn giữ chú thích bảng đi cùng bảng)
            if same_section and (
                projected_len <= max_size
                or only_headings
                or (len(current) == 1 and prev_is_caption)
            ):
                current.append(block)
            else:
                carried_caption: ParsedBlock | None = None
                if prev_is_caption and len(current) > 1:
                    carried_caption = current.pop()
                _flush()
                if carried_caption is not None:
                    current.append(carried_caption)
                current.append(block)

        _flush()
        return grouped

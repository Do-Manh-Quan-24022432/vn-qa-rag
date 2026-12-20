"""Unit tests cho tầng Ingestion: parser bảng biểu, phân cấp Chương/Điều/Khoản và Parent-Child."""

from __future__ import annotations

from pathlib import Path

from src.config import IngestionConfig, load_config
from src.ingestion.chunker import chunk_document
from src.ingestion.parser import load_markdown_document, parse_document


def test_parse_tiny_regulation_preserves_hierarchy_tables_and_exact_offsets(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    reg_path = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
    doc = load_markdown_document(reg_path)

    blocks = parse_document(doc, cfg.retrieval.ingestion)
    assert len(blocks) > 10

    # Mọi block đều khớp nguyên văn với lát cắt tọa độ trên tài liệu gốc NFC
    for block in blocks:
        assert doc.content[block.char_start : block.char_end] == block.text

    table_blocks = [b for b in blocks if b.block_type == "table"]
    assert len(table_blocks) == 2

    table_1, table_2 = table_blocks
    assert table_1.metadata.is_table is True
    assert table_1.metadata.chuong is not None and "Chương II" in table_1.metadata.chuong
    assert table_1.metadata.dieu is not None and "Điều 3" in table_1.metadata.dieu
    assert table_1.metadata.table_caption is not None and "Bảng 1" in table_1.metadata.table_caption
    assert len(table_1.table_header) == 2
    assert len(table_1.table_rows) == 8

    assert table_2.metadata.is_table is True
    assert table_2.metadata.chuong is not None and "Chương III" in table_2.metadata.chuong
    assert table_2.metadata.dieu is not None and "Điều 5" in table_2.metadata.dieu
    assert table_2.metadata.table_caption is not None and "Bảng 2" in table_2.metadata.table_caption
    assert len(table_2.table_rows) == 3


def test_parent_child_chunker_repeats_table_headers_and_preserves_bounds(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    reg_path = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
    doc = load_markdown_document(reg_path)

    chunked = chunk_document(doc, cfg.retrieval.ingestion)
    parent_by_id = {p.parent_id: p for p in chunked.parents}

    assert len(chunked.parents) >= 6
    assert len(chunked.children) >= len(chunked.parents)

    # Mọi ParentChunk khớp nguyên văn chuỗi nguồn
    for parent in chunked.parents:
        assert doc.content[parent.char_start : parent.char_end] == parent.text

    # Mọi ChildChunk đều trỏ đúng ParentChunk và nằm gọn trong phạm vi tọa độ của cha
    table_children = []
    for child in chunked.children:
        assert child.parent_id in parent_by_id
        parent = parent_by_id[child.parent_id]
        assert parent.char_start <= child.char_start < child.char_end <= parent.char_end
        if child.metadata.is_table:
            table_children.append(child)

    # Với child_chunk_size=350, Bảng 1 (8 dòng) bị chia theo ranh giới dòng và lặp header ở mỗi phần
    table_1_children = [
        c
        for c in table_children
        if c.metadata.table_caption and "Bảng 1" in c.metadata.table_caption
    ]
    assert len(table_1_children) >= 2
    for tc in table_1_children:
        lines = [ln.strip() for ln in tc.text.splitlines() if ln.strip().startswith("|")]
        assert len(lines) >= 3
        assert "Thang điểm 10" in lines[0]
        assert lines[1].startswith("| :---")
        # Không có hàng nào bị cắt dở giữa chừng
        for row in lines:
            assert row.startswith("|") and row.endswith("|")


def test_large_child_chunk_keeps_table_intact_as_single_child(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    reg_path = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
    doc = load_markdown_document(reg_path)

    large_cfg = IngestionConfig(
        preserve_markdown_tables=True,
        repeat_table_header_on_split=True,
        detect_vietnamese_hierarchy=True,
        parent_chunk_size=2000,
        parent_chunk_overlap=100,
        child_chunk_size=1500,
        child_chunk_overlap=100,
    )
    chunked = chunk_document(doc, large_cfg)
    table_children = [c for c in chunked.children if c.metadata.is_table]
    assert len(table_children) == 2

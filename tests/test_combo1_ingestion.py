"""Unit tests Combo 1 Ingestion: Docling parser, giữ nguyên bảng khi chunking & SQLite Docstore."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from src.config import Combo1ChunkingConfig, load_config
from src.ingestion.docling_parser import (
    DoclingDocumentParser,
    RealDoclingConverter,
    extract_markdown_table_spans,
)
from src.ingestion.parent_child_chunker import ParentChildChunker, SQLiteParentDocstore
from src.ingestion.text_norm import is_nfc


def test_rag_yaml_loaded_with_combo1_production_params(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    assert cfg.rag.docling.enabled is True
    assert cfg.rag.docling.preserve_markdown_tables is True
    assert cfg.rag.chunking.docstore_sqlite_path == "data/processed/docstore.db"
    assert cfg.rag.dense.model_name == "BAAI/bge-m3"
    assert cfg.rag.dense.embedding_dim == 1024
    assert cfg.rag.rrf.k == 60
    assert cfg.rag.reranker.model_name == "BAAI/bge-reranker-v2-m3"
    assert cfg.rag.evaluation.eval_log_dir == "outputs/eval_logs"
    assert cfg.rag.evaluation.ks == [1, 3, 5]


def test_docling_parser_multipage_pdf_mock_and_nfc(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    fake_pdf = tmp_path / "quy_che_mau.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 mock")

    class FakeDoclingConverter:
        def convert_to_pages(self, path: Path) -> list[tuple[int, str]]:
            p1 = unicodedata.normalize(
                "NFD",
                "# QUY CHẾ MẪU\n\n## Chương I: CHUNG\n\n### Điều 1. Phạm vi\n\n"
                "Khoản 1. Áp dụng chung.",
            )
            p2 = unicodedata.normalize(
                "NFD",
                "## Chương II: ĐIỂM\n\n### Điều 2. Bảng điểm\n\n"
                "| Thang 10 | Chữ |\n| :--- | :---: |\n| 8,5 - 10 | A |\n| 7,0 - 8,4 | B |",
            )
            return [(1, p1), (2, p2)]

    parser = DoclingDocumentParser(cfg.rag.docling, converter=FakeDoclingConverter())
    parsed = parser.parse_file(fake_pdf)

    assert parsed.parser_backend == "docling"
    assert is_nfc(parsed.markdown_content)
    assert len(parsed.pages) == 2
    assert parsed.pages[0].has_table is False
    assert parsed.pages[1].has_table is True
    assert parsed.has_tables is True

    with SQLiteParentDocstore(tmp_path / "docstore.db") as docstore:
        chunker = ParentChildChunker(cfg.rag.chunking, docstore=docstore)
        chunked = chunker.chunk(parsed)
        assert docstore.count() == len(chunked.parents)

        table_children = [c for c in chunked.children if c.has_table]
        assert len(table_children) >= 1
        assert all(c.page_no == 2 for c in table_children)
        assert all("Chương II > Điều 2" in c.hierarchy_path for c in table_children)


def test_real_docling_fails_fast_when_uninstalled(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    fake_pdf = tmp_path / "sample.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4")
    try:
        import docling  # noqa: F401
    except ImportError:
        converter = RealDoclingConverter(cfg.rag.docling)
        with pytest.raises(RuntimeError, match="docling"):
            converter.convert_to_pages(fake_pdf)


def test_table_never_split_across_parents_and_children_preserve_offsets_and_headers(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # Tạo bảng Markdown lớn (> parent_chunk_size=300) để chứng minh Parent KHÔNG bao giờ cắt bảng
    rows = "\n".join(
        f"| Mục {i:02d} | Học bổng bậc {i:02d} | {100 + i}% học phí | Không nợ môn |"
        for i in range(1, 15)
    )
    doc_md = (
        "# QUY CHẾ HỌC BỔNG\n\n"
        "## Chương I: MỨC HƯỞNG\n\n"
        "### Điều 1. Bảng mức hưởng chi tiết\n\n"
        "Khoản 1. Áp dụng theo Bảng 1 dưới đây.\n\n"
        "**Bảng 1: Bảng mức hưởng theo bậc**\n\n"
        "| Mã | Loại | Mức hưởng | Điều kiện |\n"
        "| :--- | :--- | :---: | :--- |\n"
        f"{rows}\n"
    )
    parser = DoclingDocumentParser(cfg.rag.docling)
    parsed = parser.parse_markdown_text(doc_md, doc_id="bang_lon")

    tight_cfg = Combo1ChunkingConfig(
        preserve_markdown_tables=True,
        repeat_table_header_on_split=True,
        detect_vietnamese_hierarchy=True,
        parent_chunk_size=300,
        parent_chunk_overlap=50,
        child_chunk_size=260,
        child_chunk_overlap=40,
        docstore_sqlite_path=str(tmp_path / "docstore.db"),
    )

    with SQLiteParentDocstore(tmp_path / "docstore.db") as docstore:
        chunker = ParentChildChunker(tight_cfg, docstore=docstore)
        chunked = chunker.chunk(parsed)

        table_spans = extract_markdown_table_spans(parsed.markdown_content)
        assert len(table_spans) == 1
        t_start, t_end = table_spans[0]
        assert (t_end - t_start) > tight_cfg.parent_chunk_size

        # Toàn bộ bảng phải nằm nguyên vẹn trong đúng 1 Parent Chunk
        covering_parents = [
            p for p in chunked.parents if p.start_char <= t_start and t_end <= p.end_char
        ]
        assert len(covering_parents) == 1
        table_parent = covering_parents[0]
        assert table_parent.has_table is True
        assert parsed.markdown_content[table_parent.start_char : table_parent.end_char] == (
            table_parent.text
        )

        # Các Child Chunk chia từ bảng phải lặp header, không cắt ngang hàng và khớp offset cha
        table_children = [
            c for c in chunked.children if c.parent_id == table_parent.parent_id and c.has_table
        ]
        assert len(table_children) >= 2
        for tc in table_children:
            assert table_parent.start_char + tc.char_offset_in_parent == tc.start_char
            assert tc.hierarchy_path == "Chương I > Điều 1 > Khoản 1"
            assert tc.page_no == 1
            pipe_lines = [ln.strip() for ln in tc.text.splitlines() if ln.strip().startswith("|")]
            assert len(pipe_lines) >= 3
            assert pipe_lines[0] == "| Mã | Loại | Mức hưởng | Điều kiện |"
            assert pipe_lines[1] == "| :--- | :--- | :---: | :--- |"
            assert all(row.startswith("|") and row.endswith("|") for row in pipe_lines)


def test_sqlite_parent_docstore_persistence_and_order(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    reg_path = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
    parsed = DoclingDocumentParser(cfg.rag.docling).parse_file(reg_path)
    db_file = tmp_path / "docstore.db"

    with SQLiteParentDocstore(db_file) as store:
        chunked = ParentChildChunker(cfg.rag.chunking, docstore=store).chunk(parsed)
        ids = [p.parent_id for p in chunked.parents]
        assert len(ids) >= 6

    # Mở kết nối SQLite mới hoàn toàn để kiểm chứng tính bền vững
    with SQLiteParentDocstore(db_file) as reloaded:
        assert reloaded.count() == len(ids)
        requested = [ids[-1], ids[0], ids[-1], ids[2]]
        fetched = reloaded.get_parents(requested)
        assert [p.parent_id for p in fetched] == [ids[-1], ids[0], ids[2]]
        assert len(reloaded.list_by_doc(parsed.doc_id)) == len(ids)
        assert reloaded.delete_doc(parsed.doc_id) == len(ids)
        assert reloaded.count() == 0

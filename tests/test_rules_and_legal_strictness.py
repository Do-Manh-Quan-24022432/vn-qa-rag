"""Kiểm thử tự động thực thi bộ luật AGENTS.md / .agents/rules/ và pháp luật Việt Nam 7 tầng."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

from src.config import load_config
from src.ingestion.docling_parser import DoclingDocumentParser
from src.ingestion.hf_datasets import (
    extract_vietnamese_legal_refs,
    parse_vlsp_legal_corpus_row,
    parse_vlsp_qa_row,
    vlsp_samples_to_retrieval_cases,
)
from src.ingestion.parent_child_chunker import ParentChildChunker
from src.ingestion.parser import Document, parse_document
from src.ingestion.text_norm import is_nfc

_SNAKE_CASE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SECRET_LITERAL_RE = re.compile(
    r"^(?:gsk_[A-Za-z0-9]{16,}|sk-(?:proj-)?[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,})$"
)
_FORBIDDEN_MODEL_LITERALS = {
    "vinai/phobert-base-v2",
    "BAAI/bge-m3",
    "BAAI/bge-reranker-v2-m3",
    "Qwen/Qwen2.5-7B-Instruct",
}


def _collect_docstring_nodes(tree: ast.AST) -> set[int]:
    doc_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            doc_nodes.add(id(node.body[0].value))
    return doc_nodes


def _has_utf8_keyword(call: ast.Call) -> bool:
    for kw in call.keywords:
        if (
            kw.arg == "encoding"
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
            and kw.value.value.lower().replace("_", "-") == "utf-8"
        ):
            return True
    return False


def _is_binary_open_call(call: ast.Call) -> bool:
    if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant):
        mode = str(call.args[1].value)
        if "b" in mode:
            return True
    for kw in call.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and "b" in str(kw.value.value):
            return True
    return False


def test_antigravity_rules_frontmatter_budget_and_nfc_compliance(project_root: Path) -> None:
    agents_md = project_root / "AGENTS.md"
    assert agents_md.is_file(), "Thiếu tệp luật lõi AGENTS.md ở thư mục gốc"
    raw_agents = agents_md.read_bytes()
    assert len(raw_agents) < 12 * 1024, f"AGENTS.md vượt ngưỡng 12KB ({len(raw_agents)} bytes)"
    agents_text = raw_agents.decode("utf-8")
    assert is_nfc(agents_text), "AGENTS.md phải ở chuẩn Unicode NFC"

    rules_dir = project_root / ".agents" / "rules"
    assert rules_dir.is_dir(), "Thiếu thư mục .agents/rules/"

    # Bắt buộc nằm phẳng trực tiếp trong .agents/rules/ (KHÔNG có thư mục con)
    subdirs = [p for p in rules_dir.iterdir() if p.is_dir()]
    assert subdirs == [], f".agents/rules/ không được chứa thư mục con: {subdirs}"

    expected_rules = {
        "vietnamese-nlp.md",
        "rag-architecture.md",
        "testing-and-eval.md",
        "colab-and-deployment.md",
    }
    actual_rules = {p.name for p in rules_dir.glob("*.md")}
    assert expected_rules.issubset(actual_rules)

    for rule_name in sorted(actual_rules):
        assert rule_name in agents_text, f"AGENTS.md chưa liên kết tới .agents/rules/{rule_name}"
        rule_path = rules_dir / rule_name
        raw_bytes = rule_path.read_bytes()
        assert len(raw_bytes) < 24_000, f"{rule_name} vượt trần 24KB của Antigravity"
        text = raw_bytes.decode("utf-8")
        assert is_nfc(text), f"{rule_name} chưa chuẩn hóa Unicode NFC"
        assert text.startswith("---\n") or text.startswith("---\r\n"), (
            f"{rule_name} thiếu YAML frontmatter mở đầu"
        )

        parts = re.split(r"^---\r?\n", text, maxsplit=2, flags=re.MULTILINE)
        assert len(parts) >= 3, f"{rule_name} thiếu dấu đóng YAML frontmatter ---"
        frontmatter = yaml.safe_load(parts[1])
        assert isinstance(frontmatter, dict), f"Frontmatter của {rule_name} không phải mapping"

        for key in frontmatter:
            assert _SNAKE_CASE_KEY_RE.match(str(key)), (
                f"Khóa frontmatter '{key}' trong {rule_name} không chuẩn snake_case"
            )

        trigger = frontmatter.get("trigger")
        assert trigger in {"always_on", "glob", "model_decision"}, (
            f"trigger='{trigger}' trong {rule_name} không hợp lệ"
        )
        desc = frontmatter.get("description")
        assert isinstance(desc, str) and len(desc.strip()) >= 20

        if trigger == "glob":
            globs = frontmatter.get("globs")
            assert isinstance(globs, str) and len(globs.strip()) > 0


def test_ast_codebase_enforces_utf8_no_hardcoded_models_or_secrets_and_no_unsafe_calls(
    project_root: Path,
) -> None:
    py_files = sorted((project_root / "src").rglob("*.py")) + sorted(
        (project_root / "app").rglob("*.py")
    )
    assert len(py_files) >= 25

    violations: list[str] = []
    for py_path in py_files:
        rel = py_path.relative_to(project_root).as_posix()
        source = py_path.read_text(encoding="utf-8")
        if not is_nfc(source):
            violations.append(f"{rel}: mã nguồn chứa ký tự chưa chuẩn hóa NFC")

        tree = ast.parse(source, filename=rel)
        doc_nodes = _collect_docstring_nodes(tree)

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_nodes
            ):
                val = node.value.strip()
                if val in _FORBIDDEN_MODEL_LITERALS:
                    violations.append(f"{rel}:{node.lineno}: hardcode tên mô hình '{val}'")
                if _SECRET_LITERAL_RE.match(val):
                    violations.append(f"{rel}:{node.lineno}: nghi ngờ chứa khóa bí mật hardcode")

            if isinstance(node, ast.Call):
                # Cấm eval / exec / os.system
                if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                    violations.append(f"{rel}:{node.lineno}: cấm dùng {node.func.id}()")
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                    and node.func.attr == "system"
                ):
                    violations.append(f"{rel}:{node.lineno}: cấm dùng os.system()")

                # Bắt buộc encoding="utf-8" cho read_text / write_text / open (text mode)
                if isinstance(node.func, ast.Attribute) and node.func.attr in {
                    "read_text",
                    "write_text",
                }:
                    if not _has_utf8_keyword(node):
                        violations.append(
                            f"{rel}:{node.lineno}: {node.func.attr}() thiếu encoding='utf-8'"
                        )
                elif (isinstance(node.func, ast.Name) and node.func.id == "open") or (
                    isinstance(node.func, ast.Attribute) and node.func.attr == "open"
                ):
                    # Bỏ qua webbrowser.open hoặc Image.open không phải I/O tệp văn bản
                    if (
                        isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id in {"webbrowser", "Image"}
                    ):
                        continue
                    if not _is_binary_open_call(node) and not _has_utf8_keyword(node):
                        violations.append(f"{rel}:{node.lineno}: open() thiếu encoding='utf-8'")

    assert violations == [], "Phát hiện vi phạm luật mã nguồn:\n" + "\n".join(violations)


def test_dockerignore_and_github_actions_ci_enforce_four_hard_gates(project_root: Path) -> None:
    dockerignore = project_root / ".dockerignore"
    assert dockerignore.is_file(), "Thiếu .dockerignore"
    di_lines = {
        line.strip().rstrip("/")
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for must_ignore in (
        ".git",
        ".venv",
        ".env",
        "data/raw",
        "data/processed",
        "checkpoints",
        "outputs",
        "notebooks",
        "tests",
    ):
        assert must_ignore in di_lines, f".dockerignore chưa loại trừ '{must_ignore}'"
    for must_keep in ("src", "app", "configs", "data/tiny", "README.md", "pyproject.toml"):
        assert must_keep not in di_lines, f".dockerignore không được loại trừ '{must_keep}'"

    ci_file = project_root / ".github" / "workflows" / "ci.yml"
    assert ci_file.is_file(), "Thiếu pipeline CI .github/workflows/ci.yml"
    ci_raw = ci_file.read_text(encoding="utf-8")
    ci_yaml = yaml.safe_load(ci_raw)
    assert isinstance(ci_yaml, dict) and "jobs" in ci_yaml

    on_block = ci_yaml.get("on") or ci_yaml.get(True)
    assert isinstance(on_block, dict)
    assert "push" in on_block and "pull_request" in on_block

    steps = ci_yaml["jobs"]["quality-gate"]["steps"]
    run_cmds = "\n".join(str(s.get("run", "")) for s in steps if isinstance(s, dict))
    assert "uv sync --frozen" in run_cmds
    assert "uv run ruff check ." in run_cmds
    assert "uv run ruff format --check ." in run_cmds
    assert "uv run pytest -v" in run_cmds
    assert "bash scripts/smoke_test.sh --mode testclient" in run_cmds


def test_seven_level_vietnamese_legal_hierarchy_and_statutory_doc_identity_extraction(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    statute_md = (
        "# LUẬT BẢO HIỂM XÃ HỘI SỬA ĐỔI (61/2024/QH15)\n\n"
        "Phần thứ nhất: QUY ĐỊNH CHUNG\n\n"
        "Chương I: PHẠM VI VÀ ĐỐI TƯỢNG ÁP DỤNG\n\n"
        "Mục 1. PHẠM VI ĐIỀU CHỈNH\n\n"
        "Tiểu mục 2: ĐỐI TƯỢNG ĐẶC THÙ\n\n"
        "Điều 64a. Điều kiện hưởng lương hưu linh hoạt\n"
        "1. Người lao động được hưởng lương hưu khi đáp ứng đủ các điều kiện sau đây:\n"
        "a) Đủ tuổi nghỉ hưu theo quy định tại Bộ luật Lao động;\n"
        "đ) Có thời gian đóng bảo hiểm xã hội bắt buộc từ đủ 15 năm trở lên.\n"
        "2. Phần lớn trường hợp suy giảm khả năng lao động được xét theo Mục đích bảo vệ an sinh. "
        "Điều kiện hồ sơ thực hiện theo quy định của Chính phủ. "
        "1945. Mốc lịch sử không phải khoản pháp lý.\n\n"
        "Mục 2. THỦ TỤC HỒ SƠ\n\n"
        "Điều 65. Thời hạn giải quyết\n"
        "1. Cơ quan bảo hiểm giải quyết trong 20 ngày làm việc.\n\n"
        "Phụ lục I: BIỂU MỨC ĐÓNG BẢO HIỂM TỰ NGUYỆN\n\n"
        "| Nhóm đối tượng | Mức hỗ trợ ngân sách |\n"
        "| :--- | :---: |\n"
        "| Hộ nghèo | 30% |\n"
        "| Hộ cận nghèo | 25% |\n"
    )

    # 1. Kiểm chứng parser 7 tầng + đánh số pháp quy `1.`, `a)`, `đ)` + chống bắt nhầm văn xuôi
    doc = Document(doc_id="luat_bhxh_2024", title="Luật BHXH", content=statute_md)
    blocks = parse_document(doc, cfg.retrieval.ingestion)

    paths = [b.metadata.section_path for b in blocks if b.block_type != "heading"]
    assert "Phần thứ nhất > Chương I > Mục 1 > Tiểu mục 2 > Điều 64a > Khoản 1" in paths
    assert "Phần thứ nhất > Chương I > Mục 1 > Tiểu mục 2 > Điều 64a > Khoản 1 > Điểm a" in paths
    assert "Phần thứ nhất > Chương I > Mục 1 > Tiểu mục 2 > Điều 64a > Khoản 1 > Điểm đ" in paths
    assert "Phần thứ nhất > Chương I > Mục 1 > Tiểu mục 2 > Điều 64a > Khoản 2" in paths
    # Sang Mục 2 phải tự reset Tiểu mục 2 về None
    assert "Phần thứ nhất > Chương I > Mục 2 > Điều 65 > Khoản 1" in paths
    # Sang Phụ lục I phải reset Phần/Chương/Mục/Điều cũ và giữ nguyên bảng
    table_blocks = [b for b in blocks if b.block_type == "table"]
    assert len(table_blocks) == 1
    assert table_blocks[0].metadata.section_path == "Phụ lục I"

    # 2. Kiểm chứng ParentChildChunker Combo 1 giữ khớp 100% tọa độ ký tự trên toàn văn 7 tầng
    docling_parser = DoclingDocumentParser(cfg.rag.docling)
    parsed_doc = docling_parser.parse_markdown_text(statute_md, doc_id="luat_bhxh_2024")
    chunker = ParentChildChunker(cfg.rag.chunking)
    chunked = chunker.chunk(parsed_doc, persist_parents=False)

    for parent in chunked.parents:
        assert parsed_doc.markdown_content[parent.start_char : parent.end_char] == parent.text
    for child in chunked.children:
        if not child.has_table:
            assert parsed_doc.markdown_content[child.start_char : child.end_char] == child.text
    assert any("Điểm đ" in c.hierarchy_path for c in chunked.children)
    assert any(p.hierarchy_path == "Phụ lục I" and p.has_table for p in chunked.parents)

    # 3. Kiểm chứng VLSP 2025 Legal Corpus row có đủ phần/chương/mục/tiểu mục/điều
    vlsp_doc = parse_vlsp_legal_corpus_row(
        {
            "metadata": {"Id": 99, "DocIdentity": "01/VBHN-VPQH", "DocName": "Văn bản hợp nhất"},
            "chunks": [
                {
                    "phần": "Phần I",
                    "chương": "Chương II",
                    "mục": "Mục 3",
                    "tiểu mục": "Tiểu mục 1",
                    "điều": "Điều 12a",
                    "nội dung": "1. Quy định chi tiết.\na) Áp dụng từ ngày ký.",
                }
            ],
        },
        parser=docling_parser,
        repo_id=cfg.base.datasets.legal_corpus.hf_repo_id,
    )
    assert vlsp_doc is not None
    assert vlsp_doc.doc_id == "vlsp_01_VBHN-VPQH"
    vlsp_chunked = chunker.chunk(vlsp_doc, persist_parents=False)
    assert any(
        "Phần I > Chương II > Mục 3 > Tiểu mục 1 > Điều 12a > Khoản 1 > Điểm a" in c.hierarchy_path
        for c in vlsp_chunked.children
    )

    # 4. Kiểm chứng nhận diện toàn bộ họ số hiệu văn bản pháp luật Việt Nam (và loại trừ ngày tháng)
    legal_cite_text = (
        "Căn cứ Luật 61/2024/QH15, Nghị định 15/2024/NĐ-CP, Thông tư 01/2025/TT-BGDĐT, "
        "Thông tư liên tịch 02/2024/TTLT-BCA-BQP, Nghị quyết 45/2024/NQ-UBTVQH15, "
        "Văn bản hợp nhất 01/VBHN-VPQH, Quyết định 1234/QĐ-TTg, Quyết định 108/QĐ-ĐHCN "
        "và Chỉ thị 15/CT-TTg ban hành ngày 15/08/2025 (tỷ lệ 10/2024/100) tại Điều 64a."
    )
    refs = extract_vietnamese_legal_refs(legal_cite_text)
    for expected_code in (
        "61/2024/QH15",
        "15/2024/NĐ-CP",
        "01/2025/TT-BGDĐT",
        "02/2024/TTLT-BCA-BQP",
        "45/2024/NQ-UBTVQH15",
        "01/VBHN-VPQH",
        "1234/QĐ-TTg",
        "108/QĐ-ĐHCN",
        "15/CT-TTg",
        "Điều 64a",
    ):
        assert expected_code in refs, f"Bỏ sót số hiệu pháp luật hợp lệ: {expected_code}"
    assert "15/08/2025" not in refs
    assert "10/2024/100" not in refs

    # Nhãn tổ hợp cho Quyết định Thủ tướng QĐ-TTg + Điều
    qd_sample = parse_vlsp_qa_row(
        {
            "question": "Điều 3 Quyết định 1234/QĐ-TTg quy định mức hỗ trợ ra sao?",
            "answer": "Theo Điều 3 Quyết định 1234/QĐ-TTg, hỗ trợ 100% kinh phí đào tạo.",
        },
        index=7,
    )
    assert qd_sample is not None
    qd_cases = vlsp_samples_to_retrieval_cases([qd_sample])
    assert qd_cases[0].relevant_targets == ["1234/QĐ-TTg::Điều 3"]

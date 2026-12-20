"""Unit tests kiểm chứng tính toàn vẹn của bộ dữ liệu giả lập data/tiny/."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.config import load_config
from src.evaluation.metrics import evaluate_viquad2, load_viquad2_ground_truths
from src.ingestion.text_utils import is_nfc


def test_tiny_viquad_dataset_integrity_and_oracle_score(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    tiny_viquad = cfg.resolve_path(cfg.base.paths.tiny_viquad_path)

    ground_truths = load_viquad2_ground_truths(
        tiny_viquad,
        validate_offsets=True,
        require_nfc=True,
    )

    assert len(ground_truths) == 10
    has_ans = [gt for gt in ground_truths if not gt.is_impossible]
    no_ans = [gt for gt in ground_truths if gt.is_impossible]
    assert len(has_ans) == 6
    assert len(no_ans) == 4

    oracle_preds = {gt.id: ("" if gt.is_impossible else gt.answers[0]) for gt in ground_truths}
    result = evaluate_viquad2(
        ground_truths,
        oracle_preds,
        strip_punctuation=cfg.base.nlp.strip_punctuation_for_eval,
    )
    assert result.overall.exact == 1.0
    assert result.overall.f1 == 1.0
    assert result.has_ans.exact == 1.0
    assert result.no_ans.exact == 1.0


def test_load_viquad2_detects_corrupted_offset(tmp_path: Path) -> None:
    bad_payload = {
        "version": "corrupted",
        "data": [
            {
                "title": "Lỗi offset",
                "paragraphs": [
                    {
                        "context": "Thời gian đào tạo cử nhân là 4 năm học.",
                        "qas": [
                            {
                                "id": "bad-01",
                                "question": "Thời gian đào tạo là bao lâu?",
                                "answers": [{"text": "4 năm học", "answer_start": 0}],
                                "is_impossible": False,
                            }
                        ],
                    }
                ],
            }
        ],
    }
    bad_file = tmp_path / "bad_viquad.json"
    bad_file.write_text(json.dumps(bad_payload, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="Lệch offset"):
        load_viquad2_ground_truths(bad_file, validate_offsets=True, require_nfc=True)


def test_tiny_regulation_markdown_structure_and_tables(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    reg_path = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
    content = reg_path.read_text(encoding="utf-8")

    assert is_nfc(content)
    for marker in ("Chương I", "Chương II", "Chương III", "Điều 1", "Điều 5", "Điều 6", "Khoản 1"):
        assert marker in content

    # Kiểm tra có đúng 2 bảng Markdown hoàn chỉnh và nhất quán số cột trên mỗi dòng bảng
    table_blocks: list[list[str]] = []
    current_block: list[str] = []
    for line in content.splitlines():
        if line.strip().startswith("|") and line.strip().endswith("|"):
            current_block.append(line.strip())
        elif current_block:
            table_blocks.append(current_block)
            current_block = []
    if current_block:
        table_blocks.append(current_block)

    assert len(table_blocks) == 2
    separator_pattern = re.compile(r"^\|[\s:|-]+\|$")
    for block in table_blocks:
        assert len(block) >= 3
        assert separator_pattern.match(block[1])
        expected_cols = block[0].count("|") - 1
        for row in block:
            assert row.count("|") - 1 == expected_cols

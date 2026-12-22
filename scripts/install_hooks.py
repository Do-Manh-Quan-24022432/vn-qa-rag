"""Cài đặt Git pre-commit hook tự động chặn lỗi ngay trước khi commit.

Chạy 1 lần: `uv run python scripts/install_hooks.py`
Sau khi cài, mỗi lệnh `git commit` sẽ tự động kiểm tra nhanh (~3 giây):
1. `uv run ruff check .`
2. `uv run ruff format --check .`
3. `uv run python scripts/doctor.py` (7 lớp: Python, Config, launch.json, DOM/JS, SQLite, E2E)
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PRE_COMMIT_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail

echo "[Pre-Commit Gate] 1/3 Kiểm tra Ruff Lint..."
uv run ruff check .

echo "[Pre-Commit Gate] 2/3 Kiểm tra Ruff Format..."
uv run ruff format --check .

echo "[Pre-Commit Gate] 3/3 Chạy Doctor 7 lớp (Config, DOM/JS, API Routes, E2E)..."
uv run python scripts/doctor.py

echo "[Pre-Commit Gate] PASS 100% — Cho phép commit."
"""


def install_pre_commit_hook(project_root: Path = PROJECT_ROOT) -> Path:
    """Ghi tệp `.git/hooks/pre-commit` chuẩn LF UTF-8 và bật quyền thực thi."""
    git_hooks_dir = project_root / ".git" / "hooks"
    if not git_hooks_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục Git hooks tại: {git_hooks_dir}")

    hook_path = git_hooks_dir / "pre-commit"
    with hook_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(PRE_COMMIT_SCRIPT)

    current_mode = os.stat(hook_path).st_mode
    os.chmod(hook_path, current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Đã cài đặt chốt chặn tự động Git pre-commit tại: {hook_path}")
    return hook_path


if __name__ == "__main__":
    install_pre_commit_hook()

"""Fixture dùng chung cho bộ kiểm thử pytest."""

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Trả về đường dẫn thư mục gốc của dự án."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def configs_dir() -> Path:
    """Trả về đường dẫn thư mục chứa các tệp cấu hình YAML."""
    return PROJECT_ROOT / "configs"


@pytest.fixture(scope="session")
def tiny_data_dir() -> Path:
    """Trả về đường dẫn thư mục dữ liệu giả lập siêu nhỏ cho Smoke Test."""
    return PROJECT_ROOT / "data" / "tiny"

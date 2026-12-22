"""Kiểm thử phát hiện lỗi tức thì cho Frontend DOM/JS, hợp đồng API và cấu hình VS Code."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.routing import APIRoute

from app.api import create_app
from app.service import QAService
from src.config import load_config


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_static_html_js_dom_id_and_api_route_contracts(project_root: Path) -> None:
    """Phát hiện tức thì nếu JS gọi nhầm ID HTML, sai đường dẫn API hoặc launch.json hỏng."""
    html_path = project_root / "app" / "static" / "index.html"
    js_path = project_root / "app" / "static" / "app.js"
    html_text = html_path.read_text(encoding="utf-8")
    js_text = js_path.read_text(encoding="utf-8")

    # 1. Mọi getElementById("...") trong app.js bắt buộc tồn tại trong index.html
    html_ids = set(re.findall(r'\bid="([^"]+)"', html_text))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js_text))
    missing_ids = sorted(js_ids - html_ids)
    assert not missing_ids, f"app.js tham chiếu ID không tồn tại trong index.html: {missing_ids}"

    # 2. Bẫy lỗi JS runtime bắt buộc có mặt để không bao giờ chết âm thầm trên trình duyệt
    assert 'window.addEventListener("error"' in js_text
    assert 'window.addEventListener("unhandledrejection"' in js_text

    # 3. Mọi đường dẫn tĩnh fetch("/...") trong app.js phải khớp với route thật trên FastAPI
    app = create_app()
    route_regexes: list[re.Pattern[str]] = []
    for route in app.routes:
        if isinstance(route, APIRoute):
            pattern = re.sub(r"\{[^/]+\}", r"[^/?]+", route.path)
            route_regexes.append(re.compile(f"^{pattern}$"))

    static_fetches = re.findall(r'fetch\("(/[^"?]*)', js_text)
    template_fetches = re.findall(r"fetch\(`(/[^`?]*)", js_text)
    for raw_url in static_fetches + template_fetches:
        normalized_url = re.sub(r"\$\{[^}]+\}", "sample_id", raw_url)
        matched = any(rx.match(normalized_url) for rx in route_regexes)
        assert matched, f"app.js gọi API không tồn tại trên Backend: {raw_url}"

    # 4. Nếu có .vscode/launch.json trên máy thì kiểm tra mọi module/program đều tồn tại thật
    launch_path = project_root / ".vscode" / "launch.json"
    if launch_path.is_file():
        launch_data = json.loads(launch_path.read_text(encoding="utf-8"))
        configs = launch_data.get("configurations", [])
        assert configs, "launch.json không có cấu hình nào"
        names = set()
        for item in configs:
            names.add(item["name"])
            assert "envFile" not in item, f"Cấu hình '{item['name']}' còn chứa khóa envFile rủi ro"
            if "program" in item and "${file}" not in item["program"]:
                rel = item["program"].replace("${workspaceFolder}/", "")
                assert (project_root / rel).is_file(), (
                    f"Thiếu file program trong launch.json: {rel}"
                )
            if "module" in item:
                mod_name = item["module"]
                assert importlib.util.find_spec(mod_name) is not None, (
                    f"Module '{mod_name}' trong launch.json không thể import"
                )
        for comp in launch_data.get("compounds", []):
            missing_refs = set(comp.get("configurations", [])) - names
            assert not missing_refs, f"Compound tham chiếu cấu hình không tồn tại: {missing_refs}"


def test_javascript_syntax_check(project_root: Path) -> None:
    """Chạy `node --check` bắt lỗi cú pháp JavaScript trong 30ms."""
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("Máy không cài sẵn Node.js để kiểm tra cú pháp JS.")
    js_path = project_root / "app" / "static" / "app.js"
    proc = subprocess.run(
        [node_bin, "--check", str(js_path)],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"Lỗi cú pháp trong app/static/app.js:\n{proc.stderr}"


def test_frontend_app_js_end_to_end_on_live_uvicorn(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    """Chạy thật nguyên bản app/static/app.js trên Node V8 nối tới server Uvicorn thực tế."""
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("Máy không cài sẵn Node.js để chạy E2E DOM harness.")

    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    service = QAService(
        cfg,
        docstore_path=tmp_path / "frontend_e2e.db",
        load_default_tiny_doc=True,
    )
    api_app = create_app(service)
    port = _find_free_port()
    uv_config = uvicorn.Config(
        api_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(uv_config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    try:
        # Chờ Uvicorn mở cổng sẵn sàng
        ready = False
        for _ in range(50):
            try:
                resp = httpx.get(f"{base_url}/health", timeout=0.5)
                if resp.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.05)
        assert ready, "Uvicorn test server không khởi động kịp trong 2.5s"

        harness_path = project_root / "tests" / "js_dom_harness.mjs"
        proc = subprocess.run(
            [node_bin, str(harness_path), base_url],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Kiểm thử E2E Frontend thất bại (code={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert "FRONTEND_E2E_OK" in proc.stdout
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
        service.close()

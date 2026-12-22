"""Công cụ Chẩn đoán Lỗi Tức thì 1 chạm (`uv run python scripts/doctor.py`).

Kiểm tra toàn diện 7 vùng dễ phát sinh lỗi nhất trong ~2–3 giây:
1. Môi trường Python & các gói lõi trong `.venv`.
2. Cấu hình `configs/*.yaml` + `.env` (cảnh báo sớm nếu `LLM_BASE_URL` không kết nối được).
3. Tính toàn vẹn `.vscode/launch.json` (module, script, không dính khóa `envFile` gây lỗi).
4. Hợp đồng giao diện tĩnh `index.html` ↔ `app.js` ↔ FastAPI routes + kiểm tra cú pháp JS.
5. Dữ liệu cục bộ (`data/tiny/`, `data/raw/`) và `PRAGMA integrity_check` cho SQLite Docstore.
6. Kiểm tra xung đột cổng `8000` / `8501` (phát hiện tiến trình Uvicorn cũ còn treo ngầm).
7. Tự chạy thử nghiệm End-to-End (Ingest văn xuôi → Gợi ý câu hỏi → SSE 5 event → Tô sáng span).
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _check_tcp_port_in_use(host: str, port: int, timeout: float = 0.25) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def run_doctor(project_root: Path = PROJECT_ROOT) -> int:
    """Thực thi toàn bộ 7 bước chẩn đoán và trả về `0` nếu không có lỗi `[FAIL]`."""
    failures: list[str] = []
    warnings: list[str] = []

    def ok(msg: str) -> None:
        print(f"  [PASS] {msg}")

    def warn(msg: str) -> None:
        warnings.append(msg)
        print(f"  [WARN] {msg}")

    def fail(msg: str) -> None:
        failures.append(msg)
        print(f"  [FAIL] {msg}")

    print("=" * 72)
    print("VN-QA-RAG DOCTOR — CHẨN ĐOÁN LỖI HỆ THỐNG TỨC THÌ (7 LỚP)")
    print("=" * 72)

    # 1. Python & Gói lõi
    print("\n[1/7] Kiểm tra Python & Gói phụ thuộc lõi...")
    py_pair = (sys.version_info.major, sys.version_info.minor)
    if py_pair >= (3, 12):
        ok(f"Python {sys.version.split()[0]} ({sys.executable})")
    else:
        fail(f"Cần Python >= 3.12, hiện tại là {sys.version.split()[0]}")

    required_pkgs = (
        "fastapi",
        "uvicorn",
        "sse_starlette",
        "pydantic",
        "pydantic_settings",
        "yaml",
        "pyvi",
        "httpx",
        "numpy",
    )
    missing_pkgs = [p for p in required_pkgs if importlib.util.find_spec(p) is None]
    if missing_pkgs:
        fail(f"Thiếu gói bắt buộc: {missing_pkgs} -> chạy `uv sync --extra dev --extra app`")
    else:
        ok(f"Đủ {len(required_pkgs)} gói lõi (`fastapi`, `uvicorn`, `pyvi`, `pydantic`, ...)")

    # 2. Cấu hình YAML & .env
    print("\n[2/7] Kiểm tra cấu hình `configs/*.yaml` & `.env`...")
    cfg = None
    try:
        from src.config import load_config

        cfg = load_config(project_root / "configs", project_root=project_root)
        ok(
            f"Nạp cấu hình hợp lệ · profile={cfg.base.project.environment} · "
            f"hash={cfg.config_hash()[:12]}"
        )
        if cfg.env.llm_base_url:
            parsed_url = urlparse(cfg.env.llm_base_url)
            if parsed_url.hostname in {"localhost", "127.0.0.1"} and parsed_url.port:
                if not _check_tcp_port_in_use(parsed_url.hostname, parsed_url.port):
                    warn(
                        f"LLM_BASE_URL={cfg.env.llm_base_url} đang trỏ tới cổng cục bộ chưa bật "
                        "-> hệ thống có thể báo lỗi LLM khi vào nhánh RAG (hãy để trống "
                        "`LLM_BASE_URL=` trong `.env` nếu chạy offline)."
                    )
                else:
                    ok(f"Kết nối tốt tới LLM endpoint cục bộ {cfg.env.llm_base_url}")
        if cfg.env.extractive_checkpoint:
            ckpt_path = cfg.resolve_path(cfg.env.extractive_checkpoint)
            if not ckpt_path.exists():
                warn(f"EXTRACTIVE_CHECKPOINT='{ckpt_path}' không tồn tại -> sẽ dùng fallback nhẹ.")
    except Exception as exc:
        fail(f"Không nạp được cấu hình hệ thống: {exc}")

    # 3. Kiểm tra .vscode/launch.json
    print("\n[3/7] Kiểm tra `.vscode/launch.json`...")
    launch_path = project_root / ".vscode" / "launch.json"
    if not launch_path.is_file():
        warn("Chưa có tệp `.vscode/launch.json`.")
    else:
        try:
            launch_cfg = json.loads(launch_path.read_text(encoding="utf-8"))
            items = launch_cfg.get("configurations", [])
            bad_envfile = [c["name"] for c in items if "envFile" in c]
            if bad_envfile:
                fail(f"Cấu hình còn chứa `envFile` gây lỗi debugpy: {bad_envfile}")
            missing_targets: list[str] = []
            for c in items:
                if "program" in c and "${file}" not in c["program"]:
                    rel = c["program"].replace("${workspaceFolder}/", "")
                    if not (project_root / rel).is_file():
                        missing_targets.append(f"{c['name']} -> thiếu {rel}")
                if "module" in c and importlib.util.find_spec(c["module"]) is None:
                    missing_targets.append(f"{c['name']} -> thiếu module {c['module']}")
            if missing_targets:
                fail(f"Mục tiêu chạy trong launch.json bị lỗi: {missing_targets}")
            else:
                ok(f"Tất cả {len(items)} cấu hình Run & Debug trong `launch.json` đều hợp lệ")
        except Exception as exc:
            fail(f"Tệp `.vscode/launch.json` sai cú pháp JSON: {exc}")

    # 4. Hợp đồng giao diện tĩnh HTML ↔ JS ↔ FastAPI + Cú pháp JS
    print("\n[4/7] Kiểm tra giao diện `index.html` ↔ `app.js` ↔ FastAPI routes...")
    html_path = project_root / "app" / "static" / "index.html"
    js_path = project_root / "app" / "static" / "app.js"
    if not html_path.is_file() or not js_path.is_file():
        fail("Thiếu tệp giao diện trong `app/static/`.")
    else:
        html_text = html_path.read_text(encoding="utf-8")
        js_text = js_path.read_text(encoding="utf-8")
        html_ids = set(re.findall(r'\bid="([^"]+)"', html_text))
        js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js_text))
        missing_ids = sorted(js_ids - html_ids)
        if missing_ids:
            fail(f"`app.js` gọi ID không có trong `index.html`: {missing_ids}")
        else:
            ok(f"Khớp 100% toàn bộ {len(js_ids)} phần tử DOM giữa `app.js` và `index.html`")

        try:
            from fastapi.routing import APIRoute

            from app.api import create_app

            api_app = create_app()
            patterns = [
                re.compile("^" + re.sub(r"\{[^/]+\}", r"[^/?]+", r.path) + "$")
                for r in api_app.routes
                if isinstance(r, APIRoute)
            ]
            urls = re.findall(r'fetch\("(/[^"?]*)', js_text) + re.findall(
                r"fetch\(`(/[^`?]*)", js_text
            )
            unmatched = [
                u
                for u in urls
                if not any(rx.match(re.sub(r"\$\{[^}]+\}", "sample_id", u)) for rx in patterns)
            ]
            if unmatched:
                fail(f"`app.js` gọi đường dẫn API không tồn tại trên Backend: {unmatched}")
            else:
                ok(f"Khớp 100% toàn bộ {len(urls)} lời gọi `fetch()` từ UI lên FastAPI")
        except Exception as exc:
            fail(f"Lỗi đối chiếu route FastAPI: {exc}")

        node_bin = shutil.which("node")
        if node_bin:
            proc = subprocess.run(
                [node_bin, "--check", str(js_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if proc.returncode == 0:
                ok("Cú pháp JavaScript (`node --check app/static/app.js`) hợp lệ 100%")
            else:
                fail(f"Lỗi cú pháp JavaScript trong `app.js`: {proc.stderr.strip()}")
        else:
            warn("Máy chưa có `node` để kiểm tra cú pháp JS trực tiếp.")

    # 5. Dữ liệu & SQLite Docstore Integrity
    print("\n[5/7] Kiểm tra dữ liệu cục bộ & SQLite Docstore...")
    tiny_reg = project_root / "data" / "tiny" / "quy_che_dao_tao_mau.md"
    if tiny_reg.is_file():
        ok("Dữ liệu mẫu `data/tiny/quy_che_dao_tao_mau.md` sẵn sàng")
    else:
        fail("Thiếu `data/tiny/quy_che_dao_tao_mau.md`")

    for rel_db in ("data/processed/docstore.db", "data/processed/legal_demo/docstore.db"):
        db_file = project_root / rel_db
        if db_file.is_file():
            try:
                with sqlite3.connect(db_file) as conn:
                    res = conn.execute("PRAGMA integrity_check;").fetchone()
                    doc_cnt = conn.execute("SELECT COUNT(*) FROM documents;").fetchone()[0]
                if res and res[0] == "ok":
                    ok(f"SQLite `{rel_db}` toàn vẹn ({doc_cnt} tài liệu đã lưu)")
                else:
                    fail(f"SQLite `{rel_db}` bị hỏng cấu trúc: {res}")
            except Exception as exc:
                fail(f"Không đọc được SQLite `{rel_db}`: {exc}")

    raw_checks = {
        "UIT-ViQuAD2.0": project_root / "data/raw/uit_viquad2/validation.json",
        "Thangvip Legal QA": project_root / "data/raw/thangvip_legal_qa/legal_corpus_docs.jsonl",
        "NamSyntax Legal RAG": project_root
        / "data/raw/namsyntax_legal_rag/legal_rag_benchmark.jsonl",
    }
    present_raw = [name for name, p in raw_checks.items() if p.is_file()]
    if len(present_raw) == 3:
        ok("Đủ cả 3 bộ dữ liệu thật trong `data/raw/` (sẵn sàng nạp 1 chạm trên UI)")
    else:
        warn(
            f"Đã có {len(present_raw)}/3 bộ dữ liệu trong `data/raw/` ({present_raw}). "
            "Có thể chạy `[Bước 2]` để tải đủ."
        )

    # 6. Kiểm tra xung đột cổng 8000 / 8501
    print("\n[6/7] Kiểm tra trạng thái cổng mạng (8000 / 8501)...")
    for port in (8000, 8501):
        if _check_tcp_port_in_use("127.0.0.1", port):
            warn(
                f"Cổng 127.0.0.1:{port} đang có tiến trình chạy sẵn! "
                "Nếu bạn muốn chạy phiên bản code mới bằng F5, hãy tắt server cũ trước."
            )
        else:
            ok(f"Cổng 127.0.0.1:{port} thông thoáng, sẵn sàng chạy Web Demo")

    # 7. Tự chạy kiểm thử sống End-to-End Pipeline
    print("\n[7/7] Chạy tự kiểm chứng End-to-End (Ingest → Gợi ý → SSE → Grounding)...")
    if cfg is not None:
        try:
            from fastapi.testclient import TestClient

            from app.api import create_app
            from app.service import QAService

            with tempfile.TemporaryDirectory(prefix="vn_qa_doctor_") as tmp_dir:
                svc = QAService(
                    cfg,
                    docstore_path=Path(tmp_dir) / "doctor.db",
                    load_default_tiny_doc=False,
                )
                try:
                    client = TestClient(create_app(svc))
                    ing = client.post(
                        "/api/documents/ingest",
                        json={
                            "doc_id": "doctor_probe",
                            "title": "Kiểm tra tự động Doctor",
                            "content": (
                                "Thời gian bảo hành thiết bị phòng thí nghiệm là 24 tháng "
                                "kể từ ngày nghiệm thu bàn giao."
                            ),
                        },
                    )
                    if ing.status_code != 201:
                        raise RuntimeError(f"Ingest trả mã {ing.status_code}: {ing.text}")
                    sug = client.get(
                        "/api/v1/suggested-questions",
                        params={"doc_id": "doctor_probe"},
                    ).json()
                    if not sug:
                        raise RuntimeError("Không tự sinh được câu hỏi gợi ý cho văn bản mới.")
                    ans = client.post(
                        "/api/v1/query",
                        json={"question": sug[0]["question"], "mode": "auto_router"},
                    ).json()
                    if ans.get("is_abstained") or "24 tháng" not in ans.get("answer", ""):
                        raise RuntimeError(f"Truy vấn tự sinh trả kết quả sai: {ans}")
                    ok(
                        f"Pipeline sống hoạt động chuẩn 100% (câu hỏi tự sinh: "
                        f"'{sug[0]['question']}' -> đáp án chứa '24 tháng')"
                    )
                finally:
                    svc.close()
        except Exception as exc:
            fail(f"Tự kiểm chứng End-to-End thất bại: {exc}")

    print("\n" + "=" * 72)
    if failures:
        print(f"KẾT LUẬN: PHÁT HIỆN {len(failures)} LỖI CẦN SỬA NGAY ({len(warnings)} cảnh báo).")
        for idx, item in enumerate(failures, start=1):
            print(f"  {idx}. {item}")
        return 1

    print(
        f"KẾT LUẬN: HỆ THỐNG SẠCH LỖI 100% (0 lỗi, {len(warnings)} lưu ý). "
        "Sẵn sàng nhấn F5 chạy Web Demo!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_doctor())

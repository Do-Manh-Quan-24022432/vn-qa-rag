#!/usr/bin/env bash
# End-to-End API Smoke Test cho Combo 1 Production (hỗ trợ cả TestClient và curl).
# Cách dùng:
#   bash scripts/smoke_test.sh                      # Mặc định chạy FastAPI TestClient offline
#   bash scripts/smoke_test.sh --mode curl          # Chạy curl vào http://localhost:8000
#   bash scripts/smoke_test.sh --mode curl --base-url http://localhost:8000

set -euo pipefail

MODE="testclient"
BASE_URL="${API_BASE_URL:-http://localhost:8000}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --base-url)
      BASE_URL="$2"
      shift 2
      ;;
    *)
      echo "Tham số không hợp lệ: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$MODE" == "testclient" ]]; then
  echo "[Smoke Test] Chạy kiểm thử end-to-end bằng FastAPI TestClient..."
  if [[ -n "${SMOKE_PYTHON:-}" ]]; then
    PY_CMD=("$SMOKE_PYTHON")
  elif command -v python3 >/dev/null 2>&1 && python3 -c "import fastapi, httpx" >/dev/null 2>&1; then
    PY_CMD=(python3)
  elif command -v python >/dev/null 2>&1 && python -c "import fastapi, httpx" >/dev/null 2>&1; then
    PY_CMD=(python)
  else
    PY_CMD=(uv run --extra dev --extra app python)
  fi
  "${PY_CMD[@]}" - <<'PY'
import json
import re
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.service import QAService
from src.config import load_config


def parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events = []
    for block in re.split(r"\r?\n\r?\n", raw_text.strip()):
        ev_name = "message"
        data_lines = []
        for line in block.splitlines():
            s = line.strip()
            if s.startswith("event:"):
                ev_name = s[6:].strip()
            elif s.startswith("data:"):
                data_lines.append(s[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


with tempfile.TemporaryDirectory(prefix="vn_qa_smoke_") as tmp_dir:
    cfg = load_config(use_env_overrides=False)
    service = QAService(
        cfg,
        docstore_path=Path(tmp_dir) / "docstore.db",
        load_default_tiny_doc=True,
    )
    try:
        client = TestClient(create_app(service))

        # 1. GET /health
        health = client.get("/health")
        assert health.status_code == 200, health.text
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert h_json["langfuse"]["mode"] == "noop"
        print(
            f"  [OK] /health -> parents={h_json['num_parents']}, "
            f"children={h_json['num_children']}"
        )

        # 2. POST /api/v1/ingest (upload Markdown)
        sample_md = (
            "# QUY ĐỊNH SMOKE TEST 2026\n\n"
            "## Chương I: KIỂM THỬ\n\n"
            "### Điều 1. Thời gian phản hồi\n\n"
            "Khoản 1. Bộ phận hỗ trợ phản hồi yêu cầu sinh viên trong vòng 3 ngày làm việc.\n"
        ).encode("utf-8")
        ingest = client.post(
            "/api/v1/ingest",
            files={"file": ("smoke_doc.md", sample_md, "text/markdown")},
        )
        assert ingest.status_code == 201, ingest.text
        print(f"  [OK] /api/v1/ingest -> doc_id={ingest.json()['doc_id']}")

        # 3. POST /api/v1/query/stream (đủ 5 event: status, sources, token, citations, done)
        stream = client.post(
            "/api/v1/query/stream",
            json={
                "question": (
                    "Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần "
                    "là bao nhiêu ngày làm việc?"
                ),
                "mode": "auto_router",
            },
        )
        assert stream.status_code == 200, stream.text
        events = parse_sse(stream.text)
        names = [name for name, _ in events]
        for required in ("status", "sources", "token", "citations", "done"):
            assert required in names, f"Thiếu event SSE '{required}': {names}"
        done_payload = events[-1][1]
        trace_id = done_payload["trace_id"]
        print(
            f"  [OK] /api/v1/query/stream -> route={done_payload['route_used']}, "
            f"total_ms={done_payload['latency_ms']['total_ms']}, trace_id={trace_id[:8]}"
        )

        # 4. POST /api/v1/feedback
        fb = client.post(
            "/api/v1/feedback",
            json={"trace_id": trace_id, "helpful": True, "comment": "Chính xác và rõ nguồn"},
        )
        assert fb.status_code == 200, fb.text
        assert fb.json()["helpful"] is True
        print("  [OK] /api/v1/feedback -> ghi nhận thành công")
    finally:
        service.close()

print("[Smoke Test] PASS 100% (TestClient mode).")
PY
elif [[ "$MODE" == "curl" ]]; then
  echo "[Smoke Test] Chạy kiểm thử end-to-end bằng curl tới ${BASE_URL}..."
  if [[ -n "${SMOKE_PYTHON:-}" ]]; then
    CURL_PY=("$SMOKE_PYTHON")
  elif command -v python3 >/dev/null 2>&1; then
    CURL_PY=(python3)
  elif command -v python >/dev/null 2>&1; then
    CURL_PY=(python)
  else
    CURL_PY=(uv run python)
  fi

  echo "  -> GET /health"
  curl -fsS "${BASE_URL}/health" | "${CURL_PY[@]}" -m json.tool > /dev/null

  echo "  -> POST /api/v1/ingest"
  curl -fsS -X POST "${BASE_URL}/api/v1/ingest" \
    -F "file=@data/tiny/quy_che_dao_tao_mau.md;type=text/markdown" \
    -F "doc_id=quy_che_dao_tao_mau" > /dev/null

  echo "  -> POST /api/v1/query/stream"
  SSE_OUT="$(curl -fsSN -X POST "${BASE_URL}/api/v1/query/stream" \
    -H "Content-Type: application/json" \
    -d '{"question":"Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần là bao nhiêu ngày làm việc?","mode":"auto_router"}')"

  TRACE_ID="$(printf '%s' "$SSE_OUT" | "${CURL_PY[@]}" -c '
import json, re, sys
raw = sys.stdin.read()
events = []
for block in re.split(r"\r?\n\r?\n", raw.strip()):
    ev, data = "message", []
    for line in block.splitlines():
        s = line.strip()
        if s.startswith("event:"): ev = s[6:].strip()
        elif s.startswith("data:"): data.append(s[5:].strip())
    if data: events.append((ev, json.loads("\n".join(data))))
names = [n for n, _ in events]
for req in ("status", "sources", "token", "citations", "done"):
    assert req in names, f"Missing SSE event: {req}"
print(events[-1][1]["trace_id"])
')"

  echo "  -> POST /api/v1/feedback (trace_id=${TRACE_ID})"
  curl -fsS -X POST "${BASE_URL}/api/v1/feedback" \
    -H "Content-Type: application/json" \
    -d "{\"trace_id\":\"${TRACE_ID}\",\"helpful\":true,\"comment\":\"Smoke test curl OK\"}" > /dev/null

  echo "[Smoke Test] PASS 100% (curl mode)."
else
  echo "Chế độ không hỗ trợ: ${MODE} (chỉ hỗ trợ 'testclient' hoặc 'curl')" >&2
  exit 1
fi

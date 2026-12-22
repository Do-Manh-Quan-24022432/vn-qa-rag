"""Integration tests Combo 1 cho FastAPI SSE 5 event, Langfuse, Upload, Feedback & Docker."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi.testclient import TestClient

from app.api import create_app
from app.service import QAService
from app.ui import create_ui_app
from src.config import load_config
from src.extractive.predictor import ExtractivePrediction
from src.observability.tracing import ObservabilityTracer


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in re.split(r"\r?\n\r?\n", raw_body.strip()):
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("event:"):
                event_name = stripped[6:].strip()
            elif stripped.startswith("data:"):
                data_lines.append(stripped[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class _FakeLangfuseSpan:
    def __init__(self, name: str, events_log: list[dict[str, Any]]) -> None:
        self.name = name
        self._log = events_log

    def end(
        self,
        *,
        output: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._log.append({"type": "span_end", "name": self.name, "output": output or {}})


class _FakeLangfuseTrace:
    def __init__(self, trace_id: str, events_log: list[dict[str, Any]]) -> None:
        self.trace_id = trace_id
        self._log = events_log

    def span(
        self,
        *,
        name: str,
        input: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> _FakeLangfuseSpan:
        self._log.append({"type": "span_start", "name": name, "input": input or {}})
        return _FakeLangfuseSpan(name, self._log)

    def update(
        self,
        *,
        output: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._log.append({"type": "trace_update", "id": self.trace_id, "output": output or {}})


class _FakeLangfuseClient:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []

    def trace(
        self,
        *,
        id: str,
        name: str,
        input: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> _FakeLangfuseTrace:
        self.events.append({"type": "trace_start", "id": id, "name": name})
        return _FakeLangfuseTrace(id, self.events)

    def score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None:
        self.scores.append({"trace_id": trace_id, "name": name, "value": value, "comment": comment})


class _FakeDoclingConverter:
    def __init__(self, markdown_pages: list[tuple[int, str]]) -> None:
        self.markdown_pages = markdown_pages
        self.called_paths: list[Path] = []

    def convert_to_pages(self, path: Path) -> list[tuple[int, str]]:
        self.called_paths.append(path)
        return self.markdown_pages


class _AlwaysNoAnswerReader:
    def extract(self, question: str, context: str, *, example_id: str) -> ExtractivePrediction:
        return ExtractivePrediction(
            example_id=example_id,
            answer="",
            is_unanswerable=True,
            confidence=0.95,
            null_score=5.0,
            best_non_null_score=2.0,
            score_diff=3.0,
            char_start=None,
            char_end=None,
        )


def _build_service_and_client(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
    *,
    load_default_tiny_doc: bool = True,
    **service_kwargs: Any,
) -> tuple[QAService, TestClient]:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    service = QAService(
        cfg,
        docstore_path=tmp_path / "docstore.db",
        load_default_tiny_doc=load_default_tiny_doc,
        **service_kwargs,
    )
    return service, TestClient(create_app(service))


def test_langfuse_tracer_noop_and_fake_client(configs_dir: Path, project_root: Path) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    noop_tracer = ObservabilityTracer.from_config(cfg)
    assert noop_tracer.is_langfuse_active is False
    assert noop_tracer.status()["mode"] == "noop"

    trace = noop_tracer.start_trace(input_data={"question": "Thử nghiệm"})
    for span_name in (
        "retrieve",
        "rerank",
        "router",
        "extractive_qa",
        "llm_generate",
        "span_grounding",
    ):
        with trace.span(span_name) as sp:
            sp.update(output={"ok": True})
    trace.finalize(output={"route_used": "rag"})

    assert [s.name for s in trace.spans] == [
        "retrieve",
        "rerank",
        "router",
        "extractive_qa",
        "llm_generate",
        "span_grounding",
    ]
    fb = noop_tracer.record_feedback(trace.trace_id, helpful=True, comment="Tốt")
    assert fb.sent_to_langfuse is False
    assert fb.score == 1.0

    # Chế độ bật Langfuse với fake client
    fake_lf = _FakeLangfuseClient()
    active_tracer = ObservabilityTracer(enabled=True, langfuse_client=fake_lf)
    assert active_tracer.is_langfuse_active is True
    t2 = active_tracer.start_trace(input_data={"question": "Có bật Langfuse"})
    with t2.span("retrieve") as sp:
        sp.update(output={"hits": 5})
    t2.finalize(output={"route_used": "extractive"})
    fb2 = active_tracer.record_feedback(t2.trace_id, helpful=False, comment="Cần rõ hơn")
    assert fb2.sent_to_langfuse is True
    assert fb2.score == 0.0
    assert any(ev["type"] == "span_start" and ev["name"] == "retrieve" for ev in fake_lf.events)
    assert fake_lf.scores[0]["trace_id"] == t2.trace_id
    assert fake_lf.scores[0]["value"] == 0.0


def test_health_ui_documents_and_parent_endpoints(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    service, client = _build_service_and_client(configs_dir, project_root, tmp_path)
    try:
        health = client.get("/health")
        assert health.status_code == 200
        h = health.json()
        assert h["status"] == "ok"
        assert h["num_documents"] == 1
        assert h["qdrant"]["status"] == "ok"
        assert h["qdrant"]["indexed_children"] >= h["num_parents"] >= 6
        assert h["docstore"]["status"] == "ok"
        assert h["docstore"]["num_parents"] == h["num_parents"]
        assert h["bm25"]["indexed_children"] == h["num_children"]
        assert h["models"]["extractive"] == "vinai/phobert-base-v2"
        assert h["models"]["dense"] == "BAAI/bge-m3"
        assert h["models"]["reranker"] == "BAAI/bge-reranker-v2-m3"
        assert h["langfuse"]["mode"] == "noop"

        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "mode-select" in ui_resp.text
        assert "upload-file-input" in ui_resp.text

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "/api/v1/query/stream" in js_resp.text
        assert "/api/v1/ingest" in js_resp.text
        assert "/api/v1/feedback" in js_resp.text

        docs = client.get("/api/documents").json()
        assert len(docs) == 1
        detail = client.get(f"/api/documents/{docs[0]['doc_id']}").json()
        assert "Chương II" in detail["content"]
        first_parent_id = detail["parents"][0]["parent_id"]

        parent_resp = client.get(f"/api/v1/parents/{first_parent_id}")
        assert parent_resp.status_code == 200
        parent_data = parent_resp.json()
        assert parent_data["parent_id"] == first_parent_id
        assert parent_data["doc_id"] == docs[0]["doc_id"]
        assert (
            detail["content"][parent_data["start_char"] : parent_data["end_char"]]
            == parent_data["text"]
        )

        assert client.get("/api/documents/khong_ton_tai").status_code == 404
        assert client.get("/api/v1/parents/khong_ton_tai").status_code == 404
    finally:
        service.close()


def test_v1_query_stream_five_events_all_routes_and_exact_span_offsets(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    service, client = _build_service_and_client(configs_dir, project_root, tmp_path)
    doc_content = client.get("/api/documents/quy_che_dao_tao_mau").json()["content"]

    # 1. Nhánh Extractive Fast Path (auto_router)
    q_ext = (
        "Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần là bao nhiêu ngày làm việc?"
    )
    resp_ext = client.post(
        "/api/v1/query/stream",
        json={"question": q_ext, "mode": "auto_router"},
    )
    assert resp_ext.status_code == 200
    ev_ext = _parse_sse_events(resp_ext.text)
    ev_names = [name for name, _ in ev_ext]
    assert ev_names[0] == "status"
    assert "sources" in ev_names
    assert "token" in ev_names
    assert "citations" in ev_names
    assert ev_names[-1] == "done"

    reconstructed = "".join(d["delta"] for n, d in ev_ext if n == "token")
    done_ext = ev_ext[-1][1]
    assert done_ext["route_used"] == "extractive"
    assert done_ext["mode"] == "auto_router"
    assert done_ext["is_abstained"] is False
    assert reconstructed == done_ext["answer"]
    assert "7 ngày làm việc" in done_ext["answer"]
    assert done_ext["trace_id"]
    assert "retrieve_ms" in done_ext["latency_ms"]
    assert "rerank_ms" in done_ext["latency_ms"]
    assert "extractive_qa_ms" in done_ext["latency_ms"]

    sources_ext = next(d["sources"] for n, d in ev_ext if n == "sources")
    cits_ext = next(d["citations"] for n, d in ev_ext if n == "citations")
    assert len(cits_ext) == 1
    c0 = cits_ext[0]
    parent_src = next(s for s in sources_ext if s["parent_id"] == c0["parent_id"])
    assert parent_src["raw_text"][c0["start_char"] : c0["end_char"]] == "7 ngày làm việc"
    assert doc_content[c0["global_start_char"] : c0["global_end_char"]] == "7 ngày làm việc"

    ext_trace = service.tracer.recent_traces[done_ext["trace_id"]]
    assert [s.name for s in ext_trace.spans] == ["retrieve", "rerank", "router", "extractive_qa"]

    # 2. Nhánh RAG + LLM so sánh bảng biểu (auto_router)
    q_rag = "So sánh điều kiện và mức hưởng giữa học bổng loại Xuất sắc và loại Giỏi?"
    resp_rag = client.post(
        "/api/v1/query/stream",
        json={"question": q_rag, "mode": "auto_router"},
    )
    assert resp_rag.status_code == 200
    ev_rag = _parse_sse_events(resp_rag.text)
    done_rag = ev_rag[-1][1]
    assert done_rag["route_used"] == "rag"
    assert "120%" in done_rag["answer"] and "110%" in done_rag["answer"]

    sources_rag = next(d["sources"] for n, d in ev_rag if n == "sources")
    cits_rag = next(d["citations"] for n, d in ev_rag if n == "citations")
    assert len(cits_rag) >= 1
    rc0 = cits_rag[0]
    r_parent = next(s for s in sources_rag if s["parent_id"] == rc0["parent_id"])
    assert r_parent["raw_text"][rc0["start_char"] : rc0["end_char"]] == rc0["quote"]
    assert doc_content[rc0["global_start_char"] : rc0["global_end_char"]] == rc0["quote"]

    rag_trace = service.tracer.recent_traces[done_rag["trace_id"]]
    assert [s.name for s in rag_trace.spans] == [
        "retrieve",
        "rerank",
        "router",
        "llm_generate",
        "span_grounding",
    ]

    # 3. Nhánh Early Abstention (ngoài miền dữ liệu)
    resp_abs = client.post(
        "/api/v1/query/stream",
        json={"question": "Thủ đô của nước Pháp là thành phố nào?", "mode": "auto_router"},
    )
    assert resp_abs.status_code == 200
    ev_abs = _parse_sse_events(resp_abs.text)
    done_abs = ev_abs[-1][1]
    assert done_abs["route_used"] == "abstain"
    assert done_abs["is_abstained"] is True
    assert next(d["citations"] for n, d in ev_abs if n == "citations") == []


def test_v1_query_stream_modes_extractive_only_and_rag_only(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    service, client = _build_service_and_client(configs_dir, project_root, tmp_path)
    svc_na, client_na = _build_service_and_client(
        configs_dir,
        project_root,
        tmp_path / "na_mode",
        extractive_reader=_AlwaysNoAnswerReader(),
    )
    try:
        q_fact = (
            "Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần "
            "là bao nhiêu ngày làm việc?"
        )

        # Ép mode=rag_only trên câu tra cứu đơn -> bỏ qua Extractive QA, đi thẳng RAG + Grounding
        resp_rag_only = client.post(
            "/api/v1/query/stream",
            json={"question": q_fact, "mode": "rag_only"},
        )
        assert resp_rag_only.status_code == 200
        ev_rag_only = _parse_sse_events(resp_rag_only.text)
        done_rag_only = ev_rag_only[-1][1]
        assert done_rag_only["route_used"] == "rag"
        assert done_rag_only["mode"] == "rag_only"
        assert done_rag_only["routing_reason"] == "forced_rag_only"
        assert done_rag_only["latency_ms"]["extractive_qa_ms"] == 0.0
        assert "7 ngày làm việc" in done_rag_only["answer"]
        rag_sources = next(d["sources"] for n, d in ev_rag_only if n == "sources")
        rag_cits = next(d["citations"] for n, d in ev_rag_only if n == "citations")
        assert len(rag_cits) >= 1
        rag_parent = next(s for s in rag_sources if s["parent_id"] == rag_cits[0]["parent_id"])
        assert (
            rag_parent["raw_text"][rag_cits[0]["start_char"] : rag_cits[0]["end_char"]]
            == rag_cits[0]["quote"]
        )

        # Ép mode=extractive_only -> trả thẳng Extractive QA không gọi LLM
        resp_ext_only = client.post(
            "/api/v1/query/stream",
            json={"question": q_fact, "mode": "extractive_only"},
        )
        assert resp_ext_only.status_code == 200
        ev_ext_only = _parse_sse_events(resp_ext_only.text)
        done_ext_only = ev_ext_only[-1][1]
        assert done_ext_only["route_used"] == "extractive"
        assert done_ext_only["mode"] == "extractive_only"
        assert done_ext_only["routing_reason"] == "forced_extractive_only"
        assert done_ext_only["latency_ms"]["llm_generate_ms"] == 0.0
        assert "7 ngày làm việc" in done_ext_only["answer"]
        ext_sources = next(d["sources"] for n, d in ev_ext_only if n == "sources")
        ext_cits = next(d["citations"] for n, d in ev_ext_only if n == "citations")
        assert len(ext_cits) == 1
        ext_parent = next(s for s in ext_sources if s["parent_id"] == ext_cits[0]["parent_id"])
        assert (
            ext_parent["raw_text"][ext_cits[0]["start_char"] : ext_cits[0]["end_char"]]
            == "7 ngày làm việc"
        )

        # Khi Extractive trả No-Answer trong mode=extractive_only -> từ chối, không gọi LLM
        resp_na = client_na.post(
            "/api/v1/query/stream",
            json={"question": q_fact, "mode": "extractive_only"},
        )
        assert resp_na.status_code == 200
        ev_na = _parse_sse_events(resp_na.text)
        done_na = ev_na[-1][1]
        assert done_na["route_used"] == "abstain"
        assert done_na["routing_reason"] == "extractive_only_no_answer"
        assert done_na["is_abstained"] is True
        assert done_na["latency_ms"]["llm_generate_ms"] == 0.0
        assert next(d["citations"] for n, d in ev_na if n == "citations") == []
    finally:
        service.close()
        svc_na.close()


def test_v1_ingest_multipart_upload_and_feedback(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    fake_lf = _FakeLangfuseClient()
    tracer = ObservabilityTracer(enabled=True, langfuse_client=fake_lf)
    fake_docling = _FakeDoclingConverter(
        [
            (
                1,
                "# QUY ĐỊNH THƯ VIỆN SỐ 2026\n\n"
                "## Chương I: MƯỢN GIÁO TRÌNH\n\n"
                "### Điều 1. Định mức mượn\n\n"
                "Khoản 1. Sinh viên được mượn tối đa 5 cuốn giáo trình trong thời hạn 21 ngày.\n",
            )
        ]
    )
    service, client = _build_service_and_client(
        configs_dir,
        project_root,
        tmp_path,
        load_default_tiny_doc=False,
        docling_converter=fake_docling,
        tracer=tracer,
    )
    try:
        # 1. Upload tệp PDF đi qua Docling converter giả lập
        pdf_resp = client.post(
            "/api/v1/ingest",
            files={"file": ("quy_dinh_thu_vien.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
            data={"doc_id": "quy_dinh_thu_vien", "title": "Quy định thư viện số 2026"},
        )
        assert pdf_resp.status_code == 201
        summary = pdf_resp.json()
        assert summary["doc_id"] == "quy_dinh_thu_vien"
        assert summary["parser_backend"] == "docling"
        assert summary["num_parents"] >= 1
        assert len(fake_docling.called_paths) == 1

        # 2. Hỏi ngay tài liệu vừa nạp và kiểm chứng trích dẫn đúng doc_id + tọa độ span
        q_resp = client.post(
            "/api/v1/query/stream",
            json={
                "question": "Sinh viên được mượn tối đa bao nhiêu cuốn giáo trình tại thư viện?",
                "mode": "auto_router",
            },
        )
        assert q_resp.status_code == 200
        q_events = _parse_sse_events(q_resp.text)
        done = q_events[-1][1]
        assert done["is_abstained"] is False
        assert "5 cuốn" in done["answer"]
        cits = next(d["citations"] for n, d in q_events if n == "citations")
        sources = next(d["sources"] for n, d in q_events if n == "sources")
        assert len(cits) == 1
        assert cits[0]["doc_id"] == "quy_dinh_thu_vien"
        parent_src = next(s for s in sources if s["parent_id"] == cits[0]["parent_id"])
        assert parent_src["raw_text"][cits[0]["start_char"] : cits[0]["end_char"]] == "5 cuốn"
        doc_detail = client.get("/api/documents/quy_dinh_thu_vien").json()
        assert (
            doc_detail["content"][cits[0]["global_start_char"] : cits[0]["global_end_char"]]
            == "5 cuốn"
        )

        nfd_comment = unicodedata.normalize("NFD", "Trích dẫn rất chính xác")
        fb_resp = client.post(
            "/api/v1/feedback",
            json={"trace_id": done["trace_id"], "helpful": True, "comment": nfd_comment},
        )
        assert fb_resp.status_code == 200
        fb_data = fb_resp.json()
        assert fb_data["sent_to_langfuse"] is True
        assert fb_data["score"] == 1.0
        assert unicodedata.is_normalized("NFC", fb_data["comment"])
        assert fake_lf.scores[-1]["trace_id"] == done["trace_id"]

        # 3. Từ chối định dạng lạ và tệp rỗng (Fail-Fast HTTP 400)
        bad_ext = client.post(
            "/api/v1/ingest",
            files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400

        empty_file = client.post(
            "/api/v1/ingest",
            files={"file": ("empty.md", b"", "text/markdown")},
        )
        assert empty_file.status_code == 400
    finally:
        service.close()


def test_standalone_ui_proxy_and_docker_compose_artifacts(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    api_service = QAService(
        cfg,
        docstore_path=tmp_path / "ui_proxy_docstore.db",
        load_default_tiny_doc=True,
    )
    try:
        api_app = create_app(api_service)
        ui_app = create_ui_app(
            cfg=cfg,
            api_base_url="http://testserver",
            transport=httpx.ASGITransport(app=api_app),
        )
        ui_client = TestClient(ui_app)

        assert ui_client.get("/").status_code == 200
        proxied_health = ui_client.get("/health")
        assert proxied_health.status_code == 200
        assert proxied_health.json()["status"] == "ok"

        # Proxy SSE 5 event cho cả nhánh abstain lẫn nhánh RAG trả nhiều token + citations
        proxied_abs = ui_client.post(
            "/api/v1/query/stream",
            json={"question": "Thủ đô của nước Pháp là thành phố nào?", "mode": "auto_router"},
        )
        assert proxied_abs.status_code == 200
        abs_events = _parse_sse_events(proxied_abs.text)
        assert abs_events[-1][0] == "done"
        assert abs_events[-1][1]["route_used"] == "abstain"

        proxied_rag = ui_client.post(
            "/api/v1/query/stream",
            json={
                "question": (
                    "So sánh điều kiện và mức hưởng giữa học bổng loại Xuất sắc và loại Giỏi?"
                ),
                "mode": "rag_only",
            },
        )
        assert proxied_rag.status_code == 200
        rag_events = _parse_sse_events(proxied_rag.text)
        reconstructed = "".join(d["delta"] for n, d in rag_events if n == "token")
        assert rag_events[-1][0] == "done"
        assert rag_events[-1][1]["route_used"] == "rag"
        assert reconstructed == rag_events[-1][1]["answer"]
        assert "120%" in reconstructed and "110%" in reconstructed
        assert len(next(d["citations"] for n, d in rag_events if n == "citations")) >= 1

        # Proxy upload multipart /api/v1/ingest (kiểm tra streaming request body qua ui.py)
        md_bytes = (
            "# QUY ĐỊNH KÝ TÚC XÁ\n\n### Điều 1. Giờ đóng cửa\n\n"
            "Khoản 1. Ký túc xá đóng cổng lúc 23 giờ hằng ngày.\n"
        ).encode()
        proxied_upload = ui_client.post(
            "/api/v1/ingest",
            files={"file": ("ktx.md", md_bytes, "text/markdown")},
            data={"doc_id": "quy_dinh_ktx", "title": "Quy định ký túc xá"},
        )
        assert proxied_upload.status_code == 201
        assert proxied_upload.json()["doc_id"] == "quy_dinh_ktx"
        assert ui_client.get("/api/documents/quy_dinh_ktx").status_code == 200
    finally:
        api_service.close()

    # Kiểm chứng docker-compose.yml, Dockerfile và scripts/smoke_test.sh
    compose_path = project_root / "docker-compose.yml"
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert {"qdrant", "postgres", "langfuse", "api", "ui"} <= set(compose["services"].keys())
    assert (project_root / "Dockerfile").is_file()
    smoke_script = project_root / "scripts" / "smoke_test.sh"
    assert smoke_script.is_file()
    smoke_text = smoke_script.read_text(encoding="utf-8")
    assert "/api/v1/ingest" in smoke_text
    assert "/api/v1/query/stream" in smoke_text
    assert "/api/v1/feedback" in smoke_text


def test_ui_datasets_library_json_jsonl_upload_suggested_questions_and_delete(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    # Tạo thư mục data/raw giả lập cục bộ để test nạp 1 chạm độc lập trên mọi máy/CI
    fake_raw = tmp_path / "raw"
    ns_dir = fake_raw / "namsyntax_legal_rag"
    ns_dir.mkdir(parents=True)
    ns_rows = [
        {
            "sample_id": "ns_1",
            "question": "Thời hạn cấp giấy phép môi trường tối đa bao nhiêu ngày?",
            "ground_truth_contexts": [
                "Thời hạn cấp giấy phép môi trường không quá 45 ngày đối với dự án cấp Bộ."
            ],
            "ground_truth_answer": "45 ngày",
            "question_type": "factoid",
            "is_unanswerable": False,
        },
        {
            "sample_id": "ns_2",
            "question": "So sánh quy chuẩn môi trường và tiêu chuẩn môi trường?",
            "ground_truth_contexts": [
                "Quy chuẩn môi trường là quy định bắt buộc áp dụng.",
                "Tiêu chuẩn môi trường là quy định tự nguyện áp dụng.",
            ],
            "ground_truth_answer": "Quy chuẩn bắt buộc, tiêu chuẩn tự nguyện.",
            "question_type": "multi-hop",
            "is_unanswerable": False,
        },
        {
            "sample_id": "ns_3",
            "question": "Mức phạt tiền khi không có giấy phép môi trường là bao nhiêu?",
            "ground_truth_contexts": [
                "Thời hạn cấp giấy phép môi trường không quá 45 ngày đối với dự án cấp Bộ."
            ],
            "ground_truth_answer": "",
            "question_type": "unanswerable",
            "is_unanswerable": True,
        },
    ]
    (ns_dir / "legal_rag_benchmark.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ns_rows) + "\n",
        encoding="utf-8",
    )

    test_cfg = cfg.model_copy(
        update={
            "base": cfg.base.model_copy(
                update={
                    "paths": cfg.base.paths.model_copy(
                        update={"data_raw_dir": str(fake_raw)},
                    )
                }
            )
        }
    )
    service = QAService(
        test_cfg,
        docstore_path=tmp_path / "ui_datasets.db",
        load_default_tiny_doc=True,
    )
    try:
        app = create_app(service)
        client = TestClient(app)

        # 1. GET /api/v1/datasets liệt kê đủ 4 bộ & nhận diện bộ sẵn có
        ds_resp = client.get("/api/v1/datasets")
        assert ds_resp.status_code == 200
        ds_map = {item["dataset_id"]: item for item in ds_resp.json()}
        assert {"namsyntax_legal_rag", "thangvip_legal_qa", "uit_viquad2", "tiny_regulation"} <= (
            set(ds_map.keys())
        )
        assert ds_map["namsyntax_legal_rag"]["available"] is True
        assert ds_map["tiny_regulation"]["available"] is True

        # 2. POST /api/v1/datasets/load nạp 1 chạm NamSyntax (thay thế dữ liệu cũ) + sinh câu hỏi
        load_resp = client.post(
            "/api/v1/datasets/load",
            json={
                "dataset_id": "namsyntax_legal_rag",
                "max_docs": 3,
                "replace_existing": True,
            },
        )
        assert load_resp.status_code == 200
        loaded = load_resp.json()
        assert loaded["documents_loaded"] == 3
        assert loaded["sample_questions_added"] == 3
        assert loaded["first_doc_id"] is not None
        cats = {q["category"] for q in loaded["suggested_questions"]}
        assert {"factoid", "multi-hop", "unanswerable"} <= cats

        # Hỏi thử ngay câu hỏi thật từ NamSyntax vừa nạp
        q_resp = client.post(
            "/api/v1/query",
            json={"question": ns_rows[0]["question"], "mode": "auto_router"},
        )
        assert q_resp.status_code == 200
        assert "45 ngày" in q_resp.json()["answer"]

        # 3. Upload tệp .jsonl nhiều bản ghi & .json (ViQuAD) trực tiếp qua POST /api/v1/ingest
        jsonl_bytes = (
            "\n".join(json.dumps(r, ensure_ascii=False) for r in ns_rows[:2]) + "\n"
        ).encode("utf-8")
        up_jsonl = client.post(
            "/api/v1/ingest",
            files={"file": ("my_legal_data.jsonl", jsonl_bytes, "application/jsonl")},
        )
        assert up_jsonl.status_code == 201
        jsonl_summary = up_jsonl.json()
        assert jsonl_summary["batch_documents_loaded"] >= 2
        assert jsonl_summary["sample_questions_added"] >= 0

        viquad_payload = {
            "version": "viquad_test",
            "data": [
                {
                    "title": "Lịch sử Đại học",
                    "paragraphs": [
                        {
                            "context": "Trường được thành lập năm 1995 tại Hà Nội.",
                            "qas": [
                                {
                                    "id": "vq_1",
                                    "question": "Trường được thành lập vào năm nào?",
                                    "answers": [{"text": "năm 1995", "answer_start": 25}],
                                    "is_impossible": False,
                                }
                            ],
                        }
                    ],
                }
            ],
        }
        up_json = client.post(
            "/api/v1/ingest",
            files={
                "file": (
                    "viquad_sample.json",
                    json.dumps(viquad_payload, ensure_ascii=False).encode("utf-8"),
                    "application/json",
                )
            },
        )
        assert up_json.status_code == 201
        created_vq_id = up_json.json()["doc_id"]

        sug_resp = client.get("/api/v1/suggested-questions", params={"doc_id": created_vq_id})
        assert sug_resp.status_code == 200
        assert any(
            "Trường được thành lập vào năm nào?" in item["question"] for item in sug_resp.json()
        )

        # 4. Văn xuôi tự do (không có Điều/Khoản) vẫn tự sinh câu hỏi trả lời được đúng con số
        prose_resp = client.post(
            "/api/documents/ingest",
            json={
                "doc_id": "hoc_phi_he_2026",
                "title": "Thông báo Học phí Hè 2026",
                "content": (
                    "Học phí học kỳ hè năm 2026 là 580.000 đồng một tín chỉ đối với hệ chuẩn.\n"
                    "Thời hạn đóng học phí học kỳ hè là 10 ngày làm việc kể từ ngày đăng ký.\n"
                ),
            },
        )
        assert prose_resp.status_code == 201
        assert prose_resp.json()["sample_questions_added"] >= 1
        sug_prose = client.get(
            "/api/v1/suggested-questions",
            params={"doc_id": "hoc_phi_he_2026"},
        ).json()
        assert sug_prose and sug_prose[0]["source_doc_id"] == "hoc_phi_he_2026"
        ans_prose = client.post(
            "/api/v1/query",
            json={"question": sug_prose[0]["question"], "mode": "auto_router"},
        )
        assert ans_prose.status_code == 200
        assert ans_prose.json()["is_abstained"] is False
        assert "580.000 đồng" in ans_prose.json()["answer"]

        # 5. Dán Markdown có Điều & xóa từng tài liệu hoặc xóa sạch kho bằng DELETE
        md_resp = client.post(
            "/api/documents/ingest",
            json={
                "doc_id": "custom_policy_2026",
                "title": "Quy định Thư viện 2026",
                "content": (
                    "### Điều 2. Số sách được mượn\n"
                    "Sinh viên được mượn tối đa 6 cuốn sách trong 14 ngày.\n"
                ),
            },
        )
        assert md_resp.status_code == 201
        sug_md = client.get("/api/v1/suggested-questions", params={"doc_id": "custom_policy_2026"})
        assert sug_md.status_code == 200
        assert any("Điều 2." in q["question"] for q in sug_md.json())

        del_resp = client.delete("/api/documents/custom_policy_2026")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert client.get("/api/documents/custom_policy_2026").status_code == 404

        # 6. Kiểm chứng Cache-Control, HTML/JS đồng bộ câu hỏi và cấu hình .vscode/launch.json
        root_get = client.get("/")
        js_get = client.get("/static/app.js")
        assert "no-cache" in root_get.headers.get("cache-control", "")
        assert "no-cache" in js_get.headers.get("cache-control", "")
        html_text = root_get.text
        js_text = js_get.text
        assert "open-datasets-btn" in html_text
        assert "clear-docs-btn" in html_text
        assert ".json,.jsonl" in html_text
        assert "doc-list" in html_text
        assert "/api/v1/datasets/load" in js_text
        assert "/api/v1/suggested-questions" in js_text
        assert 'setViewerMode("full")' in js_text

        clear_resp = client.delete("/api/documents")
        assert clear_resp.status_code == 200
        assert clear_resp.json()["cleared"] is True
        assert client.get("/api/documents").json() == []
        assert client.get("/api/v1/suggested-questions").json() == []

        launch_path = project_root / ".vscode" / "launch.json"
        if launch_path.is_file():
            launch_cfg = json.loads(launch_path.read_text(encoding="utf-8"))
            cfg_names = {c["name"] for c in launch_cfg.get("configurations", [])}
            assert all("envFile" not in c for c in launch_cfg.get("configurations", []))
            uvicorn_cfgs = [
                c for c in launch_cfg.get("configurations", []) if c.get("module") == "uvicorn"
            ]
            assert len(uvicorn_cfgs) >= 3
            assert all("serverReadyAction" in c for c in uvicorn_cfgs)
            for comp in launch_cfg.get("compounds", []):
                assert set(comp.get("configurations", [])) <= cfg_names
    finally:
        service.close()

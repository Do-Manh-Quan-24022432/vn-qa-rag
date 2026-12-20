"""Bộ test kiểm chứng 19 lỗi Production Hardening (concurrency, OOM, retry, sigmoid, NFC, proxy)."""

from __future__ import annotations

import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.service import QAService
from app.ui import create_ui_app
from src.config import Combo1ChunkingConfig, load_config
from src.extractive.dataset import reconstruct_bpe_word_offsets
from src.generation.llm_client import ChatMessage, OpenAICompatibleAsyncLLMClient
from src.ingestion.docling_parser import DoclingDocumentParser
from src.ingestion.hf_datasets import parse_vlsp_legal_corpus_row
from src.ingestion.parent_child_chunker import (
    Combo1ParentChunk,
    ParentChildChunker,
    SQLiteParentDocstore,
)
from src.observability.tracing import ObservabilityTracer
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import BGEReranker, Combo1HybridRetriever
from src.retrieval.qdrant_store import InMemoryQdrantChildStore, MockDenseEmbedder


def _parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in re.split(r"\r?\n\r?\n", raw_body.strip()):
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            s = line.strip()
            if s.startswith("event:"):
                ev_name = s[6:].strip()
            elif s.startswith("data:"):
                data_lines.append(s[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_sqlite_docstore_concurrency_qdrant_reingest_and_batched_upsert(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    db = SQLiteParentDocstore(tmp_path / "concurrent.db")
    try:

        def _worker(idx: int) -> int:
            chunk = Combo1ParentChunk(
                parent_id=f"doc_{idx}:p0",
                doc_id=f"doc_{idx}",
                text=f"Điều {idx}. Nội dung pháp luật tiếng Việt số {idx}.",
                hierarchy_path=f"Điều {idx}",
                page_no=1,
                start_char=0,
                end_char=40,
            )
            db.upsert_parents([chunk])
            fetched = db.get_parent(chunk.parent_id)
            assert fetched is not None and fetched.doc_id == chunk.doc_id
            return db.count()

        with ThreadPoolExecutor(max_workers=6) as pool:
            counts = list(pool.map(_worker, range(24)))
        assert max(counts) == 24
    finally:
        db.close()

    # Kiểm chứng re-ingest xóa sạch ghost vectors theo doc_id và upsert theo batch nhỏ
    batch_calls: list[int] = []

    class _CountingStore(InMemoryQdrantChildStore):
        def upsert_children(self, chunks: Any, vectors: Any) -> int:
            batch_calls.append(len(chunks))
            return super().upsert_children(chunks, vectors)

    small_batch_cfg = cfg.model_copy(
        update={
            "rag": cfg.rag.model_copy(
                update={"dense": cfg.rag.dense.model_copy(update={"upsert_batch_size": 2})}
            )
        }
    )
    store = _CountingStore(distance="Cosine")
    svc = QAService(
        small_batch_cfg,
        docstore_path=tmp_path / "reingest.db",
        vector_store=store,
        load_default_tiny_doc=False,
    )
    try:
        long_v1 = "\n\n".join(
            f"### Điều {i}\nNội dung dài số {i} về quy định đào tạo tín chỉ đại học."
            for i in range(1, 7)
        )
        svc.ingest_document("doc_update", "Bản 1", long_v1)
        first_count = store.count()
        assert first_count >= 6
        assert all(sz <= 2 for sz in batch_calls)

        # Ghi đè cùng doc_id bằng phiên bản chỉ có 1 Điều -> không còn ghost chunks của bản cũ
        svc.ingest_document("doc_update", "Bản 2", "### Điều 1\nPhiên bản rút gọn duy nhất.")
        assert store.count() < first_count
        assert store.count() == 1
    finally:
        svc.close()


def test_upload_413_bad_utf8_400_and_whitespace_only_422(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    tiny_limit_cfg = cfg.model_copy(
        update={
            "base": cfg.base.model_copy(
                update={"server": cfg.base.server.model_copy(update={"max_upload_size_mb": 1})}
            )
        }
    )
    svc = QAService(
        tiny_limit_cfg,
        docstore_path=tmp_path / "limits.db",
        load_default_tiny_doc=True,
    )
    try:
        client = TestClient(create_app(svc))

        # 1. File vượt quá 1 MB -> HTTP 413 (không nạp tràn RAM)
        oversized = b"a" * (1024 * 1024 + 128)
        r413 = client.post(
            "/api/v1/ingest",
            files={"file": ("huge.md", oversized, "text/markdown")},
        )
        assert r413.status_code == 413

        # 2. Tệp .md lỗi mã hóa không phải UTF-8 -> HTTP 400 (không crash 500)
        r400 = client.post(
            "/api/v1/ingest",
            files={"file": ("broken.md", b"\xff\xfe\x80\x81", "text/markdown")},
        )
        assert r400.status_code == 400
        assert "UTF-8" in r400.json()["detail"]

        # 3. Payload toàn khoảng trắng bị chặn ngay ở Pydantic (HTTP 422)
        assert client.post("/api/v1/query/stream", json={"question": "   "}).status_code == 422
        assert (
            client.post(
                "/api/documents/ingest",
                json={"doc_id": "   ", "title": "t", "content": "   "},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/feedback",
                json={"trace_id": "   ", "helpful": True},
            ).status_code
            == 422
        )
    finally:
        svc.close()


def test_bge_reranker_sigmoid_and_min_score_no_garbage_sources(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # 1. BGEReranker chuẩn hóa raw logits về thang xác suất [0, 1] qua sigmoid
    class _FakeCrossEncoder:
        def predict(self, pairs: Any) -> list[float]:
            return [-0.1, 2.5, -6.0]

    bge_rr = BGEReranker(cfg.rag.reranker, model=_FakeCrossEncoder())
    ranked = bge_rr.rerank(
        "học bổng",
        [("c1", "đoạn 1"), ("c2", "đoạn 2"), ("c3", "đoạn 3")],
        top_k=3,
    )
    assert ranked[0][0] == "c2" and 0.90 < ranked[0][1] < 1.0
    assert ranked[1][0] == "c1" and 0.45 < ranked[1][1] < 0.50  # sigmoid(-0.1) ~= 0.475 > 0.20
    assert ranked[2][0] == "c3" and 0.0 < ranked[2][1] < 0.01

    # 2. Khi mọi ứng viên < min_score -> parents rỗng, không rò rỉ nguồn rác
    class _AlwaysLowReranker:
        def rerank(self, query: str, passages: Any, *, top_k: int) -> list[tuple[str, float]]:
            return [(pid, 0.02) for pid, _ in passages[:top_k]]

    docstore = SQLiteParentDocstore(tmp_path / "low_rr.db")
    try:
        parser = DoclingDocumentParser(cfg.rag.docling)
        chunker = ParentChildChunker(cfg.rag.chunking, docstore=docstore)
        parsed = parser.parse_markdown_text("### Điều 1\nNội dung quy chế mẫu.", doc_id="d1")
        chunked = chunker.chunk(parsed, persist_parents=True)
        retriever = Combo1HybridRetriever(
            cfg,
            docstore=docstore,
            embedder=MockDenseEmbedder(embedding_dim=64),
            vector_store=InMemoryQdrantChildStore(),
            reranker=_AlwaysLowReranker(),
        )
        retriever.index_chunked_documents([chunked])
        out = retriever.retrieve("quy chế mẫu", mode="hybrid_rerank")
        assert out.early_abstention_triggered is True
        assert out.parents == []
    finally:
        docstore.close()


def test_llm_retry_malformed_sse_and_stream_error_recovery(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    fast_gen = cfg.generation.generator.model_copy(
        update={"max_retries": 2, "retry_backoff_seconds": 0.01}
    )

    # 1. Retry tự động 429 cho acomplete & 503 + bỏ qua dòng SSE JSON lỗi cho astream
    attempts = {"complete": 0, "stream": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            attempts["stream"] += 1
            if attempts["stream"] == 1:
                return httpx.Response(503, text="service unavailable")
            sse = (
                "data: {broken_json_keepalive\n\n"
                'data: {"choices":[{"delta":{"content":"Kết quả [1]."}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode("utf-8"))
        attempts["complete"] += 1
        if attempts["complete"] < 3:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Trả lời thành công [1]."}}]},
        )

    async def _run_retries() -> tuple[str, str]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
            client = OpenAICompatibleAsyncLLMClient(
                base_url="https://mock-llm.local/v1",
                http_client=http_client,
            )
            msgs = [ChatMessage(role="user", content="Kiểm tra retry")]
            completed = await client.acomplete(msgs, fast_gen)
            pieces = [tok async for tok in client.astream(msgs, fast_gen)]
            return completed, "".join(pieces)

    completed_text, streamed_text = asyncio.run(_run_retries())
    assert attempts["complete"] == 3 and completed_text == "Trả lời thành công [1]."
    assert attempts["stream"] == 2 and streamed_text == "Kết quả [1]."

    # 2. Khi LLM ném lỗi giữa chừng -> SSE vẫn chốt bằng `done` hợp lệ, không treo UI
    class _ExplodingLLM:
        async def acomplete(self, messages: Any, generator_cfg: Any) -> str:
            raise RuntimeError("upstream LLM timeout")

        async def astream(self, messages: Any, generator_cfg: Any) -> Any:
            raise RuntimeError("upstream LLM timeout")
            yield ""  # pragma: no cover

    svc = QAService(
        cfg,
        docstore_path=tmp_path / "err_stream.db",
        llm_client=_ExplodingLLM(),
        load_default_tiny_doc=True,
    )
    try:
        client = TestClient(create_app(svc))
        resp = client.post(
            "/api/v1/query/stream",
            json={
                "question": "So sánh học bổng Xuất sắc và Giỏi?",
                "mode": "rag_only",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert events[-1][0] == "done"
        done = events[-1][1]
        assert done["route_used"] == "abstain"
        assert done["routing_reason"] == "llm_stream_error"
        assert "upstream LLM timeout" in done["error"]
    finally:
        svc.close()


def test_tracer_bounded_eviction_ui_status_forward_and_lazy_lifespan(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # 1. ObservabilityTracer giới hạn RAM, gọi thật span.end()/trace.update()/flush()
    lifecycle: dict[str, Any] = {"span_ends": [], "trace_updates": [], "flushed": False}

    class _FakeLFSpan:
        def __init__(self, name: str) -> None:
            self.name = name

        def end(self, **kwargs: Any) -> None:
            lifecycle["span_ends"].append((self.name, kwargs))

    class _FakeLFTrace:
        def __init__(self, tid: str) -> None:
            self.tid = tid

        def span(self, **kwargs: Any) -> _FakeLFSpan:
            return _FakeLFSpan(str(kwargs.get("name", "")))

        def update(self, **kwargs: Any) -> None:
            lifecycle["trace_updates"].append((self.tid, kwargs))

    class _FakeLF:
        def trace(self, **kwargs: Any) -> _FakeLFTrace:
            return _FakeLFTrace(str(kwargs.get("id", "")))

        def score(self, **kwargs: Any) -> None:
            return None

        def flush(self) -> None:
            lifecycle["flushed"] = True

    tracer = ObservabilityTracer(
        enabled=True,
        langfuse_client=_FakeLF(),
        max_recent_traces=3,
        max_feedback_history=2,
    )
    for i in range(6):
        t = tracer.start_trace(trace_id=f"t{i}")
        with t.span("retrieve") as sp:
            sp.update(output={"idx": i})
        t.finalize(output={"done": True})
        tracer.record_feedback(t.trace_id, helpful=True)
    assert list(tracer.recent_traces.keys()) == ["t3", "t4", "t5"]
    assert len(tracer.feedback_history) == 2
    assert len(lifecycle["span_ends"]) == 6
    assert len(lifecycle["trace_updates"]) == 6
    tracer.flush()
    assert lifecycle["flushed"] is True

    # 1b. Langfuse SDK ném lỗi không làm crash pipeline (graceful degradation)
    class _CrashingLF:
        def trace(self, **kwargs: Any) -> Any:
            raise RuntimeError("langfuse down")

        def score(self, **kwargs: Any) -> None:
            raise RuntimeError("langfuse score down")

        def flush(self) -> None:
            raise RuntimeError("langfuse flush down")

    crash_tracer = ObservabilityTracer(enabled=True, langfuse_client=_CrashingLF())
    ct = crash_tracer.start_trace(trace_id="crash-1")
    with ct.span("retrieve") as sp:
        sp.update(output={"ok": True})
    ct.finalize(output={"ok": True})
    fb_crash = crash_tracer.record_feedback("crash-1", helpful=True)
    assert fb_crash.sent_to_langfuse is False
    crash_tracer.flush()

    # 2. create_app() khởi tạo lazy và chạy trọn vòng đời FastAPI lifespan (startup + shutdown)
    import app.api as api_mod

    created_services: list[QAService] = []
    flushed_on_shutdown = {"called": False}

    def _fake_default_service() -> QAService:
        class _TrackFlushLF(_FakeLF):
            def flush(self) -> None:
                flushed_on_shutdown["called"] = True

        s = QAService(
            cfg,
            docstore_path=tmp_path / "lifespan.db",
            tracer=ObservabilityTracer(enabled=True, langfuse_client=_TrackFlushLF()),
            load_default_tiny_doc=True,
        )
        created_services.append(s)
        return s

    monkeypatch.setattr(api_mod, "create_default_service", _fake_default_service)
    lazy_app = create_app()
    assert lazy_app.state.qa_service is None
    with TestClient(lazy_app) as life_client:
        assert lazy_app.state.qa_service is not None
        assert life_client.get("/health").status_code == 200
    assert lazy_app.state.qa_service is None
    assert len(created_services) == 1
    assert flushed_on_shutdown["called"] is True

    # 3. app/ui.py forward đúng HTTP 422 khi upstream /api/v1/query/stream báo lỗi validation
    svc = QAService(cfg, docstore_path=tmp_path / "ui_err.db", load_default_tiny_doc=True)
    try:
        api_app = create_app(svc)
        ui_app = create_ui_app(
            cfg=cfg,
            api_base_url="http://testserver",
            transport=httpx.ASGITransport(app=api_app),
        )
        ui_client = TestClient(ui_app)
        bad_sse = ui_client.post("/api/v1/query/stream", json={"question": "   "})
        assert bad_sse.status_code == 422
    finally:
        svc.close()


def test_bpe_unk_lookahead_caption_grouping_bm25_segmenter_and_vlsp_deprecated(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # 1. Thống nhất eval_log_dir = outputs/eval_logs trên toàn bộ YAML
    assert cfg.base.paths.eval_log_dir == "outputs/eval_logs"
    assert cfg.rag.evaluation.eval_log_dir == "outputs/eval_logs"
    assert cfg.generation.evaluation.eval_log_dir == "outputs/eval_logs"
    assert cfg.extractive.training.max_grad_norm > 0.0
    assert cfg.generation.qlora.logging_steps >= 1

    # 2. BPE <unk> lookahead không làm lệch offset từ kế tiếp trong cùng word
    word = "“học”"
    offsets = reconstruct_bpe_word_offsets(word, 10, ["<unk>", "học", "<unk>"])
    assert offsets == [(10, 11), (11, 14), (14, 15)]
    assert word[offsets[1][0] - 10 : offsets[1][1] - 10] == "học"

    # 3. Chú thích bảng (`**Bảng 1:...**`) luôn đi cùng bảng sang chung 1 Parent Chunk
    md = (
        "### Điều 5. Mức học bổng\n\n"
        + ("Khoản 1. Quy định chung về đánh giá rèn luyện sinh viên hằng học kỳ. " * 6)
        + "\n\n**Bảng 1: Mức học bổng**\n\n"
        "| Loại | Mức |\n| :--- | :--- |\n| Xuất sắc | 120% |\n"
    )
    parser = DoclingDocumentParser(cfg.rag.docling)
    parsed = parser.parse_markdown_text(md, doc_id="cap_test")
    chunker = ParentChildChunker(
        Combo1ChunkingConfig(
            parent_chunk_size=320,
            parent_chunk_overlap=40,
            child_chunk_size=150,
            child_chunk_overlap=20,
            docstore_sqlite_path=str(tmp_path / "cap.db"),
        )
    )
    chunked = chunker.chunk(parsed, persist_parents=False)
    table_parents = [p for p in chunked.parents if p.has_table]
    assert len(table_parents) == 1
    assert "**Bảng 1: Mức học bổng**" in table_parents[0].text
    assert "| Xuất sắc | 120% |" in table_parents[0].text

    # 4. BM25Retriever.load() Fail-Fast khi lệch bộ tách từ tiếng Việt
    bm25_path = tmp_path / "mismatch_bm25.json"
    bm25_path.write_text(
        json.dumps(
            {
                "version": "combo1-bm25-v1",
                "segmenter": "vncorenlp",
                "avgdl": 1.0,
                "doc_lengths": [],
                "doc_freq": {},
                "doc_term_freqs": [],
                "chunks": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Lệch bộ tách từ"):
        BM25Retriever.load(bm25_path, cfg.rag.bm25, cfg.base.nlp)

    # 5. VLSP deprecated_doc_ids tránh lọc nhầm văn bản luật mới liệt kê luật cũ bị bãi bỏ
    new_law_row = {
        "metadata": {
            "Id": 1,
            "DocIdentity": "61/2024/QH15",
            "DocName": "Luật mới 2024",
            "Deprecated": ["58/2014/QH13"],
        },
        "chunks": [{"chương": "Chương I", "điều": "Điều 1", "nội dung": "Hiệu lực mới."}],
    }
    old_law_row = {
        "metadata": {
            "Id": 2,
            "DocIdentity": "58/2014/QH13",
            "DocName": "Luật cũ 2014",
            "Deprecated": [],
        },
        "chunks": [{"chương": "Chương I", "điều": "Điều 1", "nội dung": "Hiệu lực cũ."}],
    }
    deprecated_ids = {"58/2014/QH13"}
    assert (
        parse_vlsp_legal_corpus_row(
            new_law_row, skip_deprecated=True, deprecated_doc_ids=deprecated_ids
        )
        is not None
    )
    assert (
        parse_vlsp_legal_corpus_row(
            old_law_row, skip_deprecated=True, deprecated_doc_ids=deprecated_ids
        )
        is None
    )

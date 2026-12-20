"""Kiểm thử 5 nhóm edge case nguy hiểm và đóng các khoảng mù tích hợp của hệ thống Combo 1."""

from __future__ import annotations

import asyncio
import json
import math
import re
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.service import QAService
from src.config import load_config
from src.generation.llm_client import MockAsyncLLMClient, OpenAICompatibleAsyncLLMClient
from src.generation.qlora_train import main as qlora_main
from src.generation.smart_router import CascadeSmartRouter
from src.generation.span_grounder import SpanGrounder
from src.ingestion.build_vlsp_index import main as build_vlsp_main
from src.ingestion.docling_parser import (
    DoclingDocumentParser,
    DoclingPage,
    ParsedDoclingDocument,
    RealDoclingConverter,
)
from src.ingestion.parent_child_chunker import ParentChildChunker, SQLiteParentDocstore
from src.ingestion.text_norm import create_word_segmenter
from src.retrieval.hybrid_retriever import (
    BGEReranker,
    Combo1HybridRetriever,
    ExpandedParentResult,
    MockLexicalReranker,
    _stable_sigmoid,
)
from src.retrieval.qdrant_store import InMemoryQdrantChildStore, MockDenseEmbedder


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in re.split(r"\r?\n\r?\n", raw_body.strip()):
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("event:"):
                ev_name = stripped[6:].strip()
            elif stripped.startswith("data:"):
                data_lines.append(stripped[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _make_sse_llm_client(answer_chunks: list[str]) -> OpenAICompatibleAsyncLLMClient:
    """Tạo `OpenAICompatibleAsyncLLMClient` thật chạy qua `httpx.MockTransport` (SSE streaming)."""

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse_lines: list[str] = []
            for chunk in answer_chunks:
                payload = json.dumps(
                    {"choices": [{"delta": {"content": chunk}}]}, ensure_ascii=False
                )
                sse_lines.append(f"data: {payload}\n\n")
            sse_lines.append("data: [DONE]\n\n")
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content="".join(sse_lines).encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "".join(answer_chunks)}}]},
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    return OpenAICompatibleAsyncLLMClient(
        base_url="https://mock-openai.local/v1",
        api_key="test-key",
        provider="openai_compatible",
        http_client=http_client,
    )


def test_edge_case_1_ghost_citations_and_hallucinated_numbers_blocked_end_to_end(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    q_synth = "So sánh điều kiện và mức hưởng giữa học bổng loại Xuất sắc và loại Giỏi?"

    # 1a. Trích dẫn ma [99] không tồn tại qua OpenAICompatibleAsyncLLMClient nối thật vào QAService
    bad_99_client = _make_sse_llm_client(
        ["Học bổng loại Xuất sắc ", "hưởng 120% mức học phí học kỳ [99]."]
    )
    svc_99 = QAService(
        cfg,
        docstore_path=tmp_path / "ghost99.db",
        llm_client=bad_99_client,
        load_default_tiny_doc=True,
    )
    try:
        client = TestClient(create_app(svc_99))
        resp = client.post("/api/v1/query/stream", json={"question": q_synth, "mode": "rag_only"})
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        cits_ev = next(d for n, d in events if n == "citations")
        done = events[-1][1]

        assert done["route_used"] == "abstain"
        assert done["is_abstained"] is True
        assert done["routing_reason"] == "grounding_verification_failed"
        assert done["answer"] == cfg.generation.generator.abstention_message
        assert cits_ev["citations"] == []
        assert cits_ev["grounding"]["is_valid"] is False
        assert cits_ev["grounding"]["invalid_citation_ids"] == [99]
    finally:
        svc_99.close()

    # 1b. Trích dẫn [0] ngoài phạm vi (1..N) cũng bị chặn tuyệt đối
    bad_0_client = _make_sse_llm_client(["Học bổng loại Xuất sắc hưởng 120% học phí [0]."])
    svc_0 = QAService(
        cfg,
        docstore_path=tmp_path / "ghost0.db",
        llm_client=bad_0_client,
        load_default_tiny_doc=True,
    )
    try:
        client = TestClient(create_app(svc_0))
        resp = client.post("/api/v1/query/stream", json={"question": q_synth, "mode": "rag_only"})
        events = _parse_sse_events(resp.text)
        cits_ev = next(d for n, d in events if n == "citations")
        done = events[-1][1]
        assert done["route_used"] == "abstain"
        assert done["routing_reason"] == "grounding_verification_failed"
        assert cits_ev["citations"] == []
        assert cits_ev["grounding"]["invalid_citation_ids"] == [0]
    finally:
        svc_0.close()

    # 1c. Con số bịa đặt 999% dù gắn [1] hợp lệ vẫn bị phát hiện và ép từ chối
    bad_num_client = _make_sse_llm_client(["Học bổng loại Xuất sắc hưởng 999% học phí [1]."])
    svc_num = QAService(
        cfg,
        docstore_path=tmp_path / "halluc_num.db",
        llm_client=bad_num_client,
        load_default_tiny_doc=True,
    )
    try:
        client = TestClient(create_app(svc_num))
        resp = client.post("/api/v1/query/stream", json={"question": q_synth, "mode": "rag_only"})
        events = _parse_sse_events(resp.text)
        cits_ev = next(d for n, d in events if n == "citations")
        done = events[-1][1]
        assert done["route_used"] == "abstain"
        assert done["routing_reason"] == "grounding_verification_failed"
        assert cits_ev["citations"] == []
        assert "999%" in cits_ev["grounding"]["unsupported_numbers"]
    finally:
        svc_num.close()

    # 1d. Kiểm chứng CascadeSmartRouter.aanswer() và astream_events() đồng bộ chặn [99]
    reg_path = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
    parsed = DoclingDocumentParser(cfg.rag.docling).parse_file(reg_path)
    seg = create_word_segmenter(cfg.base.nlp, project_root=project_root)
    with SQLiteParentDocstore(tmp_path / "router99.db") as docstore:
        chunked = ParentChildChunker(cfg.rag.chunking, docstore=docstore).chunk(parsed)
        retriever = Combo1HybridRetriever(
            cfg,
            docstore=docstore,
            segmenter=seg,
            embedder=MockDenseEmbedder(
                embedding_dim=cfg.rag.dense.embedding_dim, segmenter=seg, normalize=True
            ),
            vector_store=InMemoryQdrantChildStore(distance=cfg.rag.qdrant.distance),
            reranker=MockLexicalReranker(seg),
        )
        retriever.index_chunked_documents([chunked])
        router = CascadeSmartRouter(
            cfg,
            retriever=retriever,
            llm_client=MockAsyncLLMClient("Học bổng loại Xuất sắc hưởng 120% [99]."),
            segmenter=seg,
        )
        resp_sync = router.answer(q_synth)
        assert resp_sync.route == "abstain"
        assert resp_sync.is_abstained is True
        assert resp_sync.routing_reason == "grounding_verification_failed"
        assert resp_sync.citations == []
        assert resp_sync.grounding is not None and resp_sync.grounding.invalid_citation_ids == [99]

        async def _run_router_sse() -> list[tuple[str, dict[str, Any]]]:
            return [ev async for ev in router.astream_events(q_synth)]

        router_events = asyncio.run(_run_router_sse())
        assert router_events[-1][1]["route"] == "abstain"
        assert router_events[-1][1]["routing_reason"] == "grounding_verification_failed"
        assert next(d["citations"] for n, d in router_events if n == "citations") == []

    # 1e. Luồng thành công qua OpenAICompatibleAsyncLLMClient thật khi trích dẫn [1] hợp lệ
    ok_client = _make_sse_llm_client(
        ["Học bổng loại Xuất sắc ", "hưởng 120% mức học phí học kỳ [1]."]
    )
    svc_ok = QAService(
        cfg,
        docstore_path=tmp_path / "ok_openai.db",
        llm_client=ok_client,
        load_default_tiny_doc=True,
    )
    try:
        client = TestClient(create_app(svc_ok))
        resp = client.post("/api/v1/query/stream", json={"question": q_synth, "mode": "rag_only"})
        events = _parse_sse_events(resp.text)
        done = events[-1][1]
        sources = next(d["sources"] for n, d in events if n == "sources")
        cits = next(d["citations"] for n, d in events if n == "citations")
        assert done["route_used"] == "rag"
        assert done["is_abstained"] is False
        assert "120%" in done["answer"]
        assert len(cits) == 1
        parent_src = next(s for s in sources if s["parent_id"] == cits[0]["parent_id"])
        assert (
            parent_src["raw_text"][cits[0]["start_char"] : cits[0]["end_char"]] == cits[0]["quote"]
        )
    finally:
        svc_ok.close()


def test_edge_case_2_end_to_end_nfd_vietnamese_upload_and_nfd_query_offsets(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    nfc_doc = (
        "# QUY ĐỊNH HỖ TRỢ NGHIÊN CỨU KHOA HỌC SINH VIÊN\n\n"
        "## Chương I: ĐỊNH MỨC KINH PHÍ\n\n"
        "### Điều 2. Mức kinh phí tài trợ đề tài nghiên cứu\n\n"
        "Khoản 1. Mỗi đề tài nghiên cứu khoa học cấp trường của sinh viên "
        "được hỗ trợ mức kinh phí tối đa 15 triệu đồng trong năm học.\n"
    )
    nfd_doc = unicodedata.normalize("NFD", nfc_doc)
    assert not unicodedata.is_normalized("NFC", nfd_doc)
    assert len(nfd_doc) > len(nfc_doc)

    svc = QAService(
        cfg,
        docstore_path=tmp_path / "nfd.db",
        load_default_tiny_doc=False,
    )
    try:
        client = TestClient(create_app(svc))
        up = client.post(
            "/api/v1/ingest",
            files={"file": ("nckh_nfd.md", nfd_doc.encode("utf-8"), "text/markdown")},
            data={
                "doc_id": unicodedata.normalize("NFD", "quy_định_nckh"),
                "title": unicodedata.normalize("NFD", "Quy định hỗ trợ nghiên cứu"),
            },
        )
        assert up.status_code == 201
        doc_id = up.json()["doc_id"]
        assert unicodedata.is_normalized("NFC", doc_id)

        detail = client.get(f"/api/documents/{doc_id}").json()
        assert unicodedata.is_normalized("NFC", detail["content"])
        assert unicodedata.is_normalized("NFC", detail["title"])

        q_nfd = unicodedata.normalize(
            "NFD",
            "Mỗi đề tài nghiên cứu khoa học cấp trường của sinh viên được hỗ trợ bao nhiêu tiền?",
        )
        assert not unicodedata.is_normalized("NFC", q_nfd)

        for mode in ("auto_router", "rag_only"):
            resp = client.post(
                "/api/v1/query/stream",
                json={"question": q_nfd, "mode": mode},
            )
            assert resp.status_code == 200
            events = _parse_sse_events(resp.text)
            done = events[-1][1]
            sources = next(d["sources"] for n, d in events if n == "sources")
            cits = next(d["citations"] for n, d in events if n == "citations")

            assert done["is_abstained"] is False
            assert unicodedata.is_normalized("NFC", done["answer"])
            assert "15 triệu đồng" in done["answer"]
            assert len(cits) >= 1
            c0 = cits[0]
            parent_src = next(s for s in sources if s["parent_id"] == c0["parent_id"])
            assert parent_src["raw_text"][c0["start_char"] : c0["end_char"]] == c0["quote"]
            assert detail["content"][c0["global_start_char"] : c0["global_end_char"]] == c0["quote"]
    finally:
        svc.close()


def test_edge_case_3_empty_markdown_table_and_blank_cells_no_crash(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    seg = create_word_segmenter(cfg.base.nlp, project_root=project_root)

    md_empty_tables = (
        "# BIỂU MẪU PHỤ LỤC TRỐNG\n\n"
        "### Điều 1. Bảng không có dòng dữ liệu\n\n"
        "| STT | Tên chỉ tiêu | Ghi chú |\n"
        "| :--- | :--- | :--- |\n\n"
        "### Điều 2. Bảng chỉ chứa các ô trống\n\n"
        "| Mã môn | Điểm số |\n"
        "| :--- | :---: |\n"
        "| | |\n"
        "|   |   |\n\n"
        "### Điều 3. Ghi chú hợp lệ\n\n"
        "Khoản 1. Phụ lục này dùng để điền thông tin bổ sung vào cuối kỳ.\n"
    )
    parser = DoclingDocumentParser(cfg.rag.docling)
    parsed = parser.parse_markdown_text(md_empty_tables, doc_id="empty_tables_doc")
    assert parsed.has_tables is True

    with SQLiteParentDocstore(tmp_path / "empty_tbl.db") as docstore:
        chunked = ParentChildChunker(cfg.rag.chunking, docstore=docstore).chunk(parsed)
        table_parents = [p for p in chunked.parents if p.has_table]
        assert len(table_parents) == 2

        no_ext_cfg = cfg.generation.span_grounding.model_copy(
            update={"prefer_extractive_grounder": False}
        )
        grounder = SpanGrounder(
            cfg.generation.generator,
            no_ext_cfg,
            segmenter=seg,
            extractive_reader=None,
        )
        for tp in table_parents:
            assert 0 <= tp.start_char < tp.end_char <= len(parsed.markdown_content)
            expanded = ExpandedParentResult(
                parent_id=tp.parent_id,
                doc_id=tp.doc_id,
                text=tp.text,
                hierarchy_path=tp.hierarchy_path,
                page_no=tp.page_no,
                has_table=True,
                start_char=tp.start_char,
                end_char=tp.end_char,
                score=0.8,
                rank=1,
            )
            res = grounder.ground(
                "Nội dung bảng biểu phụ lục?",
                "Bảng biểu phụ lục chưa có số liệu cụ thể [1].",
                [expanded],
            )
            assert len(res.grounded_spans) == 1
            sp = res.grounded_spans[0]
            assert 0 <= sp.start_char < sp.end_char <= len(tp.text)
            assert tp.text[sp.start_char : sp.end_char] == sp.quote
            assert any(ch.isalnum() for ch in sp.quote)

    # Kiểm chứng qua QAService end-to-end không crash và không sinh chuỗi "| | |"
    svc = QAService(
        cfg,
        docstore_path=tmp_path / "empty_tbl_svc.db",
        load_default_tiny_doc=False,
    )
    try:
        client = TestClient(create_app(svc))
        up = client.post(
            "/api/v1/ingest",
            files={"file": ("empty_tbl.md", md_empty_tables.encode("utf-8"), "text/markdown")},
        )
        assert up.status_code == 201
        resp = client.post(
            "/api/v1/query/stream",
            json={"question": "Điểm số mã môn trong bảng ô trống là gì?", "mode": "rag_only"},
        )
        assert resp.status_code == 200
        done = _parse_sse_events(resp.text)[-1][1]
        assert "| | |" not in done["answer"]
    finally:
        svc.close()


def test_edge_case_4_hard_negative_high_overlap_abstains_without_hallucinating_days(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    hard_neg_q = "Mức lệ phí nộp đơn phúc khảo bài thi kết thúc học phần là bao nhiêu tiền?"

    svc = QAService(
        cfg,
        docstore_path=tmp_path / "hard_neg.db",
        load_default_tiny_doc=True,
    )
    try:
        # Xác nhận câu hỏi thực sự vượt qua Early Abstention (trùng từ khóa Điều 3 Khoản 3)
        ret = svc.retriever.retrieve(hard_neg_q, mode="hybrid_rerank")
        assert ret.top_rerank_score >= cfg.early_abstention_threshold
        assert ret.early_abstention_triggered is False
        assert len(ret.parents) >= 1

        client = TestClient(create_app(svc))
        for mode in ("auto_router", "extractive_only", "rag_only"):
            resp = client.post(
                "/api/v1/query/stream",
                json={"question": hard_neg_q, "mode": mode},
            )
            assert resp.status_code == 200
            events = _parse_sse_events(resp.text)
            done = events[-1][1]
            assert done["route_used"] == "abstain", f"Failed hard-negative abstention in {mode}"
            assert done["is_abstained"] is True
            assert "7 ngày" not in done["answer"]
            assert next(d["citations"] for n, d in events if n == "citations") == []
    finally:
        svc.close()


def test_edge_case_5_reranker_extremes_double_sigmoid_docling_multipage_and_clis(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # --- 5a. BGEReranker: cực trị logit (-1000, +1000, NaN, ±inf) & chống double-sigmoid ---
    assert _stable_sigmoid(-1000.0) == 0.0
    assert _stable_sigmoid(1000.0) == 1.0
    assert _stable_sigmoid(float("nan")) == 0.0
    assert _stable_sigmoid(float("-inf")) == 0.0
    assert _stable_sigmoid(float("inf")) == 1.0
    assert _stable_sigmoid(0.0) == pytest.approx(0.5)

    class _ExtremeCrossEncoder:
        def predict(self, pairs: Any) -> list[float]:
            return [-1000.0, 1000.0, float("nan"), float("-inf"), -12.0]

    bge_rr = BGEReranker(cfg.rag.reranker, model=_ExtremeCrossEncoder())
    ranked = bge_rr.rerank(
        "kiểm thử cực trị",
        [(f"c{i}", f"đoạn {i}") for i in range(5)],
        top_k=5,
    )
    assert ranked[0] == ("c1", 1.0)
    assert all(math.isfinite(sc) and 0.0 <= sc <= 1.0 for _, sc in ranked)
    scores_by_id = dict(ranked)
    assert scores_by_id["c0"] == 0.0
    assert scores_by_id["c2"] == 0.0
    assert scores_by_id["c3"] == 0.0
    assert scores_by_id["c4"] < 1e-4

    # Kiểm chứng _build_cross_encoder_kwargs truyền Identity cho cả v4+ và v2/v3
    sentinel_identity = object()

    class _CrossEncoderV4:
        def __init__(
            self, model_name: str, *, device: str | None = None, activation_fn: Any = None
        ) -> None:
            pass

    class _CrossEncoderV3:
        def __init__(
            self,
            model_name: str,
            *,
            device: str | None = None,
            default_activation_function: Any = None,
        ) -> None:
            pass

    kw_v4 = BGEReranker._build_cross_encoder_kwargs(
        _CrossEncoderV4, apply_sigmoid=True, device="cuda", identity_fn=sentinel_identity
    )
    assert kw_v4 == {"device": "cuda", "activation_fn": sentinel_identity}
    kw_v3 = BGEReranker._build_cross_encoder_kwargs(
        _CrossEncoderV3, apply_sigmoid=True, device="cpu", identity_fn=sentinel_identity
    )
    assert kw_v3 == {"device": "cpu", "default_activation_function": sentinel_identity}
    kw_off = BGEReranker._build_cross_encoder_kwargs(
        _CrossEncoderV4, apply_sigmoid=False, device="cpu", identity_fn=sentinel_identity
    )
    assert kw_off == {"device": "cpu"}

    # Reranker trả điểm âm thuần (apply_sigmoid=False) -> kích hoạt Early Abstention không crash
    raw_neg_cfg = cfg.model_copy(
        update={
            "rag": cfg.rag.model_copy(
                update={"reranker": cfg.rag.reranker.model_copy(update={"apply_sigmoid": False})}
            )
        }
    )

    class _NegRawCrossEncoder:
        def predict(self, pairs: Any) -> list[float]:
            return [-5.5 for _ in pairs]

    with SQLiteParentDocstore(tmp_path / "neg_rr.db") as docstore:
        parsed = DoclingDocumentParser(raw_neg_cfg.rag.docling).parse_markdown_text(
            "### Điều 1\nNội dung kiểm thử điểm âm.", doc_id="neg_doc"
        )
        chunked = ParentChildChunker(raw_neg_cfg.rag.chunking, docstore=docstore).chunk(parsed)
        retriever = Combo1HybridRetriever(
            raw_neg_cfg,
            docstore=docstore,
            embedder=MockDenseEmbedder(embedding_dim=64),
            vector_store=InMemoryQdrantChildStore(),
            reranker=BGEReranker(raw_neg_cfg.rag.reranker, model=_NegRawCrossEncoder()),
        )
        retriever.index_chunked_documents([chunked])
        out_neg = retriever.retrieve("kiểm thử điểm âm", mode="hybrid_rerank")
        assert out_neg.top_rerank_score == pytest.approx(-5.5)
        assert out_neg.early_abstention_triggered is True
        assert out_neg.parents == []

    # --- 5b. RealDoclingConverter.convert_to_pages(): đa trang & fallback TypeError ---
    dummy_pdf = tmp_path / "sample.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4 dummy")

    class _MultiPageDoc:
        def __init__(self) -> None:
            self.pages: dict[int, object] = {2: object(), 1: object()}

        def export_to_markdown(self, *, page_no: int | None = None) -> str:
            if page_no == 1:
                return unicodedata.normalize("NFD", "### Điều 1\nNội dung trang một.")
            if page_no == 2:
                return unicodedata.normalize("NFD", "### Điều 2\nNội dung trang hai.")
            return "full"

    conv_multi = RealDoclingConverter(cfg.rag.docling)
    conv_multi._converter = SimpleNamespace(
        convert=lambda _p: SimpleNamespace(document=_MultiPageDoc())
    )
    parsed_multi = DoclingDocumentParser(cfg.rag.docling, converter=conv_multi).parse_file(
        dummy_pdf, doc_id="multi_pdf"
    )
    assert [p.page_no for p in parsed_multi.pages] == [1, 2]
    assert all(unicodedata.is_normalized("NFC", p.text) for p in parsed_multi.pages)
    assert parsed_multi.page_for_char_offset(parsed_multi.pages[1].start_char) == 2

    class _LegacyDoc:
        def __init__(self) -> None:
            self.pages: dict[int, object] = {1: object(), 2: object()}

        def export_to_markdown(self) -> str:
            return unicodedata.normalize("NFD", "# Toàn văn bản cũ\nKhông nhận tham số page_no.")

    conv_legacy = RealDoclingConverter(cfg.rag.docling)
    conv_legacy._converter = SimpleNamespace(
        convert=lambda _p: SimpleNamespace(document=_LegacyDoc())
    )
    pages_legacy = conv_legacy.convert_to_pages(dummy_pdf)
    assert len(pages_legacy) == 1
    assert pages_legacy[0][0] == 1
    assert unicodedata.is_normalized("NFC", pages_legacy[0][1])

    # --- 5c. Thực thi thật CLI qlora_train.main(--mode prepare) & build_vlsp_index.main() ---
    qlora_out_dir = tmp_path / "qlora_cli_out"
    tiny_viquad = cfg.resolve_path(cfg.base.paths.tiny_viquad_path)
    rc_qlora = qlora_main(
        [
            "--mode",
            "prepare",
            "--config-dir",
            str(configs_dir),
            "--dataset-source",
            "viquad_json",
            "--dataset-path",
            str(tiny_viquad),
            "--output-dir",
            str(qlora_out_dir),
        ]
    )
    assert rc_qlora == 0
    sft_file = qlora_out_dir / "qlora_sft.jsonl"
    assert sft_file.is_file()
    sft_lines = [json.loads(ln) for ln in sft_file.read_text(encoding="utf-8").splitlines()]
    assert len(sft_lines) == 10

    in_docs_jsonl = tmp_path / "vlsp_input_docs.jsonl"
    cli_md = "# Luật mẫu VLSP CLI\n\n### Điều 1\nKhoản 1. Quy định thử nghiệm CLI."
    doc_obj = ParsedDoclingDocument(
        doc_id="61_2024_QH15",
        title="Luật mẫu VLSP CLI",
        markdown_content=cli_md,
        pages=[
            DoclingPage(
                page_no=1,
                text=cli_md,
                has_table=False,
                start_char=0,
                end_char=len(cli_md),
            )
        ],
        has_tables=False,
        parser_backend="markdown_native",
    )
    in_docs_jsonl.write_text(
        json.dumps(doc_obj.model_dump(mode="json"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    cli_db = tmp_path / "cli_docstore.db"
    cli_bm25 = tmp_path / "cli_bm25.json"
    cli_export = tmp_path / "cli_export.jsonl"
    rc_vlsp = build_vlsp_main(
        [
            "--config-dir",
            str(configs_dir),
            "--source",
            "jsonl",
            "--jsonl-path",
            str(in_docs_jsonl),
            "--embedder",
            "mock",
            "--reranker",
            "mock",
            "--qdrant-backend",
            "memory",
            "--docstore-path",
            str(cli_db),
            "--bm25-index-path",
            str(cli_bm25),
            "--export-jsonl-path",
            str(cli_export),
        ]
    )
    assert rc_vlsp == 0
    assert cli_db.is_file()
    assert cli_bm25.is_file()
    assert cli_export.is_file()
    with SQLiteParentDocstore(cli_db) as verify_db:
        assert verify_db.count() >= 1

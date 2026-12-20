"""Bộ kiểm thử hồi quy xác nhận toàn bộ 16 phát hiện Senior Code Review đã được sửa triệt để."""

from __future__ import annotations

import asyncio
import json
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.service import QAService
from app.ui import create_ui_app
from src.config import load_config
from src.evaluation.retrieval_eval import target_matches_haystack
from src.extractive.dataset import ExtractiveFeature
from src.extractive.predictor import FeatureLogits, postprocess_extractive_predictions
from src.extractive.trainer import resolve_eval_threshold
from src.generation.llm_client import OpenAICompatibleAsyncLLMClient
from src.generation.qlora_train import _build_sft_config_kwargs, _build_sft_trainer_kwargs
from src.ingestion.hf_datasets import parse_vlsp_qa_row, vlsp_samples_to_retrieval_cases
from src.ingestion.parent_child_chunker import Combo1ChildChunk
from src.ingestion.text_norm import create_word_segmenter
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.qdrant_store import InMemoryQdrantChildStore, QdrantChildStore


def test_docker_pyproject_config_alignment_and_a100_bf16_override(
    configs_dir: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pyproject = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = pyproject["project"]["dependencies"]
    assert any(d.startswith("httpx") for d in core_deps)
    assert any(d.startswith("numpy") for d in core_deps)
    assert any(
        d.startswith("qdrant-client")
        for d in pyproject["project"]["optional-dependencies"]["docker"]
    )

    dockerfile = (project_root / "Dockerfile").read_text(encoding="utf-8")
    assert "README.md" in dockerfile
    assert "--no-install-project" in dockerfile
    assert "--extra app --extra docker" in dockerfile

    # Đồng nhất cấu hình retrieval.yaml và rag.yaml
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    assert cfg.retrieval.qdrant.local_path == cfg.rag.qdrant.local_path
    assert cfg.retrieval.ingestion.parent_chunk_size == cfg.rag.chunking.parent_chunk_size

    # APP_ENV=colab_a100 tự bật bfloat16 cho cả Extractive QA và QLoRA
    monkeypatch.setenv("APP_ENV", "colab_a100")
    cfg_a100 = load_config(configs_dir, project_root=project_root, use_env_overrides=True)
    assert cfg_a100.extractive.training.fp16 is False
    assert cfg_a100.extractive.training.bf16 is True
    assert cfg_a100.generation.qlora.bnb_4bit_compute_dtype == "bfloat16"


def test_extractive_eval_threshold_no_test_leakage_and_nan_logit_guard(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # 1. Checkpoint có sẵn threshold.json -> nạp đúng ngưỡng validation, KHÔNG tune lại trên test
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "threshold.json").write_text(
        json.dumps({"best_threshold": -1.35}),
        encoding="utf-8",
    )
    thr, should_tune, src = resolve_eval_threshold(
        cfg,
        checkpoint=str(ckpt_dir),
        eval_split="test",
    )
    assert thr == pytest.approx(-1.35)
    assert should_tune is False
    assert src == "checkpoint_threshold_json"

    # 2. Chấm test split ngay cả khi chưa có threshold.json -> tuyệt đối không tune bằng nhãn test
    thr_test, tune_test, src_test = resolve_eval_threshold(cfg, eval_split="test")
    assert thr_test == cfg.extractive.no_answer.threshold
    assert tune_test is False
    assert src_test == "config_default"

    # 3. Validation split không có threshold.json -> cho phép tune ngưỡng
    _, tune_val, src_val = resolve_eval_threshold(cfg, eval_split="validation")
    assert tune_val is True
    assert src_val == "tuned_on_eval_split"

    # 4. Logit chứa NaN từ FP16 không làm sập hay sai thứ hạng span ứng viên
    feat = ExtractiveFeature(
        example_id="nan-01",
        feature_index=0,
        input_ids=[0, 10, 2, 2, 11, 12, 2],
        attention_mask=[1] * 7,
        offset_mapping=[None, None, None, None, (0, 6), (7, 15), None],
        cls_index=0,
        context_text="Hà Nội là thủ đô.",
    )
    logits = FeatureLogits(
        start_logits=[0.1, float("nan"), 0.0, 0.0, 4.5, 0.2, float("nan")],
        end_logits=[0.1, float("nan"), 0.0, 0.0, 4.2, 0.3, float("nan")],
    )
    preds = postprocess_extractive_predictions(
        [feat], [logits], cfg.extractive.model, no_answer_threshold=0.0
    )
    assert preds["nan-01"].is_unanswerable is False
    assert preds["nan-01"].answer == "Hà Nội"


def test_vlsp_word_boundary_and_composite_law_article_target_matching() -> None:
    # Biên chữ-số tiếng Việt: Điều 1 KHÔNG ĐƯỢC khớp nhầm Điều 10 / Điều 15 / Điều 1a
    assert target_matches_haystack("Điều 1", "Chương I > Điều 1. Phạm vi vlsp_doc") is True
    assert target_matches_haystack("Điều 1", "Chương I > Điều 10. Quy định vlsp_doc") is False
    assert target_matches_haystack("Điều 1", "Chương I > Điều 15 vlsp_doc") is False
    assert target_matches_haystack("Điều 1", "Chương I > Điều 1a vlsp_doc") is False

    # Nhãn tổ hợp số hiệu luật + Điều chống false positive chéo luật trên corpus đa văn bản
    qa_sample = parse_vlsp_qa_row(
        {
            "text": (
                "<|im_start|>user\nTheo Luật 61/2024/QH15, Điều 64 quy định gì?<|im_end|>\n"
                "<|im_start|>assistant\nCăn cứ Điều 64 Luật 61/2024/QH15, đóng đủ 15 năm.<|im_end|>"
            )
        },
        index=0,
    )
    assert qa_sample is not None
    cases = vlsp_samples_to_retrieval_cases([qa_sample])
    assert cases[0].relevant_targets == ["61/2024/QH15::Điều 64"]

    assert (
        target_matches_haystack("61/2024/QH15::Điều 64", "Chương IV > Điều 64 vlsp_61_2024_QH15")
        is True
    )
    assert (
        target_matches_haystack("61/2024/QH15::Điều 64", "Chương IV > Điều 64 vlsp_58_2014_QH13")
        is False
    )
    assert (
        target_matches_haystack("61/2024/QH15::Điều 64", "Chương IV > Điều 640 vlsp_61_2024_QH15")
        is False
    )

    # Câu trả lời trích >= 2 văn bản luật KHÔNG ghép nhầm luật đầu tiên cho Điều của luật thứ hai
    multi_law_sample = parse_vlsp_qa_row(
        {
            "text": (
                "<|im_start|>user\nSo sánh Điều 10 Luật 61/2024/QH15 và Điều 5 Luật 45/2019/QH14?"
                "<|im_end|>\n"
                "<|im_start|>assistant\nTheo Điều 10 Luật 61/2024/QH15 và Điều 5 Luật 45/2019/QH14."
                "<|im_end|>"
            )
        },
        index=1,
    )
    assert multi_law_sample is not None
    multi_cases = vlsp_samples_to_retrieval_cases([multi_law_sample])
    assert multi_cases[0].relevant_targets == ["61/2024/QH15", "45/2019/QH14"]


def test_bm25_and_inmemory_qdrant_concurrent_read_write_and_qdrant_close(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    seg = create_word_segmenter(cfg.base.nlp, project_root=project_root)

    def _make_chunks(prefix: str, count: int) -> list[Combo1ChildChunk]:
        return [
            Combo1ChildChunk(
                chunk_id=f"{prefix}:c{i}",
                parent_id=f"{prefix}:p{i}",
                doc_id=prefix,
                text=f"Điều {i}. Sinh viên được hưởng học bổng loại Xuất sắc {i}%.",
                hierarchy_path=f"Điều {i}",
                page_no=1,
                has_table=False,
                char_offset_in_parent=0,
                start_char=0,
                end_char=48,
            )
            for i in range(count)
        ]

    bm25 = BM25Retriever(cfg.rag.bm25, cfg.base.nlp, segmenter=seg)
    store = InMemoryQdrantChildStore(distance="Cosine")
    initial = _make_chunks("doc0", 6)
    bm25.fit(initial)
    store.upsert_children(initial, [[1.0, 0.0, 0.0, 0.0] for _ in initial])

    def _writer(step: int) -> None:
        batch = _make_chunks(f"doc{step}", 5 + (step % 4))
        bm25.fit(batch)
        store.delete_by_doc_id(f"doc{step - 1}")
        store.upsert_children(batch, [[1.0, 0.1 * (step % 3), 0.0, 0.0] for _ in batch])

    def _reader(_step: int) -> int:
        b_hits = bm25.search("học bổng Xuất sắc")
        d_hits = store.search([1.0, 0.0, 0.0, 0.0], top_k=3)
        return len(b_hits) + len(d_hits)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = []
        for i in range(1, 25):
            futs.append(pool.submit(_writer, i))
            futs.append(pool.submit(_reader, i))
        for fut in futs:
            fut.result()

    # BM25 save ghi định dạng compact JSON (1 dòng thay vì indent=2)
    saved_bm25 = bm25.save(tmp_path / "compact_bm25.json")
    assert len(saved_bm25.read_text(encoding="utf-8").splitlines()) == 1
    reloaded = BM25Retriever.load(saved_bm25, cfg.rag.bm25, cfg.base.nlp, segmenter=seg)
    assert reloaded.size == bm25.size

    # QdrantChildStore.close() tôn trọng ownership: không đóng client tiêm ngoài trừ khi force=True
    closed = {"ext": 0, "owned": 0}

    class _ExtClient:
        def close(self) -> None:
            closed["ext"] += 1

    class _OwnedClient:
        def close(self) -> None:
            closed["owned"] += 1

    qstore_ext = QdrantChildStore(cfg.rag.qdrant, embedding_dim=4, client=_ExtClient())
    qstore_ext.close()
    assert closed["ext"] == 0 and qstore_ext._client is not None
    qstore_ext.close(force=True)
    assert closed["ext"] == 1 and qstore_ext._client is None

    qstore_owned = QdrantChildStore(cfg.rag.qdrant, embedding_dim=4)
    qstore_owned._client = _OwnedClient()
    qstore_owned.close()
    assert closed["owned"] == 1 and qstore_owned._client is None


def test_service_restart_hydration_atomic_reingest_colab_llm_and_sync_query_mode(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    db_path = tmp_path / "persisted.db"

    # 1. Nạp tài liệu rồi đóng QAService, mở lại instance mới (kể cả khi Qdrant còn 1 phần vector)
    svc1 = QAService(cfg, docstore_path=db_path, load_default_tiny_doc=False)
    try:
        svc1.ingest_document(
            "doc_persist",
            "Quy định nội trú",
            "### Điều 1\nKhoản 1. Sinh viên nội trú đóng lệ phí 450000 đồng mỗi tháng.",
        )
        svc1.ingest_document(
            "doc_persist_2",
            "Quy định thư viện",
            "### Điều 1\nKhoản 1. Thư viện mở cửa lúc 7 giờ sáng hằng ngày.",
        )
    finally:
        svc1.close()

    partial_store = InMemoryQdrantChildStore(distance="Cosine")
    # Giả lập Qdrant chỉ còn lại 1 chunk (< tổng số chunk trong SQLite)
    partial_store.upsert_children(
        [
            Combo1ChildChunk(
                chunk_id="doc_persist:p0000:c000",
                parent_id="doc_persist:p0000",
                doc_id="doc_persist",
                text="Sinh viên nội trú",
                hierarchy_path="Điều 1",
                page_no=1,
                has_table=False,
                char_offset_in_parent=0,
                start_char=0,
                end_char=17,
            )
        ],
        [[1.0] + [0.0] * (cfg.rag.dense.embedding_dim - 1)],
    )
    svc2 = QAService(
        cfg,
        docstore_path=db_path,
        vector_store=partial_store,
        load_default_tiny_doc=False,
    )
    try:
        docs = svc2.list_documents()
        assert {d.doc_id for d in docs} == {"doc_persist", "doc_persist_2"}
        assert partial_store.count() >= 2
        ans = svc2.answer("Sinh viên nội trú đóng lệ phí bao nhiêu tiền?")
        assert ans.is_abstained is False
        assert "450000 đồng" in ans.answer
    finally:
        svc2.close()

    # 2. Re-ingest gặp lỗi ở embedder -> không xóa mất dữ liệu bản cũ trong SQLite/BM25
    class _FailOnSecondEmbed:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def embedding_dim(self) -> int:
            return 4

        def embed_documents(self, texts: Any) -> list[list[float]]:
            self.calls += 1
            if self.calls >= 2:
                raise RuntimeError("embedder timeout")
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    svc_atomic = QAService(
        cfg,
        docstore_path=tmp_path / "atomic.db",
        embedder=_FailOnSecondEmbed(),
        load_default_tiny_doc=False,
    )
    try:
        svc_atomic.ingest_document("d1", "Bản 1", "### Điều 1\nNội dung bản 1 an toàn.")
        with pytest.raises(RuntimeError, match="embedder timeout"):
            svc_atomic.ingest_document("d1", "Bản 2", "### Điều 1\nNội dung bản 2 bị lỗi.")
        # Bản 1 vẫn nguyên vẹn trong SQLite và RAM
        assert svc_atomic.get_document("d1").title == "Bản 1"
        assert svc_atomic.docstore.count() == 1
    finally:
        svc_atomic.close()

    # 3. Colab env có LLM_API_KEY -> tự động dùng OpenAICompatibleAsyncLLMClient (không bỏ qua)
    monkeypatch.setenv("APP_ENV", "colab_t4")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "gsk_test_dummy_key")
    cfg_colab = load_config(configs_dir, project_root=project_root, use_env_overrides=True)
    svc_colab = QAService(
        cfg_colab,
        docstore_path=tmp_path / "colab_llm.db",
        load_default_tiny_doc=False,
    )
    try:
        assert isinstance(svc_colab.llm_client, OpenAICompatibleAsyncLLMClient)
    finally:
        svc_colab.close()

    # 4. POST /api/v1/query tôn trọng `mode` + app/ui.py dùng pooled AsyncClient trong lifespan
    svc_mode = QAService(cfg, docstore_path=tmp_path / "mode_sync.db", load_default_tiny_doc=True)
    try:
        api_app = create_app(svc_mode)
        api_client = TestClient(api_app)
        q_fact = (
            "Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần "
            "là bao nhiêu ngày làm việc?"
        )
        r_rag = api_client.post("/api/v1/query", json={"question": q_fact, "mode": "rag_only"})
        assert r_rag.status_code == 200
        assert r_rag.json()["route"] == "rag"
        assert r_rag.json()["routing_reason"] == "forced_rag_only"

        r_ext = api_client.post(
            "/api/v1/query", json={"question": q_fact, "mode": "extractive_only"}
        )
        assert r_ext.status_code == 200
        assert r_ext.json()["route"] == "extractive"
        assert r_ext.json()["routing_reason"] == "forced_extractive_only"

        ui_app = create_ui_app(
            cfg=cfg,
            api_base_url="http://testserver",
            transport=httpx.ASGITransport(app=api_app),
        )
        with TestClient(ui_app) as ui_client:
            assert ui_client.get("/health").status_code == 200
            assert ui_client.get("/api/documents").status_code == 200
            # Kiểm chứng SSE qua pooled AsyncClient trong lifespan của ui.py
            sse_resp = ui_client.post(
                "/api/v1/query/stream",
                json={"question": q_fact, "mode": "extractive_only"},
            )
            assert sse_resp.status_code == 200
            assert "event: done" in sse_resp.text

        # Kiểm chứng CascadeSmartRouter.astream_events hỗ trợ mode & phục hồi khi LLM lỗi
        async def _collect_mode_sse() -> list[tuple[str, dict[str, Any]]]:
            return [ev async for ev in svc_mode.router.astream_events(q_fact, mode="rag_only")]

        rag_evs = asyncio.run(_collect_mode_sse())
        assert rag_evs[-1][0] == "done"
        assert rag_evs[-1][1]["route"] == "rag"
        assert rag_evs[-1][1]["routing_reason"] == "forced_rag_only"

        class _BoomLLM:
            async def acomplete(self, messages: Any, generator_cfg: Any) -> str:
                raise RuntimeError("llm exploded")

            async def astream(self, messages: Any, generator_cfg: Any) -> Any:
                raise RuntimeError("llm exploded")
                yield ""  # pragma: no cover

        orig_llm = svc_mode.router.llm_client
        svc_mode.router.llm_client = _BoomLLM()
        try:

            async def _collect_err_sse() -> list[tuple[str, dict[str, Any]]]:
                return [ev async for ev in svc_mode.router.astream_events(q_fact, mode="rag_only")]

            err_evs = asyncio.run(_collect_err_sse())
            assert err_evs[-1][0] == "done"
            assert err_evs[-1][1]["route"] == "abstain"
            assert err_evs[-1][1]["routing_reason"] == "llm_stream_error"
            assert "llm exploded" in err_evs[-1][1]["error"]

            # Kiểm chứng nhánh đồng bộ aanswer() cũng phục hồi an toàn thay vì nổ 500
            err_sync = asyncio.run(svc_mode.router.aanswer(q_fact, mode="rag_only"))
            assert err_sync.route == "abstain"
            assert err_sync.is_abstained is True
            assert err_sync.routing_reason == "llm_stream_error"
        finally:
            svc_mode.router.llm_client = orig_llm

        # Kiểm chứng app/ui.py trả HTTP 502 sạch (không nổ 500) khi API backend bị ngắt kết nối
        class _DownTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                raise httpx.ConnectError("backend down", request=request)

        down_ui = create_ui_app(
            cfg=cfg,
            api_base_url="http://offline-api:8000",
            transport=_DownTransport(),
        )
        with TestClient(down_ui) as down_client:
            r_health_down = down_client.get("/health")
            assert r_health_down.status_code == 502
            r_sse_down = down_client.post(
                "/api/v1/query/stream",
                json={"question": q_fact, "mode": "auto_router"},
            )
            assert r_sse_down.status_code == 502
    finally:
        svc_mode.close()


def test_qlora_trl_signature_compat_and_notebooks_colab_hardening(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # 1. Tương thích trl 0.12-0.14 (max_seq_length + tokenizer) và trl >= 0.15 (max_length)
    class _SFTConfigOld:
        def __init__(self, *, max_seq_length: int = 1024, **kwargs: Any) -> None:
            pass

    class _SFTConfigNew:
        def __init__(self, *, max_length: int = 1024, **kwargs: Any) -> None:
            pass

    class _SFTTrainerOld:
        def __init__(self, *, tokenizer: Any = None, **kwargs: Any) -> None:
            pass

    class _SFTTrainerNew:
        def __init__(self, *, processing_class: Any = None, **kwargs: Any) -> None:
            pass

    old_cfg_kw = _build_sft_config_kwargs(
        _SFTConfigOld, cfg=cfg, target_dir=tmp_path, overfit_only=False
    )
    new_cfg_kw = _build_sft_config_kwargs(
        _SFTConfigNew, cfg=cfg, target_dir=tmp_path, overfit_only=False
    )
    assert "max_seq_length" in old_cfg_kw and "max_length" not in old_cfg_kw
    assert "max_length" in new_cfg_kw and "max_seq_length" not in new_cfg_kw

    old_tr_kw = _build_sft_trainer_kwargs(
        _SFTTrainerOld,
        model=None,
        sft_args=None,
        train_dataset=None,
        peft_config=None,
        tokenizer="tok",
    )
    new_tr_kw = _build_sft_trainer_kwargs(
        _SFTTrainerNew,
        model=None,
        sft_args=None,
        train_dataset=None,
        peft_config=None,
        tokenizer="tok",
    )
    assert old_tr_kw["tokenizer"] == "tok" and "processing_class" not in old_tr_kw
    assert new_tr_kw["processing_class"] == "tok" and "tokenizer" not in new_tr_kw

    # 2. Kiểm chứng scripts/smoke_test.sh & 4 Colab notebooks đã vá sạch các lỗi triển khai
    smoke_text = (project_root / "scripts" / "smoke_test.sh").read_text(encoding="utf-8")
    assert "SMOKE_PYTHON" in smoke_text

    for nb_name in (
        "00_run_all_colab.ipynb",
        "01_train_extractive_colab.ipynb",
        "02_train_qlora_colab.ipynb",
        "03_build_vlsp_rag_eval_colab.ipynb",
    ):
        nb_text = (project_root / "notebooks" / nb_name).read_text(encoding="utf-8")
        assert 'Path("qdrant_local")' not in nb_text
        if nb_name in ("00_run_all_colab.ipynb", "03_build_vlsp_rag_eval_colab.ipynb"):
            assert "vn_qa_rag_api.log" in nb_text
            assert "with api_log_path.open" in nb_text
            assert "src_qdrant.resolve() != drive_qdrant.resolve()" in nb_text
        if nb_name in ("00_run_all_colab.ipynb", "02_train_qlora_colab.ipynb"):
            assert "assert HAS_GPU" in nb_text

"""Bộ kiểm thử hồi quy xác nhận toàn bộ 16 phát hiện Senior Code Review đã được sửa triệt để."""

from __future__ import annotations

import asyncio
import inspect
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
from src.evaluation import rag_eval, retrieval_eval
from src.evaluation.retrieval_eval import target_matches_haystack
from src.extractive import trainer
from src.extractive.dataset import (
    AnswerSpan,
    ExtractiveExample,
    ExtractiveFeature,
    WhitespaceSubwordTokenizer,
    build_extractive_features,
)
from src.extractive.model import HFExtractiveModel
from src.extractive.predictor import FeatureLogits, postprocess_extractive_predictions
from src.extractive.trainer import resolve_eval_threshold
from src.generation.citation_verifier import (
    compute_grounding_support,
    is_money_query,
    is_strict_quantity_query,
    normalize_vietnamese_number_token,
)
from src.generation.generator import OpenAICompatibleLLMBackend
from src.generation.llm_client import ChatMessage, OpenAICompatibleAsyncLLMClient
from src.generation.prompting import PromptBundle
from src.generation.qlora_train import (
    _build_sft_config_kwargs,
    _build_sft_trainer_kwargs,
    load_vlsp_qa_jsonl,
    resolve_sft_records,
)
from src.generation.router import (
    HFCheckpointExtractiveReader,
    SmokeHeuristicExtractiveReader,
    resolve_default_extractive_reader,
)
from src.ingestion.build_vlsp_index import build_vlsp_combo1_index
from src.ingestion.chunker import ChildChunk, chunk_document
from src.ingestion.hf_datasets import (
    parse_vlsp_legal_corpus_row,
    parse_vlsp_qa_row,
    vlsp_samples_to_retrieval_cases,
)
from src.ingestion.parent_child_chunker import Combo1ChildChunk
from src.ingestion.parser import Document, SectionMetadata
from src.ingestion.text_norm import create_word_segmenter
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense import InMemoryVectorStore, QdrantVectorStore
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
        assert "resolve_runner_python" in nb_text
        assert "PYTHONIOENCODING" in nb_text
        if nb_name in ("00_run_all_colab.ipynb", "03_build_vlsp_rag_eval_colab.ipynb"):
            assert "vn_qa_rag_api.log" in nb_text
            assert "with api_log_path.open" in nb_text
            assert "src_qdrant.resolve() != drive_qdrant.resolve()" in nb_text
        if nb_name in ("00_run_all_colab.ipynb", "02_train_qlora_colab.ipynb"):
            assert "assert HAS_GPU" in nb_text


def test_pass3_seven_senior_review_fixes(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    seg = create_word_segmenter(cfg.base.nlp, project_root=project_root)

    # 1. Chuẩn hóa số học tiếng Việt: 450.000 == 450000, 1.800.000 == 1800000, 3,60 == 3,6
    assert normalize_vietnamese_number_token("450.000") == "450000"
    assert normalize_vietnamese_number_token("1.800.000") == "1800000"
    assert normalize_vietnamese_number_token("3,60") == "3,6"
    assert normalize_vietnamese_number_token("3.60") == "3,6"
    assert normalize_vietnamese_number_token("0.125") == "0,125"
    assert normalize_vietnamese_number_token("1.250,50") == "1250,5"
    assert normalize_vietnamese_number_token("120,0%") == "120%"

    src_money = [
        "Lệ phí nội trú là 450.000 đồng/tháng; mức trần 1.800.000 đồng; điểm TB từ 3,60 trở lên."
    ]
    sup_ok, bad_ok = compute_grounding_support(
        "Lệ phí nội trú là 450000 đồng, mức trần 1800000 đồng và điểm TB từ 3,6 trở lên [1].",
        src_money,
        segmenter=seg,
    )
    assert bad_ok == []
    assert sup_ok >= 0.7

    _, bad_fake = compute_grounding_support(
        "Lệ phí nội trú là 950.000 đồng [1].",
        src_money,
        segmenter=seg,
    )
    assert bad_fake == ["950000"]

    # 2 & 3. build_vlsp_combo1_index lưu đủ bảng `documents` + Reranker nhận đủ `hierarchy_path`
    vlsp_doc = parse_vlsp_legal_corpus_row(
        {
            "metadata": {"Id": 101, "DocIdentity": "61/2024/QH15", "DocName": "Luật BHXH 2024"},
            "chunks": [
                {
                    "chương": "Chương IV",
                    "điều": "Điều 64",
                    "nội dung": (
                        "1. Người lao động đóng bảo hiểm xã hội đủ 15 năm được hưởng lương hưu."
                    ),
                }
            ],
        },
        repo_id=cfg.base.datasets.legal_corpus.hf_repo_id,
    )
    assert vlsp_doc is not None

    vlsp_db = tmp_path / "vlsp_demo" / "docstore.db"
    vlsp_bm25 = tmp_path / "vlsp_demo" / "bm25_index.json"
    vlsp_jsonl = tmp_path / "vlsp_demo" / "vlsp_docs.jsonl"
    seen_rerank_passages: list[str] = []

    class _SpyReranker:
        def rerank(self, query: str, passages: Any, *, top_k: int) -> list[tuple[str, float]]:
            for _, p_text in passages:
                seen_rerank_passages.append(p_text)
            return [(pid, 0.88 if "Điều 64" in p_text else 0.05) for pid, p_text in passages][
                :top_k
            ]

    retriever, _ = build_vlsp_combo1_index(
        cfg,
        [vlsp_doc],
        docstore_path=vlsp_db,
        bm25_index_path=vlsp_bm25,
        export_jsonl_path=vlsp_jsonl,
        reranker=_SpyReranker(),
    )
    try:
        ret_out = retriever.retrieve("Điều 64 quy định đóng bao nhiêu năm?", mode="hybrid_rerank")
        assert ret_out.early_abstention_triggered is False
        assert any("Điều 64" in p for p in seen_rerank_passages)
        assert len(ret_out.parents) == 1
    finally:
        retriever.docstore.close()

    # Khởi tạo QAService qua biến môi trường DOCSTORE_PATH & BM25_INDEX_PATH như trên Colab Demo
    monkeypatch.setenv("DOCSTORE_PATH", str(vlsp_db))
    monkeypatch.setenv("BM25_INDEX_PATH", str(vlsp_bm25))
    cfg_hydrated = load_config(configs_dir, project_root=project_root, use_env_overrides=True)
    svc_vlsp = QAService(cfg_hydrated, load_default_tiny_doc=False)
    try:
        hydrated_docs = svc_vlsp.list_documents()
        assert [d.doc_id for d in hydrated_docs] == ["vlsp_61_2024_QH15"]
        ans_vlsp = svc_vlsp.answer("Theo Điều 64 người lao động đóng bảo hiểm bao nhiêu năm?")
        assert ans_vlsp.is_abstained is False
        assert "15 năm" in ans_vlsp.answer
    finally:
        svc_vlsp.close()

    # 4. LLM Client an toàn với `delta: null`, `choices: []`, heartbeat rỗng & `content: null`
    sse_frames = (
        "data:\n\n"
        'data: {"choices": [{"delta": {"content": "Đủ 15 "}}]}\n\n'
        'data: {"choices": [{"delta": {"content": "năm [1]."}}]}\n\n'
        'data: {"choices": [{"delta": null, "finish_reason": "stop"}]}\n\n'
        'data: {"choices": [], "usage": {"total_tokens": 12}}\n\n'
        "data: [DONE]\n\n"
    )

    def _async_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body.get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_frames.encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": None}}]},
        )

    async def _exercise_async_llm() -> tuple[str, str]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_async_handler)) as hc:
            client = OpenAICompatibleAsyncLLMClient(
                base_url="http://mock-llm/v1",
                http_client=hc,
            )
            msgs = [
                ChatMessage(role="system", content="Trợ lý"),
                ChatMessage(role="user", content="Câu hỏi?"),
            ]
            streamed = "".join(
                [tok async for tok in client.astream(msgs, cfg.generation.generator)]
            )
            null_comp = await client.acomplete(msgs, cfg.generation.generator)
            return streamed, null_comp

    streamed_out, null_comp_out = asyncio.run(_exercise_async_llm())
    assert streamed_out == "Đủ 15 năm [1]."
    assert null_comp_out == ""

    with httpx.Client(transport=httpx.MockTransport(_async_handler)) as sync_hc:
        sync_backend = OpenAICompatibleLLMBackend(
            base_url="http://mock-llm/v1",
            http_client=sync_hc,
        )
        bundle = PromptBundle(
            question="Câu hỏi?",
            system_prompt="Sys",
            user_prompt="User",
            full_prompt="Sys\nUser",
            contexts=[],
        )
        assert "".join(sync_backend.stream_generate(bundle, cfg.generation.generator)) == (
            "Đủ 15 năm [1]."
        )
        assert sync_backend.generate(bundle, cfg.generation.generator) == ""

    # 5. _compute_window_labels dùng được đáp án thứ cấp answers[1] khi answers[0] nằm ở cửa sổ sau
    repeated_ctx = (
        "Mức đóng đủ 15 năm được hưởng chế độ. "
        + ("Nội dung quy định chuyển tiếp bổ sung kéo dài đoạn văn. " * 6)
        + "Người lao động đủ 15 năm tham gia được tính lương hưu."
    )
    first_pos = repeated_ctx.index("15 năm")
    second_pos = repeated_ctx.rindex("15 năm")
    multi_ans_ex = ExtractiveExample(
        id="multi-win-01",
        context=repeated_ctx,
        question="Đóng bao nhiêu năm được hưởng lương hưu?",
        answers=[
            AnswerSpan(text="15 năm", answer_start=second_pos),
            AnswerSpan(text="15 năm", answer_start=first_pos),
        ],
        is_impossible=False,
        plausible_answers=[AnswerSpan(text="15 năm", answer_start=99999)],
    )
    small_model_cfg = cfg.extractive.model.model_copy(
        update={
            "max_length": 40,
            "doc_stride": 10,
            "max_query_length": 12,
            "use_word_segmentation": False,
        }
    )
    feats = build_extractive_features(
        [multi_ans_ex],
        WhitespaceSubwordTokenizer(),
        small_model_cfg,
        is_training=True,
    )
    assert len(feats) >= 2
    # Cửa sổ 0 chứa answers[1] (first_pos) nên phải được gán nhãn span dương thay vì CLS (0, 0)
    assert feats[0].start_position is not None and feats[0].start_position > 0
    assert feats[0].end_position is not None and feats[0].end_position >= feats[0].start_position

    # 6 & 7. Kiểm chứng HFExtractiveModel.predict_logits bọc autocast và app.js an toàn
    pred_src = inspect.getsource(HFExtractiveModel.predict_logits)
    assert "torch.amp.autocast" in pred_src

    app_js = (project_root / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "Array.isArray(docs)" in app_js
    assert "submitIngestBtn.disabled = true" in app_js


def test_pass4_trainer_fallback_tiny_benchmark_chunker_caption_and_dense_lock(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # 1. CLI trainer --mode overfit --allow-numpy-fallback xuất JSON báo cáo thực tế (exit=0)
    rc_overfit = trainer.main(
        [
            "--config-dir",
            str(configs_dir),
            "--mode",
            "overfit",
            "--allow-numpy-fallback",
        ]
    )
    assert rc_overfit == 0
    overfit_stdout = capsys.readouterr().out
    overfit_json = json.loads(overfit_stdout)
    assert overfit_json["passed"] is True
    assert overfit_json["final_loss"] < overfit_json["initial_loss"]
    assert overfit_json["eval_result"]["overall"]["exact"] == 1.0
    assert overfit_json["eval_result"]["overall"]["f1"] == 1.0

    # 2. CLI retrieval_eval --tiny-smoke benchmark đủ 4 cấu hình trên quy chế mẫu
    tiny_eval_dir = tmp_path / "tiny_retrieval_eval"
    rc_bench = retrieval_eval.main(
        [
            "--config-dir",
            str(configs_dir),
            "--tiny-smoke",
            "--output-dir",
            str(tiny_eval_dir),
        ]
    )
    assert rc_bench == 0
    bench_stdout = capsys.readouterr().out
    for mode_name in ("`bm25`", "`dense`", "`hybrid_rrf`", "`hybrid_rerank`"):
        assert mode_name in bench_stdout
    assert list(tiny_eval_dir.glob("retrieval_combo1_*.md"))
    assert list(tiny_eval_dir.glob("retrieval_combo1_*.jsonl"))

    # 3. chunker.py giữ chú thích **Bảng 1: ...** đi cùng bảng khi flush ParentChunk
    tight_ing_cfg = cfg.retrieval.ingestion.model_copy(
        update={
            "parent_chunk_size": 150,
            "parent_chunk_overlap": 20,
            "child_chunk_size": 100,
            "child_chunk_overlap": 15,
        }
    )
    doc_with_caption = Document(
        doc_id="caption_carry_doc",
        title="Quy định học bổng",
        content=(
            "### Điều 5. Học bổng khuyến khích học tập\n"
            "Khoản 1. Sinh viên có kết quả học tập và rèn luyện từ loại Khá trở lên "
            "được xét cấp học bổng theo định mức ngân sách hằng kỳ của nhà trường.\n\n"
            "**Bảng 1: Định mức học bổng theo xếp loại**\n\n"
            "| Xếp loại | GPA tối thiểu | Mức học bổng |\n"
            "| --- | --- | --- |\n"
            "| Xuất sắc | 3.60 | 120% học phí |\n"
            "| Giỏi | 3.20 | 100% học phí |\n"
        ),
    )
    chunked_cap = chunk_document(doc_with_caption, tight_ing_cfg)
    assert len(chunked_cap.parents) >= 2
    table_parents = [p for p in chunked_cap.parents if p.metadata.is_table]
    prose_parents = [p for p in chunked_cap.parents if not p.metadata.is_table]
    assert len(table_parents) == 1
    assert "Bảng 1: Định mức học bổng theo xếp loại" in table_parents[0].text
    assert all("Bảng 1:" not in p.text for p in prose_parents)

    # 4. InMemoryVectorStore an toàn luồng đọc/ghi đồng thời & QdrantVectorStore.close() chuẩn owner
    vstore = InMemoryVectorStore(distance="Cosine")

    def _writer_vec(worker_id: int) -> int:
        batch = [
            ChildChunk(
                chunk_id=f"d:p0:c_{worker_id}_{idx}",
                parent_id="d:p0",
                doc_id="d",
                text=f"Nội dung điều khoản {worker_id} {idx}",
                char_start=0,
                char_end=10,
                metadata=SectionMetadata(doc_id="d"),
            )
            for idx in range(25)
        ]
        vecs = [[1.0, float(idx + 1), 0.5, 0.25] for idx in range(25)]
        return vstore.upsert(batch, vecs)

    def _reader_vec(_: int) -> int:
        total = 0
        for _step in range(30):
            total += len(vstore.search([1.0, 1.0, 0.5, 0.25], top_k=5))
        return total

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_writer_vec, w) for w in range(2)] + [
            pool.submit(_reader_vec, r) for r in range(2)
        ]
        for fut in futs:
            fut.result()
    assert vstore.count() == 50

    closed_counts = {"ext": 0, "owned": 0}

    class _ExtQClient:
        def close(self) -> None:
            closed_counts["ext"] += 1

    class _OwnedQClient:
        def close(self) -> None:
            closed_counts["owned"] += 1

    qv_ext = QdrantVectorStore(cfg.retrieval.qdrant, embedding_dim=4, client=_ExtQClient())
    qv_ext.close()
    assert closed_counts["ext"] == 0
    qv_ext.close(force=True)
    assert closed_counts["ext"] == 1

    qv_owned = QdrantVectorStore(cfg.retrieval.qdrant, embedding_dim=4)
    qv_owned._client = _OwnedQClient()
    qv_owned.close()
    assert closed_counts["owned"] == 1


def test_pass5_extractive_checkpoint_autoload_and_rag_eval_cli(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    seg = create_word_segmenter(cfg.base.nlp, project_root=project_root)

    # 1. HFCheckpointExtractiveReader: tự đọc threshold.json, lazy-load an toàn luồng & trích span
    ckpt_dir = tmp_path / "phobert_ckpt"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "config.json").write_text('{"model_type": "roberta"}', encoding="utf-8")
    (ckpt_dir / "threshold.json").write_text(
        json.dumps({"best_threshold": 0.75}, ensure_ascii=False),
        encoding="utf-8",
    )

    load_calls = {"count": 0}

    class _FakeSpanModel:
        def __init__(self, target_token: str, *, null_bias: float = -3.0) -> None:
            self._target = target_token
            self._null_bias = null_bias

        def predict_logits(self, features: list[ExtractiveFeature]) -> list[FeatureLogits]:
            outs: list[FeatureLogits] = []
            for feat in features:
                n = len(feat.input_ids)
                s_logits = [-5.0] * n
                e_logits = [-5.0] * n
                s_logits[feat.cls_index] = self._null_bias
                e_logits[feat.cls_index] = self._null_bias
                for idx, off in enumerate(feat.offset_mapping):
                    if off is None:
                        continue
                    piece = feat.context_text[off[0] : off[1]]
                    if self._target in piece:
                        s_logits[idx] = 4.0
                        e_logits[idx] = 4.0
                        break
                outs.append(
                    FeatureLogits(
                        start_logits=s_logits,
                        end_logits=e_logits,
                    )
                )
            return outs

    def _loader(
        _cfg: Any,
        _path: str,
        _dev: str | None,
    ) -> tuple[_FakeSpanModel, WhitespaceSubwordTokenizer]:
        load_calls["count"] += 1
        return _FakeSpanModel("15"), WhitespaceSubwordTokenizer()

    reader = HFCheckpointExtractiveReader(
        ckpt_dir,
        cfg,
        segmenter=seg,
        device="cpu",
        loader_fn=_loader,
    )
    assert reader.no_answer_threshold == 0.75
    assert reader.threshold_source == "checkpoint_threshold_json"
    assert load_calls["count"] == 0

    ctx = "Sinh viên phải hoàn thành tối thiểu 15 tín chỉ trong học kỳ chính."
    with ThreadPoolExecutor(max_workers=4) as pool:
        preds = list(
            pool.map(
                lambda i: reader.extract("Tối thiểu bao nhiêu tín chỉ?", ctx, example_id=f"ex_{i}"),
                range(8),
            )
        )
    assert load_calls["count"] == 1
    for pred in preds:
        assert pred.is_unanswerable is False
        assert pred.char_start is not None and pred.char_end is not None
        assert ctx[pred.char_start : pred.char_end] == "15"

    # Khi score_diff > best_threshold (0.75) -> dự đoán No-Answer
    no_ans_reader = HFCheckpointExtractiveReader(
        ckpt_dir,
        cfg,
        segmenter=seg,
        loader_fn=lambda _c, _p, _d: (
            _FakeSpanModel("không_tồn_tại", null_bias=5.0),
            WhitespaceSubwordTokenizer(),
        ),
    )
    no_pred = no_ans_reader.extract("Thủ đô nước Pháp là gì?", ctx, example_id="no_ans_1")
    assert no_pred.is_unanswerable is True
    assert no_pred.answer == ""

    # 2. QAService đọc EXTRACTIVE_CHECKPOINT từ env & báo cáo qua /health (fallback khi trống)
    monkeypatch.setenv("APP_ENV", "local_demo")
    monkeypatch.setenv("EXTRACTIVE_CHECKPOINT", str(ckpt_dir))
    monkeypatch.setenv("EXTRACTIVE_DEVICE", "cpu")
    cfg_ckpt = load_config(configs_dir, project_root=project_root, use_env_overrides=True)
    assert cfg_ckpt.env.extractive_checkpoint == str(ckpt_dir)
    assert cfg_ckpt.env.extractive_device == "cpu"

    # Giả lập môi trường đã cài torch & transformers
    import importlib.util as _imp_util

    orig_find_spec = _imp_util.find_spec
    monkeypatch.setattr(
        _imp_util,
        "find_spec",
        lambda name, *a, **kw: (
            object() if name in {"torch", "transformers"} else orig_find_spec(name, *a, **kw)
        ),
    )
    svc_ckpt = QAService(
        cfg_ckpt,
        docstore_path=tmp_path / "ckpt_demo.db",
        load_default_tiny_doc=False,
    )
    try:
        assert isinstance(svc_ckpt.extractive_reader, HFCheckpointExtractiveReader)
        health = svc_ckpt.health_info()
        assert health["models"]["extractive_backend"] == "HFCheckpointExtractiveReader"
        assert health["models"]["extractive_checkpoint"] == str(ckpt_dir)
        assert health["models"]["extractive_threshold"] == 0.75
    finally:
        svc_ckpt.close()

    # Thư mục checkpoint rỗng (chưa train) -> fallback an toàn về SmokeHeuristicExtractiveReader
    empty_ckpt = tmp_path / "empty_ckpt"
    empty_ckpt.mkdir()
    fallback_reader = resolve_default_extractive_reader(
        cfg_ckpt, segmenter=seg, checkpoint_path=empty_ckpt
    )
    assert isinstance(fallback_reader, SmokeHeuristicExtractiveReader)
    monkeypatch.setattr(_imp_util, "find_spec", orig_find_spec)

    # 3. CLI `python -m src.evaluation.rag_eval --source tiny` xuất Markdown + JSONL đủ 3 nhánh
    m4_tiny_dir = tmp_path / "m4_tiny_eval"
    rc_m4 = rag_eval.main(
        [
            "--config-dir",
            str(configs_dir),
            "--source",
            "tiny",
            "--output-dir",
            str(m4_tiny_dir),
        ]
    )
    assert rc_m4 == 0
    m4_out = capsys.readouterr().out
    for expected_label in (
        "Faithfulness",
        "Abstention Accuracy",
        "Hallucination Rate",
        "`extractive`",
        "`rag`",
        "`abstain`",
    ):
        assert expected_label in m4_out
    md_files = list(m4_tiny_dir.glob("rag_combo1_*.md"))
    jsonl_files = list(m4_tiny_dir.glob("rag_combo1_*.jsonl"))
    assert len(md_files) == 1 and len(jsonl_files) == 1
    jsonl_rows = [
        json.loads(line)
        for line in jsonl_files[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_rows) == len(rag_eval.TINY_RAG_EVAL_CASES)

    # 4. `run_vlsp_rag_eval` chạy offline trên chỉ mục VLSP SQLite/BM25 xuất báo cáo chuẩn
    vlsp_doc = parse_vlsp_legal_corpus_row(
        {
            "metadata": {"Id": 202, "DocIdentity": "41/2024/QH15", "DocName": "Luật BHXH 2024"},
            "chunks": [
                {
                    "chương": "Chương IV",
                    "điều": "Điều 64",
                    "nội dung": (
                        "1. Người lao động đóng bảo hiểm xã hội đủ 15 năm được hưởng lương hưu."
                    ),
                }
            ],
        },
        repo_id=cfg.base.datasets.legal_corpus.hf_repo_id,
    )
    assert vlsp_doc is not None
    vlsp_db = tmp_path / "vlsp_m4" / "docstore.db"
    vlsp_bm25 = tmp_path / "vlsp_m4" / "bm25_index.json"
    ret_vlsp, _ = build_vlsp_combo1_index(
        cfg,
        [vlsp_doc],
        docstore_path=vlsp_db,
        bm25_index_path=vlsp_bm25,
    )
    ret_vlsp.docstore.close()

    qa_sample = parse_vlsp_qa_row(
        {
            "id": "vlsp_m4_q1",
            "question": "Theo Điều 64 Luật 41/2024/QH15 đóng bảo hiểm xã hội bao nhiêu năm?",
            "answer": "Theo Điều 64 Luật 41/2024/QH15, đóng bảo hiểm xã hội đủ 15 năm.",
        }
    )
    assert qa_sample is not None
    vlsp_eval_dir = tmp_path / "m4_vlsp_eval"
    vlsp_report, vlsp_md = rag_eval.run_vlsp_rag_eval(
        cfg,
        docstore_path=vlsp_db,
        bm25_index_path=vlsp_bm25,
        qa_samples=[qa_sample],
        embedder_backend="mock",
        reranker_backend="mock",
        qdrant_backend="memory",
        output_dir=vlsp_eval_dir,
    )
    assert vlsp_report.num_samples == 1
    assert vlsp_report.hallucination_rate == 0.0
    assert vlsp_report.faithfulness >= 0.5
    assert vlsp_md.is_file() and vlsp_report.jsonl_log_path is not None

    # 5. Xác nhận .env.example, docker-compose.yml và notebooks 00/03 đã nối đủ 2 mắt xích
    assert "EXTRACTIVE_CHECKPOINT=" in (project_root / ".env.example").read_text(encoding="utf-8")
    assert "EXTRACTIVE_CHECKPOINT" in (project_root / "docker-compose.yml").read_text(
        encoding="utf-8"
    )
    for nb_name in ("00_run_all_colab.ipynb", "03_build_vlsp_rag_eval_colab.ipynb"):
        nb_raw = (project_root / "notebooks" / nb_name).read_text(encoding="utf-8")
        assert "src.evaluation.rag_eval" in nb_raw
        assert "EXTRACTIVE_CHECKPOINT" in nb_raw


def test_pass6_self_audit_quantity_abstention_atomic_index_resplit_and_benchmarks(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    seg = create_word_segmenter(cfg.base.nlp, project_root=project_root)

    # 1. Hard-Negative pháp luật đòi mức phạt/thời hạn nhưng ngữ cảnh chỉ định nghĩa -> phải Abstain
    q_fine = "Mức phạt đối với tổ chức không có Giấy phép môi trường là bao nhiêu?"
    q_days = "Thời hạn cụ thể đăng ký môi trường là bao nhiêu ngày?"
    assert is_money_query(q_fine) is True
    assert is_strict_quantity_query(q_fine) is True
    assert is_strict_quantity_query(q_days) is True

    smoke_reader = SmokeHeuristicExtractiveReader(seg)
    def_ctx = (
        "Giấy phép môi trường là văn bản do cơ quan quản lý nhà nước có thẩm quyền cấp "
        "cho tổ chức, cá nhân có hoạt động sản xuất, kinh doanh."
    )
    assert smoke_reader.extract(q_fine, def_ctx, example_id="hn_fine").is_unanswerable is True
    assert smoke_reader.extract(q_days, def_ctx, example_id="hn_days").is_unanswerable is True

    # Câu có số liệu thật vẫn trích xuất chính xác 100%
    valid_ctx = "Thời hạn cụ thể đăng ký môi trường đối với cơ sở sản xuất là 30 ngày."
    ok_pred = smoke_reader.extract(q_days, valid_ctx, example_id="ok_days")
    assert ok_pred.is_unanswerable is False
    assert ok_pred.answer == "30 ngày"

    # 2. build_vlsp_combo1_index không ghi đè tệp nguồn khi skip_export_write=True
    src_doc = parse_vlsp_legal_corpus_row(
        {
            "doc_name": "Luật Môi trường số 72/2020/QH14",
            "doc_type_name": "Luật",
            "article_content": "Điều 39. Đối tượng phải có giấy phép môi trường.\n1. Dự án nhóm I.",
        }
    )
    assert src_doc is not None
    same_jsonl = tmp_path / "same_corpus.jsonl"
    same_jsonl.write_text("SENTINEL_UNTOUCHED\n", encoding="utf-8")
    ret, stats = build_vlsp_combo1_index(
        cfg,
        [src_doc],
        docstore_path=tmp_path / "idx.db",
        bm25_index_path=tmp_path / "bm25.json",
        export_jsonl_path=same_jsonl,
        skip_export_write=True,
    )
    ret.docstore.close()
    assert same_jsonl.read_text(encoding="utf-8") == "SENTINEL_UNTOUCHED\n"
    assert stats["indexed_doc_ids"] == ["law_72_2020_QH14"]

    # 3. qlora_train đọc trực tiếp JSONL pre-parsed (thangvip) + không tách đôi khi no_resplit=True
    thangvip_jsonl = tmp_path / "train.jsonl"
    rows = [
        {
            "sample_id": f"law_qa_0000{i}_00",
            "system_prompt": "",
            "question": f"Câu hỏi pháp luật mẫu số {i}?",
            "answer": f"Trả lời căn cứ Điều {i + 1}.",
            "cited_law_refs": [f"Điều {i + 1}"],
            "messages": [
                {"role": "user", "content": f"Câu hỏi pháp luật mẫu số {i}?"},
                {"role": "assistant", "content": f"Trả lời căn cứ Điều {i + 1}."},
            ],
        }
        for i in range(10)
    ]
    thangvip_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    loaded = load_vlsp_qa_jsonl(thangvip_jsonl)
    assert len(loaded) == 10 and loaded[0].sample_id == "law_qa_00000_00"
    recs_full = resolve_sft_records(
        cfg,
        dataset_source="vlsp_qa_jsonl",
        dataset_path=thangvip_jsonl,
        no_resplit=True,
    )
    assert len(recs_full) == 10

    # 4. Retrieval benchmark CLI `--source rag_benchmark` & bảng phân rã 3 nhánh của rag_eval
    bench_jsonl = tmp_path / "bench.jsonl"
    bench_rows = [
        {
            "sample_id": "b1",
            "question": "Thời hạn cấp giấy phép là bao nhiêu ngày?",
            "ground_truth_contexts": ["Thời hạn cấp giấy phép tối đa là 45 ngày."],
            "ground_truth_answer": "45 ngày",
            "question_type": "factoid",
            "is_unanswerable": False,
        },
        {
            "sample_id": "b2",
            "question": "So sánh quy chuẩn và tiêu chuẩn môi trường?",
            "ground_truth_contexts": [
                "Quy chuẩn môi trường bắt buộc áp dụng.",
                "Tiêu chuẩn môi trường tự nguyện áp dụng.",
            ],
            "ground_truth_answer": "Quy chuẩn bắt buộc, tiêu chuẩn tự nguyện.",
            "question_type": "multi-hop",
            "is_unanswerable": False,
        },
        {
            "sample_id": "b3",
            "question": "Mức phạt tiền khi vi phạm đăng ký là bao nhiêu?",
            "ground_truth_contexts": ["Thời hạn cấp giấy phép tối đa là 45 ngày."],
            "ground_truth_answer": "",
            "question_type": "unanswerable",
            "is_unanswerable": True,
        },
    ]
    bench_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in bench_rows) + "\n",
        encoding="utf-8",
    )
    rc_ret = retrieval_eval.main(
        [
            "--config-dir",
            str(configs_dir),
            "--source",
            "rag_benchmark",
            "--dataset-path",
            str(bench_jsonl),
            "--output-dir",
            str(tmp_path / "ret_out"),
        ]
    )
    assert rc_ret == 0
    ret_stdout = capsys.readouterr().out
    for mode_lbl in ("`bm25`", "`dense`", "`hybrid_rrf`", "`hybrid_rerank`"):
        assert mode_lbl in ret_stdout

    rc_rag = rag_eval.main(
        [
            "--config-dir",
            str(configs_dir),
            "--source",
            "rag_benchmark",
            "--dataset-path",
            str(bench_jsonl),
            "--output-dir",
            str(tmp_path / "rag_out"),
        ]
    )
    assert rc_rag == 0
    rag_stdout = capsys.readouterr().out
    assert "Phân rã Chất lượng theo Loại câu hỏi" in rag_stdout
    for qtype_lbl in ("`factoid`", "`multi-hop`", "`unanswerable`"):
        assert qtype_lbl in rag_stdout

"""Regression tests xác nhận đã khắc phục các điểm rà soát theo AGENTS.md và .agents/rules/."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import unicodedata
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.api import IngestDocumentRequest, QARequest
from app.service import QAService
from app.ui import create_ui_app
from src.config import IngestionConfig, load_config
from src.evaluation.logger import CitationSpanLog, RetrievedChunkLog
from src.evaluation.metrics import QAGroundTruth, load_viquad2_ground_truths
from src.evaluation.rag_eval import RAGEvalCase
from src.evaluation.retrieval_eval import _resolve_parent_target_key
from src.evaluation.retrieval_metrics import RetrievalQueryCase
from src.extractive.dataset import AnswerSpan, ExtractiveExample, load_viquad2_examples
from src.generation.citation_verifier import verify_citations
from src.generation.llm_client import resolve_provider_base_url
from src.generation.prompting import build_verifiable_rag_prompt
from src.generation.router import SmokeHeuristicExtractiveReader
from src.generation.span_grounder import GroundedCitationSpan
from src.ingestion.chunker import chunk_document
from src.ingestion.hf_datasets import parse_hf_viquad2_row, parse_vlsp_legal_corpus_row
from src.ingestion.parser import Document, SectionMetadata
from src.ingestion.text_utils import PyviWordSegmenter, is_nfc, remap_char_offset_to_nfc
from src.observability.tracing import FeedbackRecord
from src.retrieval.bm25_retriever import BM25Retriever, ChildSearchHit
from src.retrieval.hybrid import RetrievedParent
from src.retrieval.hybrid_retriever import ExpandedParentResult


def test_nfd_answer_start_remaps_accurately_to_nfc_without_drift(tmp_path: Path) -> None:
    nfc_ctx = "Học bổng khuyến khích học tập loại Xuất sắc hưởng mức 120% học phí."
    nfc_ans = "120% học phí"
    nfd_ctx = unicodedata.normalize("NFD", nfc_ctx)
    nfd_ans = unicodedata.normalize("NFD", nfc_ans)
    nfd_start = nfd_ctx.index(nfd_ans)
    nfc_start = nfc_ctx.index(nfc_ans)

    # Chuỗi NFD dài hơn NFC nên chỉ số thô khác chỉ số NFC
    assert nfd_start > nfc_start
    assert remap_char_offset_to_nfc(nfd_ctx, nfd_start) == nfc_start

    ex = ExtractiveExample(
        id="nfd-01",
        context=nfd_ctx,
        question=unicodedata.normalize("NFD", "Mức hưởng học bổng Xuất sắc là bao nhiêu?"),
        answers=[AnswerSpan(text=nfd_ans, answer_start=nfd_start)],
        is_impossible=False,
    )
    assert is_nfc(ex.context)
    assert ex.answers[0].answer_start == nfc_start
    assert ex.context[ex.answers[0].answer_start : ex.answers[0].answer_end] == nfc_ans

    # Kiểm tra cả hai hàm đọc JSON khi nạp dữ liệu nguồn chưa chuẩn hóa NFC (require_nfc=False)
    payload = {
        "version": "nfd-test",
        "data": [
            {
                "title": unicodedata.normalize("NFD", "Quy chế"),
                "paragraphs": [
                    {
                        "context": nfd_ctx,
                        "qas": [
                            {
                                "id": "nfd-02",
                                "question": unicodedata.normalize("NFD", "Mức hưởng là bao nhiêu?"),
                                "answers": [{"text": nfd_ans, "answer_start": nfd_start}],
                                "is_impossible": False,
                            }
                        ],
                    }
                ],
            }
        ],
    }
    nfd_file = tmp_path / "nfd_viquad.json"
    nfd_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    loaded_examples = load_viquad2_examples(nfd_file, require_nfc=False)
    assert loaded_examples[0].answers[0].answer_start == nfc_start

    loaded_gts = load_viquad2_ground_truths(nfd_file, validate_offsets=True, require_nfc=False)
    assert loaded_gts[0].answers == [nfc_ans]


def test_prompt_templates_and_min_support_ratio_driven_by_yaml_config(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    custom_gen = cfg.generation.generator.model_copy(
        update={
            "system_prompt_template": "CUSTOM_SYS :: {citation_clause} :: {abstention_message}",
            "user_prompt_template": "CUSTOM_USER :: {question} :: {context_section}",
            "min_citation_support_ratio": 0.95,
        }
    )
    parent = RetrievedParent(
        parent_id="d:p0",
        doc_id="d",
        text="Sinh viên được gia hạn học phí tối đa 30 ngày.",
        char_start=0,
        char_end=46,
        metadata=SectionMetadata(doc_id="d"),
        score=1.0,
        rank=1,
    )

    bundle = build_verifiable_rag_prompt("Thời hạn gia hạn?", [parent], custom_gen)
    assert bundle.system_prompt.startswith("CUSTOM_SYS ::")
    assert bundle.user_prompt.startswith("CUSTOM_USER :: Thời hạn gia hạn?")

    # Với ngưỡng 0.95 từ YAML, câu trả lời thêm nhiều từ ngoài nguồn phải bị đánh dấu lỗi
    ver = verify_citations(
        "Sinh viên nhận hỗ trợ thêm nhiều khoản đặc biệt ngoài quy định trong 30 ngày [1].",
        [parent],
        custom_gen,
        segmenter=PyviWordSegmenter(),
    )
    assert ver.is_valid is False
    assert ver.support_ratio < 0.95


def test_oversized_prose_paragraph_respects_parent_chunk_size_and_overlap() -> None:
    long_para = " ".join(
        f"Điều khoản quy định số {i} về học tập và đánh giá tín chỉ của sinh viên."
        for i in range(1, 20)
    )
    doc = Document(doc_id="long_doc", title="Văn bản dài", content=long_para)
    cfg = IngestionConfig(
        preserve_markdown_tables=True,
        repeat_table_header_on_split=True,
        detect_vietnamese_hierarchy=True,
        parent_chunk_size=300,
        parent_chunk_overlap=60,
        child_chunk_size=150,
        child_chunk_overlap=30,
    )

    chunked = chunk_document(doc, cfg)
    assert len(chunked.parents) >= 3
    for parent in chunked.parents:
        assert doc.content[parent.char_start : parent.char_end] == parent.text
        assert len(parent.text) <= 300
    # Xác nhận các ParentChunk liền kề có overlap thực sự
    assert chunked.parents[1].char_start < chunked.parents[0].char_end


def test_decimal_dot_not_split_and_schema_boundaries_enforce_nfc() -> None:
    seg = PyviWordSegmenter()
    reader = SmokeHeuristicExtractiveReader(seg)
    ctx = "Học bổng loại Xuất sắc yêu cầu điểm trung bình học kỳ từ 3.60 trở lên."
    pred = reader.extract(
        "Học bổng loại Xuất sắc yêu cầu điểm trung bình tối thiểu là bao nhiêu?",
        ctx,
        example_id="dec-01",
    )
    assert pred.is_unanswerable is False
    assert pred.answer == "3.60"
    assert pred.char_start is not None and pred.char_end is not None
    assert ctx[pred.char_start : pred.char_end] == "3.60"

    nfd = unicodedata.normalize("NFD", "Quy chế tiếng Việt")
    gt = QAGroundTruth(id="g1", question=nfd, answers=[nfd])
    case = RAGEvalCase(
        sample_id="r1", question=nfd, reference_answer=nfd, expected_section_tags=[nfd]
    )
    qa_req = QARequest(question=nfd)
    ing_req = IngestDocumentRequest(doc_id="doc_1", title=nfd, content=nfd)

    assert is_nfc(gt.question) and is_nfc(gt.answers[0])
    assert (
        is_nfc(case.question)
        and is_nfc(case.reference_answer)
        and is_nfc(case.expected_section_tags[0])
    )
    assert is_nfc(qa_req.question)
    assert is_nfc(ing_req.title) and is_nfc(ing_req.content)


def _load_notebook_for_clean_check(project_root: Path, nb_name: str, disk_nb: dict) -> dict:
    """CI/strict kiểm tra thẳng đĩa; cục bộ kiểm tra bản Git index tránh lỗi khi đang chạy."""
    strict = os.environ.get("CI", "").lower() in {"1", "true"} or (
        os.environ.get("STRICT_CLEAN_NOTEBOOKS", "").lower() in {"1", "true"}
    )
    if strict or not (project_root / ".git").exists():
        return disk_nb
    proc = subprocess.run(
        ["git", "-C", str(project_root), "show", f":notebooks/{nb_name}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return json.loads(proc.stdout)
    return disk_nb


def test_colab_notebooks_nbformat_45_schema_and_safety(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    # PhoBERT-v2 giới hạn cứng 256 token
    if "phobert" in cfg.extractive.model.backbone.lower():
        assert cfg.extractive.model.max_length <= 256
    assert cfg.generation.qlora.gradient_checkpointing is True

    for nb_name in (
        "00_run_all_colab.ipynb",
        "01_train_extractive_colab.ipynb",
        "02_train_qlora_colab.ipynb",
        "03_build_vlsp_rag_eval_colab.ipynb",
    ):
        nb_path = project_root / "notebooks" / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5

        cell_ids = [cell.get("id") for cell in nb["cells"]]
        assert all(isinstance(cid, str) and len(cid) > 0 for cid in cell_ids)
        assert len(cell_ids) == len(set(cell_ids))

        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))

        # Kiểm tra không có outputs / execution_count bẩn trong Git index (và trực tiếp trên CI)
        committed_nb = _load_notebook_for_clean_check(project_root, nb_name, nb)
        for cell in committed_nb["cells"]:
            if cell["cell_type"] == "code":
                assert cell.get("outputs") == [], (
                    f"Notebook {nb_name} trong Git index/CI còn outputs cũ chưa xóa"
                )
                assert cell.get("execution_count") is None, (
                    f"Notebook {nb_name} trong Git index/CI còn execution_count cũ chưa reset"
                )

        joined = "\n".join("".join(cell["source"]) for cell in nb["cells"])
        assert "<your-username>" not in joined
        assert "run_step(" in joined
        assert "app" in joined
        if nb_name != "00_run_all_colab.ipynb":
            assert "app]" in joined


def test_combo1_audit_no_hardcodes_and_strict_nfc_offset_boundaries(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # 1. Tham số endpoint LLM và UI đọc từ configs/*.yaml (không hardcode trong code)
    custom_urls = {"groq": "https://custom-groq.example/v1"}
    assert (
        resolve_provider_base_url("groq", provider_base_urls=custom_urls)
        == "https://custom-groq.example/v1"
    )
    custom_cfg = cfg.model_copy(
        update={
            "base": cfg.base.model_copy(
                update={
                    "server": cfg.base.server.model_copy(
                        update={
                            "api_base_url": "http://api-custom:9000",
                            "proxy_timeout_seconds": 45.0,
                        }
                    )
                }
            )
        }
    )
    ui_app = create_ui_app(cfg=custom_cfg)
    assert ui_app.state.api_base_url == "http://api-custom:9000"
    assert ui_app.state.proxy_timeout_seconds == 45.0

    # 2. Slug số hiệu pháp luật có chữ `Đ` (`15/2024/NĐ-CP`) và đối khớp retrieval
    nd_doc = parse_vlsp_legal_corpus_row(
        {
            "metadata": {
                "Id": 77,
                "DocIdentity": "15/2024/NĐ-CP",
                "DocName": unicodedata.normalize("NFD", "Nghị định về xử phạt hành chính"),
            },
            "chunks": [
                {"chương": "Chương I", "điều": "Điều 2", "nội dung": "Quy định mức phạt tiền."}
            ],
        },
        repo_id=cfg.base.datasets.legal_corpus.hf_repo_id,
    )
    assert nd_doc is not None
    assert nd_doc.doc_id == "vlsp_15_2024_ND-CP"
    assert nd_doc.source_path == f"hf://{cfg.base.datasets.legal_corpus.hf_repo_id}/{nd_doc.doc_id}"

    nfd = unicodedata.normalize("NFD", "Điều 2 — Quy định tiếng Việt")
    parent = ExpandedParentResult(
        parent_id="vlsp_15_2024_ND-CP:p0",
        doc_id="vlsp_15_2024_ND-CP",
        text=nfd,
        hierarchy_path=nfd,
        page_no=1,
        start_char=0,
        end_char=len(nfd),
        score=0.9,
        rank=1,
    )
    assert is_nfc(parent.text) and is_nfc(parent.hierarchy_path)
    assert _resolve_parent_target_key(parent, ["15/2024/NĐ-CP"]) == "15/2024/NĐ-CP"

    # 3. UIT-ViQuAD2.0 out-of-bounds answer_start an toàn khi non-strict và Fail-Fast khi strict
    noisy_row = {
        "id": "oob-01",
        "context": "Hà Nội là thủ đô của Việt Nam.",
        "question": "Thủ đô của Việt Nam là gì?",
        "answers": {"text": ["Hà Nội"], "answer_start": [999]},
        "is_impossible": False,
    }
    repaired = parse_hf_viquad2_row(noisy_row, strict_offset=False)
    assert repaired is not None and repaired.answers[0].answer_start == 0
    with pytest.raises(ValueError, match="ngoài phạm vi"):
        parse_hf_viquad2_row(noisy_row, strict_offset=True)

    # 4. Kiểm chứng NFC & chặn tọa độ đảo ngược tại mọi Pydantic boundary mới
    assert is_nfc(AnswerSpan(text=nfd, answer_start=0).text)
    assert is_nfc(FeedbackRecord(trace_id="t1", helpful=True, score=1.0, comment=nfd).comment)
    assert is_nfc(RetrievalQueryCase(query_id="q1", question=nfd, relevant_ids=[nfd]).question)
    assert is_nfc(RetrievedChunkLog(chunk_id="c1", doc_id=nfd, rank=1, score=1.0, text=nfd).text)
    assert is_nfc(
        CitationSpanLog(citation_id=1, doc_id=nfd, char_start=0, char_end=5, text=nfd).text
    )
    assert is_nfc(
        ChildSearchHit(
            chunk_id="c1",
            parent_id="p1",
            doc_id="d1",
            text=nfd,
            hierarchy_path=nfd,
            start_char=0,
            end_char=5,
            score=1.0,
            rank=1,
            source="bm25",
        ).text
    )
    with pytest.raises(ValidationError, match="end_char"):
        GroundedCitationSpan(
            citation_id=1,
            parent_id="p1",
            doc_id="d1",
            start_char=20,
            end_char=10,
            global_start_char=20,
            global_end_char=30,
        )

    # 5. BM25 load từ JSON NFD vẫn chuẩn hóa NFC khóa từ vựng & QAService tra cứu khóa NFD
    bm25_file = tmp_path / "nfd_bm25.json"
    bm25_payload = {
        "version": "combo1-bm25-v1",
        "segmenter": "pyvi",
        "avgdl": 2.0,
        "doc_lengths": [2],
        "doc_freq": {unicodedata.normalize("NFD", "học_bổng"): 1},
        "doc_term_freqs": [{unicodedata.normalize("NFD", "học_bổng"): 1}],
        "chunks": [
            {
                "chunk_id": "d:p0:c0",
                "parent_id": "d:p0",
                "doc_id": "d",
                "text": unicodedata.normalize("NFD", "Mức học bổng Xuất sắc."),
                "hierarchy_path": "",
                "page_no": 1,
                "has_table": False,
                "char_offset_in_parent": 0,
                "start_char": 0,
                "end_char": 22,
            }
        ],
    }
    bm25_file.write_text(json.dumps(bm25_payload, ensure_ascii=False), encoding="utf-8")
    loaded_bm25 = BM25Retriever.load(bm25_file, cfg.rag.bm25, cfg.base.nlp)
    assert len(loaded_bm25.search("học bổng")) == 1

    svc = QAService(cfg, docstore_path=tmp_path / "nfc_docstore.db", load_default_tiny_doc=False)
    try:
        svc.ingest_document("tài_liệu_1", "Tiêu đề mẫu", "### Điều 1\nNội dung tiếng Việt.")
        got = svc.get_document(unicodedata.normalize("NFD", "tài_liệu_1"))
        assert got.doc_id == "tài_liệu_1"
        pid = got.parents[0].parent_id
        assert svc.get_parent(unicodedata.normalize("NFD", pid)).parent_id == pid
    finally:
        svc.close()

"""Unit & integration tests offline cho 3 bộ dữ liệu HF: UIT-ViQuAD2.0 & VLSP 2025."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from app.service import QAService
from src.config import load_config
from src.evaluation.rag_eval import run_rag_benchmark_eval
from src.evaluation.retrieval_eval import run_combo1_retrieval_benchmark
from src.extractive.dataset import load_viquad2_examples
from src.extractive.trainer import build_arg_parser as build_extractive_parser
from src.generation.qlora_train import (
    build_arg_parser as build_qlora_parser,
)
from src.generation.qlora_train import (
    resolve_sft_records,
)
from src.ingestion.build_vlsp_index import build_vlsp_combo1_index
from src.ingestion.hf_datasets import (
    build_namsyntax_corpus_and_cases,
    export_viquad2_to_squad_json,
    extract_vietnamese_legal_refs,
    group_thangvip_articles_to_documents,
    load_vlsp_legal_corpus,
    load_vlsp_qa_non_reasoning,
    parse_chatml_text,
    parse_hf_viquad2_row,
    parse_namsyntax_rag_row,
    parse_thangvip_qa_row,
    parse_vlsp_legal_corpus_row,
    parse_vlsp_qa_row,
    split_vlsp_qa_deterministic,
    vlsp_samples_to_rag_eval_cases,
    vlsp_samples_to_retrieval_cases,
)
from src.ingestion.text_norm import is_nfc


def test_dataset_configs_loaded_from_base_yaml(configs_dir: Path, project_root: Path) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    ds = cfg.base.datasets

    assert ds.extractive.hf_repo_id == "taidng/UIT-ViQuAD2.0"
    assert ds.extractive.train_split == "train"
    assert ds.extractive.validation_split == "validation"
    assert ds.extractive.test_split == "test"
    assert ds.extractive.gated is False

    assert ds.legal_corpus.hf_repo_id == "thangvip/vietnamese-legal-qa"
    assert ds.legal_corpus.gated is False

    assert ds.legal_qa.hf_repo_id == "thangvip/vietnamese-legal-qa"
    assert ds.legal_qa.gated is False

    assert ds.rag_benchmark.hf_repo_id == "NamSyntax/Vietnamese-Legal-QA-RAG"
    assert ds.rag_benchmark.gated is False


def test_viquad2_hf_sequence_adapter_nfc_repair_and_roundtrip(tmp_path: Path) -> None:
    nfc_ctx = "Chủ tịch Hồ Chí Minh đọc bản Tuyên ngôn Độc lập ngày 2 tháng 9 năm 1945 tại Hà Nội."
    nfc_ans = "ngày 2 tháng 9 năm 1945"
    nfd_ctx = unicodedata.normalize("NFD", nfc_ctx)
    nfd_ans = unicodedata.normalize("NFD", nfc_ans)
    nfd_start = nfd_ctx.index(nfd_ans)

    # Định dạng HF Sequence columnar thật của `taidng/UIT-ViQuAD2.0`
    row_answerable = {
        "id": "viquad-001",
        "uit_id": "uit-001",
        "title": unicodedata.normalize("NFD", "Lịch sử Việt Nam"),
        "context": nfd_ctx,
        "question": unicodedata.normalize("NFD", "Tuyên ngôn Độc lập được đọc vào ngày nào?"),
        "answers": {"text": [nfd_ans], "answer_start": [nfd_start]},
        "is_impossible": False,
        "plausible_answers": {"text": [], "answer_start": []},
    }
    ex = parse_hf_viquad2_row(row_answerable, strict_offset=True)
    assert ex is not None
    assert is_nfc(ex.context) and is_nfc(ex.question) and is_nfc(ex.title)
    assert ex.context[ex.answers[0].answer_start : ex.answers[0].answer_end] == nfc_ans

    # Tự động sửa lệch offset nhỏ khi strict_offset=False và báo lỗi khi strict_offset=True
    drifted_row = {
        **row_answerable,
        "id": "viquad-drift",
        "answers": {"text": [nfc_ans], "answer_start": [max(0, nfd_start - 3)]},
    }
    repaired = parse_hf_viquad2_row(drifted_row, strict_offset=False)
    assert repaired is not None
    assert (
        repaired.context[repaired.answers[0].answer_start : repaired.answers[0].answer_end]
        == nfc_ans
    )
    with pytest.raises(ValueError, match="Lệch offset"):
        parse_hf_viquad2_row(drifted_row, strict_offset=True)

    # Câu không trả lời được (`is_impossible=True` + `plausible_answers`)
    row_unans = {
        "id": "viquad-002",
        "title": "Lịch sử Việt Nam",
        "context": nfc_ctx,
        "question": "Bản Tuyên ngôn Độc lập dài bao nhiêu trang?",
        "answers": {"text": [], "answer_start": []},
        "is_impossible": True,
        "plausible_answers": {"text": ["Hà Nội"], "answer_start": [nfc_ctx.index("Hà Nội")]},
    }
    ex_unans = parse_hf_viquad2_row(row_unans)
    assert ex_unans is not None
    assert ex_unans.is_impossible is True
    assert ex_unans.answers == []
    assert ex_unans.plausible_answers[0].text == "Hà Nội"

    # Xuất ra SQuAD v2.0 JSON chuẩn NFC và đọc lại bằng `load_viquad2_examples`
    out_json = export_viquad2_to_squad_json([ex, ex_unans], tmp_path / "viquad_nfc.json")
    reloaded = load_viquad2_examples(out_json, require_nfc=True)
    assert len(reloaded) == 2
    assert reloaded[0].answers[0].text == nfc_ans
    assert reloaded[1].is_impossible is True


def test_vlsp2025_legal_corpus_to_combo1_index_and_demo_service(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # Mô phỏng đúng 100% schema thực tế trên HF của `longstnguyen/vlsp2025-legal-corpus`
    raw_rows = [
        {
            "metadata": {
                "Id": 1001,
                "DocIdentity": "61/2024/QH15",
                "DocName": unicodedata.normalize("NFD", "Luật Bảo hiểm xã hội 2024"),
                "IssueDate": "2024-06-29",
                "OrganName": "Quốc hội",
                "Deprecated": [],
            },
            "chunks": [
                {
                    "chương": "Chương I: QUY ĐỊNH CHUNG",
                    "điều": "Điều 1. Phạm vi điều chỉnh",
                    "nội dung": (
                        "Luật này quy định về quyền, trách nhiệm của cơ quan, tổ chức, cá nhân "
                        "đối với bảo hiểm xã hội và tổ chức thực hiện bảo hiểm xã hội."
                    ),
                },
                {
                    "chương": "Chương I: QUY ĐỊNH CHUNG",
                    "điều": "Điều 64. Điều kiện hưởng lương hưu",
                    "nội dung": (
                        "Người lao động khi nghỉ việc có thời gian đóng bảo hiểm xã hội bắt buộc "
                        "từ đủ 15 năm trở lên thì được hưởng lương hưu khi đủ tuổi nghỉ hưu."
                    ),
                },
            ],
        },
        {
            "metadata": {
                "Id": 1002,
                "DocIdentity": "58/2014/QH13",
                "DocName": "Luật Bảo hiểm xã hội 2014",
                "IssueDate": "2014-11-20",
                "OrganName": "Quốc hội",
                "Deprecated": ["61/2024/QH15"],
            },
            "chunks": [
                {
                    "chương": "Chương III",
                    "điều": "Điều 54. Điều kiện hưởng lương hưu",
                    "nội dung": "Đóng bảo hiểm xã hội từ đủ 20 năm trở lên.",
                }
            ],
        },
    ]

    active_doc = parse_vlsp_legal_corpus_row(raw_rows[0], skip_deprecated=True)
    deprecated_doc = parse_vlsp_legal_corpus_row(raw_rows[1], skip_deprecated=True)
    assert active_doc is not None
    assert deprecated_doc is None
    assert active_doc.doc_id == "vlsp_61_2024_QH15"
    assert is_nfc(active_doc.title)
    assert "## Chương I: QUY ĐỊNH CHUNG" in active_doc.markdown_content
    assert "### Điều 64. Điều kiện hưởng lương hưu" in active_doc.markdown_content

    # Lập chỉ mục đầy đủ bằng `build_vlsp_combo1_index` (SQLite + BM25 + JSONL)
    export_jsonl = tmp_path / "vlsp_legal_docs.jsonl"
    retriever, stats = build_vlsp_combo1_index(
        cfg,
        [active_doc],
        docstore_path=tmp_path / "docstore.db",
        bm25_index_path=tmp_path / "bm25_index.json",
        export_jsonl_path=export_jsonl,
    )
    try:
        assert stats["num_documents"] == 1
        assert stats["num_parents"] >= 2
        assert export_jsonl.is_file()
        assert (tmp_path / "bm25_index.json").is_file()

        # Chạy benchmark truy hồi 4 cấu hình trên văn bản luật vừa nạp
        qa_row = {
            "text": (
                "<|im_start|>user\n"
                "Theo Luật 61/2024/QH15, người lao động cần đóng bảo hiểm xã hội bắt buộc "
                "tối thiểu bao nhiêu năm để hưởng lương hưu?<|im_end|>\n"
                "<|im_start|>assistant\n"
                "Căn cứ Điều 64 Luật 61/2024/QH15, người lao động cần có thời gian đóng "
                "bảo hiểm xã hội bắt buộc từ đủ 15 năm trở lên để được hưởng lương hưu.<|im_end|>"
            )
        }
        qa_sample = parse_vlsp_qa_row(qa_row, index=0)
        assert qa_sample is not None
        assert "61/2024/QH15" in qa_sample.cited_law_refs
        assert "Điều 64" in qa_sample.cited_law_refs

        ret_cases = vlsp_samples_to_retrieval_cases([qa_sample])
        report = run_combo1_retrieval_benchmark(
            retriever,
            ret_cases,
            cfg,
            output_dir=tmp_path / "eval_logs",
            run_id="vlsp_unit_bench",
        )
        assert report.summaries["hybrid_rerank"].recall_at_k[1] == 1.0
    finally:
        retriever.docstore.close()

    # Nạp trực tiếp tệp JSONL VLSP 2025 vào QAService Demo Milestone 5
    svc = QAService(
        cfg,
        docstore_path=tmp_path / "demo_docstore.db",
        load_default_tiny_doc=False,
        vlsp_corpus_jsonl=export_jsonl,
    )
    try:
        docs = svc.list_documents()
        assert len(docs) == 1 and docs[0].doc_id == "vlsp_61_2024_QH15"
        ans = svc.answer(
            "Đóng bảo hiểm xã hội bắt buộc tối thiểu bao nhiêu năm để hưởng lương hưu?"
        )
        assert ans.is_abstained is False
        assert "15 năm" in ans.answer
    finally:
        svc.close()


def test_vlsp2025_qa_chatml_splitter_and_qlora_sft(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    chatml_nfd = unicodedata.normalize(
        "NFD",
        "<|im_start|>system\nBạn là trợ lý pháp luật Việt Nam.<|im_end|>\n"
        "<|im_start|>user\nQuy định tại Điều 12 Chương II về quyền khiếu nại?<|im_end|>\n"
        "<|im_start|>assistant\nTheo Điều 12, công dân có quyền khiếu nại quyết định hành chính."
        "<|im_end|>",
    )
    turns = parse_chatml_text(chatml_nfd)
    assert [t["role"] for t in turns] == ["system", "user", "assistant"]
    assert all(is_nfc(t["content"]) for t in turns)

    refs = extract_vietnamese_legal_refs(turns[1]["content"] + " " + turns[2]["content"])
    assert "Điều 12" in refs and "Chương II" in refs

    # Tạo 20 mẫu JSONL để kiểm chứng chia train/val/test xác định & QLoRA SFT
    jsonl_file = tmp_path / "vlsp_qa.jsonl"
    raw_samples = []
    with jsonl_file.open("w", encoding="utf-8") as fh:
        for i in range(20):
            row = {
                "text": (
                    f"<|im_start|>user\nCâu hỏi pháp luật số {i} về Điều {i + 1}?<|im_end|>\n"
                    f"<|im_start|>assistant\nCăn cứ Điều {i + 1}, nội dung trả lời {i}.<|im_end|>"
                )
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            parsed = parse_vlsp_qa_row(row, index=i)
            assert parsed is not None
            raw_samples.append(parsed)

    train_a, val_a, test_a = split_vlsp_qa_deterministic(
        raw_samples, val_ratio=0.1, test_ratio=0.1, seed=42
    )
    train_b, val_b, test_b = split_vlsp_qa_deterministic(
        raw_samples, val_ratio=0.1, test_ratio=0.1, seed=42
    )
    assert [s.sample_id for s in train_a] == [s.sample_id for s in train_b]
    assert [s.sample_id for s in val_a] == [s.sample_id for s in val_b]
    assert [s.sample_id for s in test_a] == [s.sample_id for s in test_b]
    # Không trùng lặp giữa train / val / test
    assert not (
        {s.sample_id for s in train_a}
        & ({s.sample_id for s in val_a} | {s.sample_id for s in test_a})
    )

    rag_cases = vlsp_samples_to_rag_eval_cases(val_a)
    assert len(rag_cases) == len(val_a) and rag_cases[0].expected_targets

    sft_records = resolve_sft_records(
        cfg,
        dataset_source="vlsp_qa_jsonl",
        dataset_path=jsonl_file,
    )
    assert len(sft_records) == 18  # 20 - 1 val - 1 test theo val_ratio=0.05, test_ratio=0.05
    assert [m["role"] for m in sft_records[0]["messages"]] == ["system", "user", "assistant"]


def test_gated_vlsp_datasets_fail_fast_without_hf_token_and_cli_flags(
    configs_dir: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    gated_cfg = cfg.model_copy(
        update={
            "base": cfg.base.model_copy(
                update={
                    "datasets": cfg.base.datasets.model_copy(
                        update={
                            "legal_corpus": cfg.base.datasets.legal_corpus.model_copy(
                                update={
                                    "hf_repo_id": "longstnguyen/vlsp2025-legal-corpus",
                                    "gated": True,
                                }
                            ),
                            "legal_qa": cfg.base.datasets.legal_qa.model_copy(
                                update={
                                    "hf_repo_id": "longstnguyen/vlsp2025-qa-non-reasoning",
                                    "gated": True,
                                }
                            ),
                        }
                    )
                }
            )
        }
    )

    with pytest.raises(RuntimeError, match=r"gated.*vlsp2025-legal-corpus"):
        load_vlsp_legal_corpus(gated_cfg, max_documents=5)

    with pytest.raises(RuntimeError, match=r"gated.*vlsp2025-qa-non-reasoning"):
        load_vlsp_qa_non_reasoning(gated_cfg, max_samples=5)

    ext_args = build_extractive_parser().parse_args(
        ["--mode", "train", "--use-hf-dataset", "--eval-split", "test"]
    )
    assert ext_args.use_hf_dataset is True
    assert ext_args.eval_split == "test"

    qlora_args = build_qlora_parser().parse_args(
        ["--mode", "train", "--dataset-source", "vlsp_qa_hf", "--max-samples", "500"]
    )
    assert qlora_args.dataset_source == "vlsp_qa_hf"
    assert qlora_args.max_samples == 500


def test_public_combo_thangvip_and_namsyntax_end_to_end(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    # 1. Gom điều luật & tách QA từ `thangvip/vietnamese-legal-qa`
    thangvip_rows = [
        {
            "doc_name": "Luật Địa chất và Khoáng sản của Quốc hội, số 54/2024/QH15",
            "doc_type_name": "Luật",
            "article_content": (
                "Điều 5. Nguyên tắc hội nhập và hợp tác quốc tế\n\n"
                "1. Hoạt động hợp tác quốc tế được thực hiện trong nghiên cứu địa chất."
            ),
            "generated_qa_pairs": [
                {
                    "question": "Theo Điều 5 Luật 54/2024/QH15, hợp tác quốc tế thực hiện ở đâu?",
                    "answer": "Theo Khoản 1 Điều 5, thực hiện trong nghiên cứu địa chất.",
                    "difficulty": "easy",
                    "question_type": "factual",
                }
            ],
        },
        {
            "doc_name": "Luật Địa chất và Khoáng sản của Quốc hội, số 54/2024/QH15",
            "doc_type_name": "Luật",
            "article_content": (
                "Điều 6. Trách nhiệm quản lý nhà nước\n\n"
                "1. Chính phủ thống nhất quản lý nhà nước về địa chất và khoáng sản."
            ),
            "generated_qa_pairs": [],
        },
    ]
    grouped_docs = group_thangvip_articles_to_documents(
        thangvip_rows, repo_id="thangvip/vietnamese-legal-qa"
    )
    assert len(grouped_docs) == 1
    assert grouped_docs[0].doc_id == "law_54_2024_QH15"
    assert "### Điều 5." in grouped_docs[0].markdown_content
    assert "### Điều 6." in grouped_docs[0].markdown_content

    qa_items = parse_thangvip_qa_row(thangvip_rows[0], row_index=0)
    assert len(qa_items) == 1
    assert "54/2024/QH15" in qa_items[0].cited_law_refs
    assert "Điều 5" in qa_items[0].cited_law_refs

    # 2. Adapter `NamSyntax/Vietnamese-Legal-QA-RAG` 3 nhánh + `run_rag_benchmark_eval`
    ns_rows = [
        {
            "question": "Thời hạn cấp giấy phép môi trường tối đa là bao nhiêu ngày?",
            "ground_truth_context": [
                "Thời hạn cấp giấy phép môi trường không quá 45 ngày "
                "đối với dự án thuộc thẩm quyền Bộ."
            ],
            "ground_truth_answer": "Không quá 45 ngày.",
            "question_type": "factoid",
        },
        {
            "question": "So sánh quy chuẩn kỹ thuật môi trường và tiêu chuẩn môi trường?",
            "ground_truth_context": [
                "Quy chuẩn kỹ thuật môi trường là quy định bắt buộc áp dụng.",
                "Tiêu chuẩn môi trường là quy định tự nguyện áp dụng.",
            ],
            "ground_truth_answer": "Quy chuẩn bắt buộc áp dụng, tiêu chuẩn tự nguyện áp dụng.",
            "question_type": "multi-hop",
        },
        {
            "question": "Mức phạt tiền khi không có giấy phép nhập khẩu phế liệu là bao nhiêu?",
            "ground_truth_context": [
                "Thời hạn cấp giấy phép môi trường không quá 45 ngày "
                "đối với dự án thuộc thẩm quyền Bộ."
            ],
            "ground_truth_answer": "Tài liệu không đề cập",
            "question_type": "unanswerable",
        },
    ]
    parsed_bench = [
        s
        for idx, r in enumerate(ns_rows)
        if (s := parse_namsyntax_rag_row(r, index=idx)) is not None
    ]
    assert [s.question_type for s in parsed_bench] == ["factoid", "multi-hop", "unanswerable"]
    assert parsed_bench[2].is_unanswerable is True

    docs, ret_cases, rag_cases = build_namsyntax_corpus_and_cases(parsed_bench)
    # 3 context duy nhất (ngữ cảnh lặp ở mẫu unanswerable được khử trùng)
    assert len(docs) == 3
    assert len(ret_cases) == 2
    assert len(rag_cases) == 3

    report, md_path = run_rag_benchmark_eval(
        cfg,
        benchmark_samples=parsed_bench,
        embedder_backend="mock",
        reranker_backend="mock",
        output_dir=tmp_path / "rag_bench_out",
    )
    assert report.num_samples == 3
    assert report.hallucination_rate == 0.0
    assert report.abstention_accuracy == 1.0
    assert md_path.is_file()

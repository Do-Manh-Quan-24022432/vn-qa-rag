"""Unit tests cho Prompt Builder, Citation Verifier, LLM Backends và chuẩn bị QLoRA SFT."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import httpx
import pytest

from src.config import load_config
from src.evaluation.rag_eval import evaluate_with_ragas
from src.generation.citation_verifier import (
    extract_citation_ids,
    verify_citations,
)
from src.generation.generator import OpenAICompatibleLLMBackend
from src.generation.prompting import build_verifiable_rag_prompt, format_qlora_sft_example
from src.generation.qlora_train import (
    build_arg_parser,
    build_qlora_sft_records_from_viquad,
    run_qlora_training,
    save_sft_jsonl,
)
from src.ingestion.parser import SectionMetadata
from src.ingestion.text_utils import PyviWordSegmenter
from src.retrieval.hybrid import RetrievedParent


def _sample_parents() -> list[RetrievedParent]:
    return [
        RetrievedParent(
            parent_id="doc:p0001",
            doc_id="quy_che_mau",
            text="Học bổng loại Xuất sắc yêu cầu điểm từ 3,60 trở lên và hưởng 120% học phí.",
            char_start=100,
            char_end=175,
            metadata=SectionMetadata(
                doc_id="quy_che_mau",
                dieu="Điều 5",
                section_path="Chương III > Điều 5",
                is_table=True,
            ),
            score=0.95,
            rank=1,
            matched_child_ids=["doc:p0001:c000"],
            matched_child_spans=[(100, 175)],
        ),
        RetrievedParent(
            parent_id="doc:p0002",
            doc_id="quy_che_mau",
            text="Sinh viên nộp đơn phúc khảo trong thời hạn 7 ngày làm việc.",
            char_start=200,
            char_end=259,
            metadata=SectionMetadata(
                doc_id="quy_che_mau",
                dieu="Điều 3",
                section_path="Chương II > Điều 3",
                is_table=False,
            ),
            score=0.82,
            rank=2,
            matched_child_ids=["doc:p0002:c000"],
            matched_child_spans=[(200, 259)],
        ),
    ]


def test_prompt_builder_numbers_contexts_and_formats_sft(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    parents = _sample_parents()

    bundle = build_verifiable_rag_prompt(
        "Điều kiện học bổng Xuất sắc là gì?",
        parents,
        cfg.generation.generator,
    )
    assert len(bundle.contexts) == 2
    assert (
        "[1] Nguồn: quy_che_mau | Mục: Chương III > Điều 5 | Loại: Bảng biểu" in bundle.user_prompt
    )
    assert "[2] Nguồn: quy_che_mau | Mục: Chương II > Điều 3" in bundle.user_prompt
    assert cfg.generation.generator.abstention_message in bundle.system_prompt

    sft = format_qlora_sft_example(
        "Điều kiện học bổng Xuất sắc là gì?",
        parents,
        "Học bổng Xuất sắc cần điểm từ 3,60 và hưởng 120% học phí [1].",
        cfg.generation.generator,
    )
    assert [m["role"] for m in sft["messages"]] == ["system", "user", "assistant"]


def test_citation_verifier_valid_invalid_hallucination_and_abstention(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    gen_cfg = cfg.generation.generator
    parents = _sample_parents()
    seg = PyviWordSegmenter()

    assert extract_citation_ids("Xem [1][2] và [1, 3] cũng như [2].") == [1, 2, 3]

    # 1. Câu trả lời hợp lệ có trích dẫn [1][2]
    ok = verify_citations(
        "Học bổng Xuất sắc hưởng 120% học phí [1] và hạn phúc khảo là 7 ngày làm việc [2].",
        parents,
        gen_cfg,
        segmenter=seg,
    )
    assert ok.is_valid is True
    assert ok.is_abstained is False
    assert ok.cited_ids == [1, 2]
    assert len(ok.verified_citations) == 2
    assert ok.verified_citations[0].highlight_spans == [(100, 175)]
    assert ok.unsupported_numbers == []

    # 2. Chỉ số ngoài phạm vi [9]
    bad_idx = verify_citations(
        "Học bổng Xuất sắc hưởng 120% học phí [9].",
        parents,
        gen_cfg,
        segmenter=seg,
    )
    assert bad_idx.is_valid is False
    assert bad_idx.invalid_ids == [9]

    # 3. Thiếu trích dẫn nội tuyến
    no_cit = verify_citations(
        "Học bổng Xuất sắc hưởng 120% học phí.",
        parents,
        gen_cfg,
        segmenter=seg,
    )
    assert no_cit.is_valid is False
    assert no_cit.missing_citations is True

    # 4. Bịa đặt con số không có trong nguồn -> phát hiện ảo giác và ép từ chối nếu bật cờ
    hallucinated = verify_citations(
        "Học bổng Xuất sắc hưởng 500% học phí [1].",
        parents,
        gen_cfg,
        segmenter=seg,
        enforce_abstention_on_failure=True,
    )
    assert hallucinated.is_valid is False
    assert hallucinated.unsupported_numbers == ["500%"]
    assert hallucinated.is_abstained is True
    assert hallucinated.final_answer == gen_cfg.abstention_message

    # 5. Từ chối trả lời hợp lệ (Abstention)
    abstained = verify_citations(gen_cfg.abstention_message, parents, gen_cfg, segmenter=seg)
    assert abstained.is_valid is True
    assert abstained.is_abstained is True
    assert abstained.support_ratio == 1.0


def test_openai_compatible_backend_generate_and_stream_with_mock_transport(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    bundle = build_verifiable_rag_prompt("Câu hỏi?", _sample_parents(), cfg.generation.generator)

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse_payload = (
                'data: {"choices":[{"delta":{"content":"Học bổng "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"120% [1]."}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_payload.encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Học bổng 120% [1]."}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    backend = OpenAICompatibleLLMBackend(
        base_url="http://mock-llm/v1",
        api_key="test-key",
        http_client=client,
    )

    assert backend.generate(bundle, cfg.generation.generator) == "Học bổng 120% [1]."
    streamed = "".join(backend.stream_generate(bundle, cfg.generation.generator))
    assert streamed == "Học bổng 120% [1]."


def test_qlora_sft_prep_colab_notebook_and_lazy_guards(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    tiny_viquad = cfg.resolve_path(cfg.base.paths.tiny_viquad_path)

    records = build_qlora_sft_records_from_viquad(tiny_viquad, cfg)
    assert len(records) == 10
    answerable = [r for r in records if not r["is_impossible"]]
    impossible = [r for r in records if r["is_impossible"]]
    assert len(answerable) == 6
    assert len(impossible) == 4
    assert all("[1]" in r["messages"][-1]["content"] for r in answerable)
    assert all(
        r["messages"][-1]["content"] == cfg.generation.generator.abstention_message
        for r in impossible
    )

    out_jsonl = save_sft_jsonl(records, tmp_path / "qlora_sft.jsonl")
    lines = out_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    for line in lines:
        parsed_rec = json.loads(line)
        assert [m["role"] for m in parsed_rec["messages"]] == ["system", "user", "assistant"]
        for msg in parsed_rec["messages"]:
            assert msg["content"].strip()
            assert unicodedata.is_normalized("NFC", msg["content"])

    parser = build_arg_parser()
    assert parser.parse_args(["--mode", "overfit"]).mode == "overfit"

    nb_path = project_root / "notebooks" / "02_train_qlora_colab.ipynb"
    assert nb_path.is_file()
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    joined_src = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "python -m src.generation.qlora_train --mode overfit" in joined_src
    assert "--mode train" in joined_src

    try:
        import peft  # noqa: F401
        import trl  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="Google Colab"):
            run_qlora_training(cfg, dataset_path=tiny_viquad, overfit_only=True)

    try:
        import ragas  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="ragas"):
            evaluate_with_ragas([], [], cfg)

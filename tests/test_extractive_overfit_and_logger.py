"""Unit & Overfit-1-Batch tests offline cho Extractive QA, JSONL Logger và Colab launcher."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from src.config import load_config
from src.evaluation.logger import (
    CitationSpanLog,
    EvalLogRecord,
    LatencyBreakdown,
    RegressionJSONLLogger,
    RetrievedChunkLog,
)
from src.extractive.dataset import WhitespaceSubwordTokenizer, load_viquad2_examples
from src.extractive.model import (
    NumpyLinearSpanModel,
    TrainableExtractiveModelProtocol,
    load_hf_extractive_model_and_tokenizer,
)
from src.extractive.trainer import (
    build_arg_parser,
    run_hf_overfit_one_batch,
    run_overfit_one_batch_with_model,
    select_balanced_tiny_batch,
)
from src.ingestion.text_utils import PyviWordSegmenter, is_nfc


def test_overfit_one_batch_offline_on_tiny_viquad(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    tiny_path = cfg.resolve_path(cfg.base.paths.tiny_viquad_path)
    examples = load_viquad2_examples(tiny_path)

    balanced = select_balanced_tiny_batch(examples, cfg.extractive.overfit_one_batch.batch_size)
    assert len(balanced) == 4
    assert any(not ex.is_impossible for ex in balanced)
    assert any(ex.is_impossible for ex in balanced)

    model = NumpyLinearSpanModel(feature_buckets=1024, seed=cfg.base.project.seed)
    assert isinstance(model, TrainableExtractiveModelProtocol)

    report = run_overfit_one_batch_with_model(
        model,
        WhitespaceSubwordTokenizer(),
        examples,
        cfg,
        segmenter=PyviWordSegmenter(),
        learning_rate_override=1.2,
        log_dir=tmp_path / "logs",
        run_id="test_overfit_run",
    )

    assert report.passed is True
    assert report.final_loss < report.initial_loss
    assert report.final_loss <= cfg.extractive.overfit_one_batch.target_max_loss
    assert report.eval_result.overall.exact == pytest.approx(1.0)
    assert report.eval_result.has_ans.f1 == pytest.approx(1.0)
    assert report.eval_result.no_ans.exact == pytest.approx(1.0)

    assert report.log_path is not None
    records = RegressionJSONLLogger.read_records(Path(report.log_path))
    assert len(records) == 4
    assert {r.route for r in records} == {"extractive", "abstain"}
    assert all(r.config_hash == cfg.config_hash() for r in records)

    saved_head = model.save(tmp_path / "ckpt")
    assert saved_head.is_file()


def test_regression_jsonl_logger_schema_nfc_and_compare_runs(
    configs_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    cfg_hash = cfg.config_hash()

    base_logger = RegressionJSONLLogger(tmp_path, "baseline_m2")
    cand_logger = RegressionJSONLLogger(tmp_path, "candidate_m2")

    nfd_q = unicodedata.normalize("NFD", "Mức học bổng loại Giỏi là bao nhiêu?")
    base_logger.log_record(
        EvalLogRecord(
            run_id="baseline_m2",
            milestone="milestone_2",
            config_hash=cfg_hash,
            sample_id="tiny-06",
            question=nfd_q,
            retrieved_chunks=[
                RetrievedChunkLog(
                    chunk_id="c1",
                    parent_id="p1",
                    doc_id="quy_che_mau",
                    rank=1,
                    score=0.92,
                    text="Học bổng loại Giỏi hưởng 110% mức học phí học kỳ.",
                )
            ],
            route="extractive",
            prompt=None,
            answer="110% mức học phí",
            citations=[
                CitationSpanLog(
                    citation_id=1,
                    doc_id="quy_che_mau",
                    char_start=25,
                    char_end=41,
                    text="110% mức học phí",
                )
            ],
            latency_ms=LatencyBreakdown(inference_ms=12.4, total_ms=12.4),
            metrics={"em": 0.0, "f1": 0.8},
        )
    )
    cand_logger.log_record(
        EvalLogRecord(
            run_id="candidate_m2",
            milestone="milestone_2",
            config_hash=cfg_hash,
            sample_id="tiny-06",
            question=nfd_q,
            route="extractive",
            answer="110% mức học phí học kỳ",
            latency_ms=LatencyBreakdown(inference_ms=11.1, total_ms=11.1),
            metrics={"em": 1.0, "f1": 1.0},
        )
    )

    raw_text = base_logger.log_path.read_text(encoding="utf-8")
    assert "Mức học bổng" in raw_text  # ensure_ascii=False giữ nguyên tiếng Việt UTF-8
    assert is_nfc(raw_text)

    base_records = RegressionJSONLLogger.read_records(base_logger.log_path)
    assert len(base_records) == 1
    assert is_nfc(base_records[0].question)

    diff = RegressionJSONLLogger.compare_runs(
        base_logger.log_path,
        cand_logger.log_path,
        metric_keys=("em", "f1"),
    )
    assert diff["em"]["delta"] == pytest.approx(1.0)
    assert diff["f1"]["delta"] == pytest.approx(0.2)


def test_hf_loader_reports_clear_error_without_ml_extras(
    configs_dir: Path,
    project_root: Path,
) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="Google Colab"):
            load_hf_extractive_model_and_tokenizer(cfg)


def test_trainer_cli_parser_and_thin_colab_notebook(project_root: Path) -> None:
    parser = build_arg_parser()
    parsed = parser.parse_args(["--mode", "overfit", "--device", "cuda"])
    assert parsed.mode == "overfit"
    assert parsed.device == "cuda"

    nb_path = project_root / "notebooks" / "01_train_extractive_colab.ipynb"
    assert nb_path.is_file()
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    joined_src = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "python -m src.extractive.trainer --mode overfit" in joined_src
    assert "python -m src.extractive.trainer" in joined_src
    assert "--mode train" in joined_src


@pytest.mark.slow
@pytest.mark.colab
def test_colab_real_phobert_overfit_one_batch(configs_dir: Path, project_root: Path) -> None:
    """Bài test Lớp 2 thật với PhoBERT-v2 — chỉ chạy trên Google Colab hoặc khi bật `-m colab`."""
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)
    report = run_hf_overfit_one_batch(cfg)
    assert report.passed is True

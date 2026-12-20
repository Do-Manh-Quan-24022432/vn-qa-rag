"""Unit tests cho bộ nạp cấu hình hợp nhất src/config.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import (
    ExtractiveModelConfig,
    HybridConfig,
    IngestionConfig,
    load_config,
)


def test_load_default_configs(configs_dir: Path, project_root: Path) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    assert cfg.base.project.name == "vn-qa-rag"
    assert cfg.base.project.seed == 42
    assert cfg.base.nlp.unicode_form == "NFC"
    assert cfg.base.nlp.word_segmenter == "pyvi"

    assert cfg.extractive.model.backbone == "vinai/phobert-base-v2"
    assert cfg.extractive.model.doc_stride < cfg.extractive.model.max_length
    assert cfg.extractive.training.runtime_target == "colab"

    assert cfg.retrieval.qdrant.mode == "local"
    assert cfg.retrieval.hybrid.fusion_method == "rrf"
    assert cfg.retrieval.hybrid.rrf_k == 60

    assert cfg.generation.generator.require_inline_citations is True
    assert cfg.generation.qlora.runtime_target == "colab"
    assert cfg.generation.qlora.load_in_4bit is True


def test_resolve_path_to_tiny_files(configs_dir: Path, project_root: Path) -> None:
    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=False)

    viquad_path = cfg.resolve_path(cfg.base.paths.tiny_viquad_path)
    reg_path = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)

    assert viquad_path.is_file()
    assert reg_path.is_file()


def test_env_overrides_applied(
    configs_dir: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "colab_t4")
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    cfg = load_config(configs_dir, project_root=project_root, use_env_overrides=True)

    assert cfg.base.project.environment == "colab_t4"
    assert cfg.retrieval.qdrant.mode == "server"
    assert cfg.retrieval.qdrant.url == "http://qdrant:6333"
    assert cfg.generation.generator.model_name == "Qwen/Qwen2.5-7B-Instruct"


def test_config_hash_deterministic_and_excludes_secrets(
    configs_dir: Path,
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    cfg_a = load_config(configs_dir, project_root=project_root, use_env_overrides=True)

    monkeypatch.setenv("HF_TOKEN", "hf_secret_token_123")
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-key-456")
    cfg_b = load_config(configs_dir, project_root=project_root, use_env_overrides=True)

    hash_a = cfg_a.config_hash()
    hash_b = cfg_b.config_hash()
    assert len(hash_a) == 64
    assert hash_a == hash_b

    cfg_modified = cfg_a.model_copy(
        update={
            "base": cfg_a.base.model_copy(
                update={"project": cfg_a.base.project.model_copy(update={"seed": 99})}
            )
        }
    )
    assert cfg_modified.config_hash() != hash_a


def test_load_config_missing_dir_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"base\.yaml"):
        load_config(tmp_path / "nonexistent", use_env_overrides=False)


def test_config_validators_fail_fast() -> None:
    with pytest.raises(ValidationError, match="doc_stride"):
        ExtractiveModelConfig(
            backbone="vinai/phobert-base-v2",
            use_word_segmentation=True,
            max_length=256,
            doc_stride=256,
            max_query_length=64,
            max_answer_length=30,
            n_best_size=10,
        )

    with pytest.raises(ValidationError, match="child_chunk_size"):
        IngestionConfig(
            parent_chunk_size=300,
            parent_chunk_overlap=50,
            child_chunk_size=500,
            child_chunk_overlap=50,
        )

    with pytest.raises(ValidationError, match="bm25_weight"):
        HybridConfig(
            fusion_method="rrf",
            rrf_k=60,
            bm25_weight=0.0,
            dense_weight=0.0,
            rrf_top_n=10,
        )

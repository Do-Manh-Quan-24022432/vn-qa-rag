"""Bộ nạp cấu hình hợp nhất từ configs/*.yaml và biến môi trường (.env)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"

EnvironmentProfile = Literal["local_smoke", "local_demo", "colab_t4", "colab_a100"]
WordSegmenterType = Literal["pyvi", "vncorenlp", "whitespace"]
QdrantMode = Literal["local", "server"]
LLMProvider = Literal["openai_compatible", "groq", "gemini", "openai", "ollama", "hf_local"]


class ProjectConfig(BaseModel):
    """Thông tin chung của dự án và seed tái lập."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    environment: EnvironmentProfile = "local_smoke"
    seed: int = Field(ge=0)


class PathsConfig(BaseModel):
    """Đường dẫn dữ liệu, checkpoint và thư mục log đánh giá."""

    model_config = ConfigDict(extra="forbid")

    data_raw_dir: str
    data_processed_dir: str
    data_tiny_dir: str
    tiny_viquad_path: str
    tiny_regulation_path: str
    checkpoint_dir: str
    eval_log_dir: str


class NLPConfig(BaseModel):
    """Cấu hình tiền xử lý tiếng Việt dùng chung cho Extractive QA, BM25 và Evaluation."""

    model_config = ConfigDict(extra="forbid")

    unicode_form: Literal["NFC"] = "NFC"
    word_segmenter: WordSegmenterType = "pyvi"
    vncorenlp_save_dir: str = "checkpoints/vncorenlp"
    lowercase_for_bm25: bool = True
    strip_punctuation_for_eval: bool = True


class ExtractiveDatasetConfig(BaseModel):
    """Cấu hình nguồn dữ liệu Hugging Face cho Milestone 2 (`taidng/UIT-ViQuAD2.0`)."""

    model_config = ConfigDict(extra="forbid")

    hf_repo_id: str = Field(min_length=1)
    train_split: str = "train"
    validation_split: str = "validation"
    test_split: str = "test"
    max_train_samples: int | None = Field(default=None, ge=1)
    max_eval_samples: int | None = Field(default=None, ge=1)
    offset_repair_window: int = Field(default=24, ge=0)
    gated: bool = False


class LegalCorpusDatasetConfig(BaseModel):
    """Cấu hình kho văn bản luật (mặc định `thangvip/vietnamese-legal-qa` public hoặc VLSP 2025)."""

    model_config = ConfigDict(extra="forbid")

    hf_repo_id: str = Field(min_length=1)
    split: str = "train"
    max_documents: int | None = Field(default=300, ge=1)
    skip_deprecated: bool = False
    export_jsonl_path: str = "data/processed/vlsp_legal_docs.jsonl"
    gated: bool = False


class LegalQADatasetConfig(BaseModel):
    """Cấu hình tập QA pháp luật (mặc định `thangvip/vietnamese-legal-qa` public hoặc VLSP 2025)."""

    model_config = ConfigDict(extra="forbid")

    hf_repo_id: str = Field(min_length=1)
    split: str = "train"
    val_ratio: float = Field(default=0.05, gt=0.0, lt=0.5)
    test_ratio: float = Field(default=0.05, gt=0.0, lt=0.5)
    max_train_samples: int | None = Field(default=None, ge=1)
    max_eval_samples: int | None = Field(default=200, ge=1)
    gated: bool = False

    @model_validator(mode="after")
    def validate_split_ratios(self) -> LegalQADatasetConfig:
        if self.val_ratio + self.test_ratio >= 0.8:
            raise ValueError("Tổng val_ratio và test_ratio phải nhỏ hơn 0.8.")
        return self


class RAGBenchmarkDatasetConfig(BaseModel):
    """Cấu hình bộ benchmark RAG pháp luật 3 nhánh (`NamSyntax/Vietnamese-Legal-QA-RAG`)."""

    model_config = ConfigDict(extra="forbid")

    hf_repo_id: str = Field(min_length=1)
    split: str = "train"
    max_samples: int | None = Field(default=None, ge=1)
    export_jsonl_path: str = "data/processed/legal_rag_benchmark.jsonl"
    gated: bool = False


class DatasetsConfig(BaseModel):
    """Cấu hình tập trung cho toàn bộ bộ dữ liệu Hugging Face của Milestone 2–5."""

    model_config = ConfigDict(extra="forbid")

    extractive: ExtractiveDatasetConfig
    legal_corpus: LegalCorpusDatasetConfig
    legal_qa: LegalQADatasetConfig
    rag_benchmark: RAGBenchmarkDatasetConfig = Field(
        default_factory=lambda: RAGBenchmarkDatasetConfig(
            hf_repo_id="NamSyntax/Vietnamese-Legal-QA-RAG"
        )
    )


class ServerConfig(BaseModel):
    """Cấu hình máy chủ API & UI proxy đọc từ `configs/base.yaml` và `.env`."""

    model_config = ConfigDict(extra="forbid")

    api_base_url: str = Field(min_length=1)
    ui_host: str = Field(min_length=1)
    ui_port: int = Field(ge=1, le=65535)
    proxy_timeout_seconds: float = Field(gt=0.0)
    max_upload_size_mb: int = Field(default=25, ge=1, le=512)
    max_recent_traces: int = Field(default=500, ge=10)
    max_feedback_history: int = Field(default=1000, ge=10)


class BaseConfig(BaseModel):
    """Cấu hình lõi từ configs/base.yaml."""

    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig
    paths: PathsConfig
    nlp: NLPConfig
    datasets: DatasetsConfig
    server: ServerConfig


class ExtractiveModelConfig(BaseModel):
    """Thông số mô hình và cửa sổ trượt doc_stride cho Extractive QA."""

    model_config = ConfigDict(extra="forbid")

    backbone: str = Field(min_length=1)
    use_word_segmentation: bool = True
    max_length: int = Field(gt=32)
    doc_stride: int = Field(gt=0)
    max_query_length: int = Field(gt=0)
    max_answer_length: int = Field(gt=0)
    n_best_size: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_window_bounds(self) -> ExtractiveModelConfig:
        if self.doc_stride >= self.max_length:
            raise ValueError("doc_stride phải nhỏ hơn max_length.")
        if self.max_query_length >= self.max_length:
            raise ValueError("max_query_length phải nhỏ hơn max_length.")
        return self


class NoAnswerConfig(BaseModel):
    """Ngưỡng và dải quét tối ưu No-Answer theo chuẩn UIT-ViQuAD 2.0."""

    model_config = ConfigDict(extra="forbid")

    threshold: float = 0.0
    sweep_min: float = -5.0
    sweep_max: float = 5.0
    sweep_steps: int = Field(default=101, ge=2)

    @model_validator(mode="after")
    def validate_sweep_range(self) -> NoAnswerConfig:
        if self.sweep_min >= self.sweep_max:
            raise ValueError("sweep_min phải nhỏ hơn sweep_max.")
        return self


class ExtractiveTrainingConfig(BaseModel):
    """Siêu tham số huấn luyện Extractive QA (mặc định tối ưu cho Google Colab)."""

    model_config = ConfigDict(extra="forbid")

    runtime_target: Literal["colab", "local"] = "colab"
    output_dir: str
    num_train_epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    warmup_ratio: float = Field(ge=0.0, le=1.0)
    per_device_train_batch_size: int = Field(ge=1)
    per_device_eval_batch_size: int = Field(ge=1)
    gradient_accumulation_steps: int = Field(ge=1)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    fp16: bool = True
    bf16: bool = False
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    logging_steps: int = Field(ge=1)


class OverfitOneBatchConfig(BaseModel):
    """Thông số bài kiểm thử Overfit-1-Batch trước khi huấn luyện thật."""

    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(ge=1)
    num_steps: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    target_max_loss: float = Field(gt=0.0)
    target_min_em: float = Field(ge=0.0, le=1.0)


class ExtractiveConfig(BaseModel):
    """Cấu hình đầy đủ từ configs/extractive.yaml."""

    model_config = ConfigDict(extra="forbid")

    model: ExtractiveModelConfig
    no_answer: NoAnswerConfig
    training: ExtractiveTrainingConfig
    overfit_one_batch: OverfitOneBatchConfig


class IngestionConfig(BaseModel):
    """Cấu hình phân tách tài liệu có bảng biểu và Parent-Child chunking."""

    model_config = ConfigDict(extra="forbid")

    preserve_markdown_tables: bool = True
    repeat_table_header_on_split: bool = True
    detect_vietnamese_hierarchy: bool = True
    parent_chunk_size: int = Field(gt=0)
    parent_chunk_overlap: int = Field(ge=0)
    child_chunk_size: int = Field(gt=0)
    child_chunk_overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_chunk_bounds(self) -> IngestionConfig:
        if self.parent_chunk_overlap >= self.parent_chunk_size:
            raise ValueError("parent_chunk_overlap phải nhỏ hơn parent_chunk_size.")
        if self.child_chunk_overlap >= self.child_chunk_size:
            raise ValueError("child_chunk_overlap phải nhỏ hơn child_chunk_size.")
        if self.child_chunk_size > self.parent_chunk_size:
            raise ValueError("child_chunk_size không được lớn hơn parent_chunk_size.")
        return self


class BM25Config(BaseModel):
    """Thông số truy hồi từ khóa BM25."""

    model_config = ConfigDict(extra="forbid")

    k1: float = Field(gt=0.0)
    b: float = Field(ge=0.0, le=1.0)
    top_k: int = Field(ge=1)


class DenseConfig(BaseModel):
    """Thông số Dense Embedding."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1)
    embedding_dim: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    upsert_batch_size: int = Field(default=128, ge=1)
    normalize_embeddings: bool = True
    top_k: int = Field(ge=1)


class QdrantConfig(BaseModel):
    """Cấu hình kết nối Qdrant (local nhúng hoặc server Docker)."""

    model_config = ConfigDict(extra="forbid")

    mode: QdrantMode = "local"
    local_path: str = "qdrant_local"
    url: str = "http://localhost:6333"
    collection_name: str = Field(min_length=1)
    distance: Literal["Cosine", "Dot", "Euclid"] = "Cosine"


class HybridConfig(BaseModel):
    """Cấu hình hợp nhất kết quả BM25 + Dense bằng RRF."""

    model_config = ConfigDict(extra="forbid")

    fusion_method: Literal["rrf"] = "rrf"
    rrf_k: int = Field(ge=1)
    bm25_weight: float = Field(ge=0.0)
    dense_weight: float = Field(ge=0.0)
    rrf_top_n: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_weights(self) -> HybridConfig:
        if self.bm25_weight + self.dense_weight <= 0.0:
            raise ValueError("Tổng bm25_weight và dense_weight phải dương.")
        return self


class RerankerConfig(BaseModel):
    """Cấu hình Cross-Encoder Reranker."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    model_name: str = Field(min_length=1)
    top_k: int = Field(ge=1)
    min_score: float = 0.0


class RetrievalConfig(BaseModel):
    """Cấu hình đầy đủ từ configs/retrieval.yaml."""

    model_config = ConfigDict(extra="forbid")

    ingestion: IngestionConfig
    bm25: BM25Config
    dense: DenseConfig
    qdrant: QdrantConfig
    hybrid: HybridConfig
    reranker: RerankerConfig


class DoclingConfig(BaseModel):
    """Cấu hình Docling phân tích PDF/DOCX/Markdown bảo toàn cấu trúc bảng biểu."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    do_ocr: bool = False
    do_table_structure: bool = True
    preserve_markdown_tables: bool = True
    supported_extensions: list[str] = Field(min_length=1)


class Combo1ChunkingConfig(BaseModel):
    """Cấu hình Parent-Child Chunking và SQLite Parent Docstore cho Combo 1."""

    model_config = ConfigDict(extra="forbid")

    preserve_markdown_tables: bool = True
    repeat_table_header_on_split: bool = True
    detect_vietnamese_hierarchy: bool = True
    parent_chunk_size: int = Field(gt=0)
    parent_chunk_overlap: int = Field(ge=0)
    child_chunk_size: int = Field(gt=0)
    child_chunk_overlap: int = Field(ge=0)
    docstore_sqlite_path: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_bounds(self) -> Combo1ChunkingConfig:
        if self.parent_chunk_overlap >= self.parent_chunk_size:
            raise ValueError("parent_chunk_overlap phải nhỏ hơn parent_chunk_size.")
        if self.child_chunk_overlap >= self.child_chunk_size:
            raise ValueError("child_chunk_overlap phải nhỏ hơn child_chunk_size.")
        if self.child_chunk_size > self.parent_chunk_size:
            raise ValueError("child_chunk_size không được lớn hơn parent_chunk_size.")
        return self


class Combo1BM25Config(BaseModel):
    """Thông số BM25 tiếng Việt kèm đường dẫn lưu/tải chỉ mục."""

    model_config = ConfigDict(extra="forbid")

    k1: float = Field(gt=0.0)
    b: float = Field(ge=0.0, le=1.0)
    top_k: int = Field(ge=1)
    index_path: str = Field(min_length=1)


class Combo1RRFConfig(BaseModel):
    """Thông số Reciprocal Rank Fusion (mặc định k=60)."""

    model_config = ConfigDict(extra="forbid")

    k: int = Field(ge=1)
    bm25_weight: float = Field(ge=0.0)
    dense_weight: float = Field(ge=0.0)
    top_n: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_weights(self) -> Combo1RRFConfig:
        if self.bm25_weight + self.dense_weight <= 0.0:
            raise ValueError("Tổng bm25_weight và dense_weight phải dương.")
        return self


class Combo1RerankerConfig(BaseModel):
    """Thông số Cross-Encoder Reranker (bge-reranker-v2-m3) và ngưỡng Early Abstention."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    model_name: str = Field(min_length=1)
    apply_sigmoid: bool = True
    top_k: int = Field(ge=1)
    min_score: float = 0.0
    early_abstention_threshold: float = 0.20


class Combo1RetrievalEvalConfig(BaseModel):
    """Cấu hình đánh giá Recall@k, MRR@k, NDCG@k và thư mục log JSONL."""

    model_config = ConfigDict(extra="forbid")

    ks: list[int] = Field(min_length=1)
    eval_log_dir: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_ks(self) -> Combo1RetrievalEvalConfig:
        if any(k <= 0 for k in self.ks):
            raise ValueError("Danh sách ks phải gồm các số nguyên dương.")
        return self


class RAGConfig(BaseModel):
    """Cấu hình Combo 1 Production đầy đủ từ configs/rag.yaml."""

    model_config = ConfigDict(extra="forbid")

    runtime_backend: Literal["auto", "bge", "mock"] = "auto"
    docling: DoclingConfig
    chunking: Combo1ChunkingConfig
    bm25: Combo1BM25Config
    qdrant: QdrantConfig
    dense: DenseConfig
    rrf: Combo1RRFConfig
    reranker: Combo1RerankerConfig
    evaluation: Combo1RetrievalEvalConfig


class GeneratorConfig(BaseModel):
    """Cấu hình LLM sinh câu trả lời kèm trích dẫn nội tuyến."""

    model_config = ConfigDict(extra="forbid")

    provider: LLMProvider = "openai_compatible"
    model_name: str = Field(min_length=1)
    temperature: float = Field(ge=0.0, le=2.0)
    top_p: float = Field(gt=0.0, le=1.0)
    max_new_tokens: int = Field(ge=1)
    timeout_seconds: int = Field(ge=1)
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_backoff_seconds: float = Field(default=0.5, gt=0.0)
    provider_base_urls: dict[str, str] = Field(default_factory=dict)
    offline_min_query_coverage: float = Field(default=0.45, ge=0.0, le=1.0)
    offline_max_sentences: int = Field(default=3, ge=1)
    require_inline_citations: bool = True
    min_citation_support_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    abstention_message: str = Field(min_length=1)
    citation_instruction: str = Field(min_length=1)
    no_citation_instruction: str = Field(min_length=1)
    system_prompt_template: str = Field(min_length=1)
    user_prompt_template: str = Field(min_length=1)


class RouterConfig(BaseModel):
    """Cấu hình Cascade Smart Router (Early Abstention -> Extractive Fast Path -> LLM Fallback)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_rerank_score: float = Field(default=0.20, ge=0.0, le=1.0)
    extractive_min_confidence: float = Field(ge=0.0, le=1.0)
    synthesis_keywords: list[str] = Field(default_factory=list)
    escalate_on_no_answer: bool = True


class SpanGroundingConfig(BaseModel):
    """Cấu hình Span Grounding ánh xạ trích dẫn [n] về tọa độ (start_char, end_char)."""

    model_config = ConfigDict(extra="forbid")

    prefer_extractive_grounder: bool = True
    min_sentence_overlap: float = Field(default=0.20, ge=0.0, le=1.0)
    max_span_chars: int = Field(default=320, ge=32)
    abstain_on_invalid_grounding: bool = True


class QLoRAConfig(BaseModel):
    """Cấu hình huấn luyện QLoRA 4-bit trên Google Colab."""

    model_config = ConfigDict(extra="forbid")

    runtime_target: Literal["colab", "local"] = "colab"
    base_model: str = Field(min_length=1)
    output_dir: str
    load_in_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: Literal["float16", "bfloat16"] = "float16"
    lora_r: int = Field(ge=1)
    lora_alpha: int = Field(ge=1)
    lora_dropout: float = Field(ge=0.0, le=1.0)
    target_modules: list[str] = Field(min_length=1)
    max_seq_length: int = Field(ge=128)
    gradient_checkpointing: bool = True
    num_train_epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    per_device_train_batch_size: int = Field(ge=1)
    gradient_accumulation_steps: int = Field(ge=1)
    logging_steps: int = Field(default=10, ge=1)
    save_strategy: str = "epoch"
    overfit_one_batch_steps: int = Field(ge=1)
    overfit_target_max_loss: float = Field(gt=0.0)


class EvaluationConfig(BaseModel):
    """Cấu hình chỉ số đánh giá RAGAS, ngưỡng Hallucination và thư mục xuất log JSONL."""

    model_config = ConfigDict(extra="forbid")

    ragas_metrics: list[str] = Field(min_length=1)
    hallucination_faithfulness_threshold: float = Field(ge=0.0, le=1.0)
    eval_log_dir: str = Field(default="outputs/eval_logs", min_length=1)


class GenerationConfig(BaseModel):
    """Cấu hình đầy đủ từ configs/generation.yaml."""

    model_config = ConfigDict(extra="forbid")

    generator: GeneratorConfig
    router: RouterConfig
    span_grounding: SpanGroundingConfig = Field(default_factory=SpanGroundingConfig)
    qlora: QLoRAConfig
    evaluation: EvaluationConfig


class EnvSettings(BaseSettings):
    """Biến môi trường và khóa bí mật nạp từ .env hoặc môi trường hệ điều hành."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: EnvironmentProfile | None = None
    extractive_checkpoint: str | None = None
    extractive_device: str | None = None
    docstore_path: str | None = None
    bm25_index_path: str | None = None
    qdrant_local_path: str | None = None
    qdrant_mode: QdrantMode | None = None
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    hf_token: SecretStr | None = None
    llm_provider: LLMProvider | None = None
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    colab_drive_root: str | None = None
    langfuse_enabled: bool = False
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None
    api_base_url: str | None = None
    ui_host: str | None = None
    ui_port: int | None = None


class AppConfig(BaseModel):
    """Đối tượng cấu hình hợp nhất toàn hệ thống."""

    model_config = ConfigDict(extra="forbid")

    base: BaseConfig
    extractive: ExtractiveConfig
    retrieval: RetrievalConfig
    generation: GenerationConfig
    rag: RAGConfig
    env: EnvSettings = Field(default_factory=EnvSettings)
    project_root: Path = PROJECT_ROOT

    @property
    def early_abstention_threshold(self) -> float:
        """Ngưỡng Early Abstention thống nhất giữa Retrieval Reranker và Cascade Router."""
        return self.generation.router.min_rerank_score

    def resolve_path(self, path_value: str | Path) -> Path:
        """Chuyển đường dẫn tương đối trong YAML thành đường dẫn tuyệt đối theo project_root."""
        candidate = Path(path_value)
        if candidate.is_absolute():
            return candidate
        return (self.project_root / candidate).resolve()

    def config_hash(self) -> str:
        """Tính mã băm SHA-256 ổn định của cấu hình YAML (loại trừ bí mật và project_root)."""
        payload = {
            "base": self.base.model_dump(mode="json"),
            "extractive": self.extractive.model_dump(mode="json"),
            "retrieval": self.retrieval.model_dump(mode="json"),
            "generation": self.generation.model_dump(mode="json"),
            "rag": self.rag.model_dump(mode="json"),
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_yaml_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình bắt buộc: {path}")
    raw = path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw)
    if not isinstance(loaded, dict):
        raise ValueError(f"Tệp cấu hình YAML phải chứa mapping ở cấp gốc: {path}")
    return loaded


def _apply_env_overrides(
    base: BaseConfig,
    extractive: ExtractiveConfig,
    retrieval: RetrievalConfig,
    generation: GenerationConfig,
    rag: RAGConfig,
    env: EnvSettings,
) -> tuple[BaseConfig, ExtractiveConfig, RetrievalConfig, GenerationConfig, RAGConfig]:
    if env.app_env is not None:
        base = base.model_copy(
            update={"project": base.project.model_copy(update={"environment": env.app_env})}
        )
        # Tự động bật bfloat16 khi chọn profile Colab A100
        if env.app_env == "colab_a100":
            extractive = extractive.model_copy(
                update={
                    "training": extractive.training.model_copy(update={"fp16": False, "bf16": True})
                }
            )
            generation = generation.model_copy(
                update={
                    "qlora": generation.qlora.model_copy(
                        update={"bnb_4bit_compute_dtype": "bfloat16"}
                    )
                }
            )

    server_updates: dict[str, Any] = {}
    if env.api_base_url:
        server_updates["api_base_url"] = env.api_base_url
    if env.ui_host:
        server_updates["ui_host"] = env.ui_host
    if env.ui_port is not None:
        server_updates["ui_port"] = env.ui_port
    if server_updates:
        base = base.model_copy(update={"server": base.server.model_copy(update=server_updates)})

    if env.docstore_path:
        rag = rag.model_copy(
            update={
                "chunking": rag.chunking.model_copy(
                    update={"docstore_sqlite_path": env.docstore_path}
                )
            }
        )
    if env.bm25_index_path:
        rag = rag.model_copy(
            update={"bm25": rag.bm25.model_copy(update={"index_path": env.bm25_index_path})}
        )

    qdrant_updates: dict[str, Any] = {}
    if env.qdrant_mode is not None:
        qdrant_updates["mode"] = env.qdrant_mode
    if env.qdrant_url:
        qdrant_updates["url"] = env.qdrant_url
    if env.qdrant_local_path:
        qdrant_updates["local_path"] = env.qdrant_local_path
    if qdrant_updates:
        retrieval = retrieval.model_copy(
            update={"qdrant": retrieval.qdrant.model_copy(update=qdrant_updates)}
        )
        rag = rag.model_copy(update={"qdrant": rag.qdrant.model_copy(update=qdrant_updates)})

    gen_updates: dict[str, Any] = {}
    if env.llm_provider is not None:
        gen_updates["provider"] = env.llm_provider
    if env.llm_model:
        gen_updates["model_name"] = env.llm_model
    if gen_updates:
        generation = generation.model_copy(
            update={"generator": generation.generator.model_copy(update=gen_updates)}
        )

    return base, extractive, retrieval, generation, rag


def load_config(
    config_dir: Path | None = None,
    *,
    env_file: Path | None = None,
    project_root: Path | None = None,
    use_env_overrides: bool = True,
) -> AppConfig:
    """Nạp và kiểm chứng toàn bộ cấu hình từ configs/*.yaml và biến môi trường."""
    resolved_config_dir = (config_dir or DEFAULT_CONFIG_DIR).resolve()
    resolved_root = (project_root or resolved_config_dir.parent).resolve()

    base = BaseConfig.model_validate(_read_yaml_file(resolved_config_dir / "base.yaml"))
    extractive = ExtractiveConfig.model_validate(
        _read_yaml_file(resolved_config_dir / "extractive.yaml")
    )
    retrieval = RetrievalConfig.model_validate(
        _read_yaml_file(resolved_config_dir / "retrieval.yaml")
    )
    generation = GenerationConfig.model_validate(
        _read_yaml_file(resolved_config_dir / "generation.yaml")
    )
    rag = RAGConfig.model_validate(_read_yaml_file(resolved_config_dir / "rag.yaml"))

    if use_env_overrides:
        env = EnvSettings(_env_file=env_file) if env_file is not None else EnvSettings()
        base, extractive, retrieval, generation, rag = _apply_env_overrides(
            base, extractive, retrieval, generation, rag, env
        )
    else:
        env = EnvSettings.model_construct()

    return AppConfig(
        base=base,
        extractive=extractive,
        retrieval=retrieval,
        generation=generation,
        rag=rag,
        env=env,
        project_root=resolved_root,
    )

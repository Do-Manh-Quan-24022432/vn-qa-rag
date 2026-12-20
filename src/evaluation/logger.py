"""Bộ ghi và so sánh log Regression Evaluation định dạng JSONL (Lớp kiểm thử 4)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.ingestion.text_utils import normalize_nfc

RouteType = Literal["extractive", "hybrid_rag", "abstain"]


class RetrievedChunkLog(BaseModel):
    """Thông tin một chunk truy hồi được ghi lại để phục vụ phân tích hồi quy."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    parent_id: str | None = None
    doc_id: str
    rank: int = Field(ge=1)
    score: float
    text: str

    @model_validator(mode="after")
    def enforce_nfc(self) -> RetrievedChunkLog:
        self.chunk_id = normalize_nfc(self.chunk_id)
        if self.parent_id is not None:
            self.parent_id = normalize_nfc(self.parent_id)
        self.doc_id = normalize_nfc(self.doc_id)
        self.text = normalize_nfc(self.text)
        return self


class CitationSpanLog(BaseModel):
    """Thông tin trích dẫn đã xác thực gắn với tọa độ văn bản gốc."""

    model_config = ConfigDict(extra="forbid")

    citation_id: int = Field(ge=1)
    doc_id: str
    parent_id: str | None = None
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str = ""

    @model_validator(mode="after")
    def enforce_nfc_and_bounds(self) -> CitationSpanLog:
        self.doc_id = normalize_nfc(self.doc_id)
        if self.parent_id is not None:
            self.parent_id = normalize_nfc(self.parent_id)
        self.text = normalize_nfc(self.text)
        if self.char_end < self.char_start:
            raise ValueError(f"char_end ({self.char_end}) phải >= char_start ({self.char_start}).")
        return self


class LatencyBreakdown(BaseModel):
    """Độ trễ chi tiết theo từng tầng xử lý (đơn vị: mili-giây)."""

    model_config = ConfigDict(extra="forbid")

    retrieval_ms: float = Field(default=0.0, ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    routing_ms: float = Field(default=0.0, ge=0.0)
    inference_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)


class EvalLogRecord(BaseModel):
    """Bản ghi Regression Evaluation chuẩn schema JSONL theo .agents/rules/testing-and-eval.md."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    milestone: str = Field(min_length=1)
    config_hash: str = Field(min_length=8)
    sample_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    retrieved_chunks: list[RetrievedChunkLog] = Field(default_factory=list)
    route: RouteType
    prompt: str | None = None
    answer: str
    citations: list[CitationSpanLog] = Field(default_factory=list)
    latency_ms: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    metrics: dict[str, float | int | bool | str] = Field(default_factory=dict)

    @field_validator("question", "answer", mode="before")
    @classmethod
    def ensure_nfc_text(cls, value: str) -> str:
        return normalize_nfc(value) if isinstance(value, str) else value


class RegressionJSONLLogger:
    """Quản lý ghi append-only và đọc/so sánh tệp log Regression Evaluation JSONL."""

    def __init__(self, log_dir: Path, run_id: str) -> None:
        if not run_id.strip():
            raise ValueError("run_id không được rỗng.")
        self.log_dir = Path(log_dir)
        self.run_id = run_id.strip()
        self.log_path = self.log_dir / f"{self.run_id}.jsonl"

    def log_record(self, record: EvalLogRecord) -> Path:
        """Ghi nối thêm một bản ghi JSONL chuẩn UTF-8 (`ensure_ascii=False`)."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.model_dump(mode="json"), ensure_ascii=False)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return self.log_path

    def log_many(self, records: Iterable[EvalLogRecord]) -> Path:
        """Ghi nối thêm nhiều bản ghi JSONL trong một lần mở tệp."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            for record in records:
                line = json.dumps(record.model_dump(mode="json"), ensure_ascii=False)
                fh.write(line + "\n")
        return self.log_path

    @staticmethod
    def read_records(path: Path) -> list[EvalLogRecord]:
        """Đọc và kiểm chứng schema toàn bộ bản ghi từ tệp JSONL."""
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp log JSONL: {path}")
        records: list[EvalLogRecord] = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"JSON lỗi cú pháp tại dòng {line_no} của {path}") from exc
                records.append(EvalLogRecord.model_validate(payload))
        return records

    @staticmethod
    def compare_runs(
        baseline_path: Path,
        candidate_path: Path,
        metric_keys: Sequence[str] = ("em", "f1"),
    ) -> dict[str, dict[str, float]]:
        """So sánh giá trị trung bình của các chỉ số số học giữa bản baseline và bản ứng viên."""
        base_records = RegressionJSONLLogger.read_records(baseline_path)
        cand_records = RegressionJSONLLogger.read_records(candidate_path)

        def _mean_metric(records: Sequence[EvalLogRecord], key: str) -> float:
            vals = [
                float(v)
                for r in records
                if key in r.metrics
                and isinstance((v := r.metrics[key]), int | float)
                and not isinstance(v, bool)
            ]
            return sum(vals) / len(vals) if vals else 0.0

        summary: dict[str, dict[str, float]] = {}
        for key in metric_keys:
            base_val = _mean_metric(base_records, key)
            cand_val = _mean_metric(cand_records, key)
            summary[key] = {
                "baseline": base_val,
                "candidate": cand_val,
                "delta": cand_val - base_val,
            }
        return summary

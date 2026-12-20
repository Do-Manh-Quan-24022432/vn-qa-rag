"""Langfuse Observability cho Combo 1: bọc 6 bước pipeline, giới hạn RAM & no-op an toàn."""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig
from src.ingestion.text_norm import normalize_nfc

PipelineSpanName = Literal[
    "retrieve",
    "rerank",
    "router",
    "extractive_qa",
    "llm_generate",
    "span_grounding",
]


class RecordedSpan(BaseModel):
    """Thông tin một span đã ghi nhận trong trace (phục vụ kiểm thử và phân tích lỗi)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    duration_ms: float = Field(ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)


class FeedbackRecord(BaseModel):
    """Bản ghi đánh giá phản hồi người dùng gắn với `trace_id`."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=1)
    helpful: bool
    score: float = Field(ge=0.0, le=1.0)
    comment: str = ""
    sent_to_langfuse: bool = False

    @model_validator(mode="after")
    def enforce_nfc(self) -> FeedbackRecord:
        self.trace_id = normalize_nfc(self.trace_id)
        self.comment = normalize_nfc(self.comment)
        return self


@dataclass(slots=True)
class ActiveSpan:
    """Handle span đang mở để gắn output/metadata trước khi đóng."""

    name: str
    _started_at: float
    _lf_span: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)

    def update(
        self,
        *,
        output: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if output:
            self.output.update(output)
        if metadata:
            self.metadata.update(metadata)


class TraceHandle:
    """Ngữ cảnh trace cho một truy vấn QA, bọc đủ 6 bước của Combo 1 Production."""

    def __init__(
        self,
        *,
        trace_id: str,
        name: str,
        lf_trace: Any | None = None,
    ) -> None:
        self.trace_id = trace_id
        self.name = name
        self._lf_trace = lf_trace
        self.spans: list[RecordedSpan] = []

    @contextmanager
    def span(
        self,
        name: PipelineSpanName,
        *,
        input_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ActiveSpan]:
        """Context manager mở và đóng span (no-op an toàn nếu Langfuse đang tắt)."""
        started = time.perf_counter()
        lf_span: Any | None = None
        if self._lf_trace is not None:
            try:
                lf_span = self._lf_trace.span(
                    name=name,
                    input=input_data or {},
                    metadata=metadata or {},
                )
            except Exception:
                lf_span = None

        handle = ActiveSpan(
            name=name,
            _started_at=started,
            _lf_span=lf_span,
            metadata=dict(metadata or {}),
        )
        try:
            yield handle
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
            self.spans.append(
                RecordedSpan(
                    name=name,
                    duration_ms=duration_ms,
                    metadata=handle.metadata,
                    output=handle.output,
                )
            )
            if lf_span is not None:
                with suppress(Exception):
                    lf_span.end(output=handle.output, metadata=handle.metadata)

    def finalize(
        self,
        *,
        output: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._lf_trace is not None:
            with suppress(Exception):
                self._lf_trace.update(output=output or {}, metadata=metadata or {})


class ObservabilityTracer:
    """Bộ quản lý Langfuse Tracing giới hạn RAM (`OrderedDict`/`deque`) và tự no-op khi tắt."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
        langfuse_client: Any | None = None,
        max_recent_traces: int = 500,
        max_feedback_history: int = 1000,
    ) -> None:
        self.requested_enabled = enabled
        self._client: Any | None = langfuse_client
        self.active_mode: Literal["langfuse", "noop"] = "noop"
        self._lock = threading.RLock()
        self._max_recent_traces = max(1, max_recent_traces)
        self.feedback_history: deque[FeedbackRecord] = deque(maxlen=max(1, max_feedback_history))
        self.recent_traces: OrderedDict[str, TraceHandle] = OrderedDict()

        if enabled:
            if self._client is not None:
                self.active_mode = "langfuse"
            else:
                self._client = self._init_langfuse_client(public_key, secret_key, host)
                if self._client is not None:
                    self.active_mode = "langfuse"

    @classmethod
    def from_config(
        cls,
        cfg: AppConfig,
        *,
        langfuse_client: Any | None = None,
    ) -> ObservabilityTracer:
        env = cfg.env
        srv = cfg.base.server
        pub = env.langfuse_public_key.get_secret_value() if env.langfuse_public_key else None
        sec = env.langfuse_secret_key.get_secret_value() if env.langfuse_secret_key else None
        return cls(
            enabled=env.langfuse_enabled,
            public_key=pub,
            secret_key=sec,
            host=env.langfuse_host,
            langfuse_client=langfuse_client,
            max_recent_traces=srv.max_recent_traces,
            max_feedback_history=srv.max_feedback_history,
        )

    @staticmethod
    def _init_langfuse_client(
        public_key: str | None,
        secret_key: str | None,
        host: str | None,
    ) -> Any | None:
        if not public_key or not secret_key:
            return None
        try:
            from langfuse import Langfuse
        except ImportError:
            return None
        kwargs: dict[str, Any] = {"public_key": public_key, "secret_key": secret_key}
        if host:
            kwargs["host"] = host
        return Langfuse(**kwargs)

    @property
    def is_langfuse_active(self) -> bool:
        return self.active_mode == "langfuse" and self._client is not None

    def start_trace(
        self,
        *,
        name: str = "vn_qa_rag_query",
        input_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> TraceHandle:
        resolved_id = trace_id or uuid.uuid4().hex
        lf_trace: Any | None = None
        if self.is_langfuse_active and self._client is not None:
            try:
                lf_trace = self._client.trace(
                    id=resolved_id,
                    name=name,
                    input=input_data or {},
                    metadata=metadata or {},
                )
            except Exception:
                lf_trace = None

        handle = TraceHandle(trace_id=resolved_id, name=name, lf_trace=lf_trace)
        with self._lock:
            self.recent_traces[resolved_id] = handle
            self.recent_traces.move_to_end(resolved_id)
            while len(self.recent_traces) > self._max_recent_traces:
                self.recent_traces.popitem(last=False)
        return handle

    def record_feedback(
        self,
        trace_id: str,
        *,
        helpful: bool,
        comment: str = "",
    ) -> FeedbackRecord:
        """Ghi nhận Thumbs Up/Down của người dùng lên Langfuse theo `trace_id` (an toàn khi tắt)."""
        score = 1.0 if helpful else 0.0
        clean_comment = normalize_nfc(comment.strip())
        sent = False
        if self.is_langfuse_active and self._client is not None:
            try:
                self._client.score(
                    trace_id=trace_id,
                    name="user_feedback",
                    value=score,
                    comment=clean_comment or None,
                )
                sent = True
            except Exception:
                sent = False

        record = FeedbackRecord(
            trace_id=trace_id,
            helpful=helpful,
            score=score,
            comment=clean_comment,
            sent_to_langfuse=sent,
        )
        with self._lock:
            self.feedback_history.append(record)
        return record

    def flush(self) -> None:
        """Đẩy toàn bộ batch span còn tồn đọng sang Langfuse khi shutdown máy chủ."""
        if self.is_langfuse_active and self._client is not None:
            flush_fn = getattr(self._client, "flush", None)
            if callable(flush_fn):
                with suppress(Exception):
                    flush_fn()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.requested_enabled,
                "mode": self.active_mode,
                "recorded_traces": len(self.recent_traces),
                "recorded_feedback": len(self.feedback_history),
            }

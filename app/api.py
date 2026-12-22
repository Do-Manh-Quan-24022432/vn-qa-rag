"""Máy chủ FastAPI Combo 1: Lifespan an toàn, Upload giới hạn RAM, SSE 5 event & Langfuse."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sse_starlette.sse import EventSourceResponse

from app.service import (
    DocumentDetail,
    DocumentSummary,
    LoadDatasetResponse,
    LocalDatasetInfo,
    QAService,
    QueryMode,
    SuggestedQuestion,
    create_default_service,
)
from src.generation.smart_router import CascadeQAResponse
from src.ingestion.parent_child_chunker import Combo1ParentChunk
from src.ingestion.text_norm import normalize_nfc
from src.observability.tracing import FeedbackRecord

STATIC_DIR = Path(__file__).resolve().parent / "static"
_UPLOAD_CHUNK_BYTES = 64 * 1024
logger = logging.getLogger("vn_qa_rag.api")


class QueryStreamRequest(BaseModel):
    """Yêu cầu hỏi đáp gửi tới `/api/v1/query/stream` (hỗ trợ 3 chế độ định tuyến)."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    mode: QueryMode = "auto_router"
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("question", mode="before")
    @classmethod
    def ensure_nfc_question(cls, value: str) -> str:
        return normalize_nfc(value).strip() if isinstance(value, str) else value


# Alias tương thích ngược cho bộ kiểm thử hồi quy
QARequest = QueryStreamRequest


class IngestDocumentRequest(BaseModel):
    """Yêu cầu nạp trực tiếp văn bản Markdown/quy chế bằng JSON từ giao diện Demo."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1, max_length=128)
    title: str = Field(default="", max_length=300)
    content: str = Field(min_length=1)

    @field_validator("doc_id", "title", mode="before")
    @classmethod
    def ensure_nfc_trimmed(cls, value: str) -> str:
        return normalize_nfc(value).strip() if isinstance(value, str) else value

    @field_validator("content", mode="before")
    @classmethod
    def ensure_nfc_nonblank_content(cls, value: str) -> str:
        if not isinstance(value, str):
            return value
        nfc = normalize_nfc(value)
        if not nfc.strip():
            raise ValueError("Nội dung tài liệu không được chỉ chứa khoảng trắng.")
        return nfc


class FeedbackRequest(BaseModel):
    """Yêu cầu ghi nhận phản hồi hữu ích/không hữu ích lên Langfuse theo `trace_id`."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=1, max_length=128)
    helpful: bool
    comment: str = Field(default="", max_length=1000)

    @field_validator("trace_id", "comment", mode="before")
    @classmethod
    def ensure_nfc_feedback(cls, value: str) -> str:
        return normalize_nfc(value).strip() if isinstance(value, str) else value


class LoadDatasetRequest(BaseModel):
    """Yêu cầu nạp 1 chạm bộ dữ liệu cục bộ từ `data/raw/` hoặc `data/tiny/` vào Web Demo."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    max_docs: int | None = Field(default=None, ge=1, le=200)
    replace_existing: bool = False


async def _read_upload_bounded(file: UploadFile, *, max_bytes: int) -> bytes:
    """Đọc tệp tải lên theo từng chunk để chống tràn RAM khi nhận tệp quá khổ."""
    buf = bytearray()
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Kích thước tệp vượt giới hạn tối đa ({max_bytes // (1024 * 1024)} MB).",
            )
    return bytes(buf)


def create_app(service: QAService | None = None) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI Combo 1 với Dependency Injection và Lifespan an toàn."""
    owns_service = service is None
    holder: dict[str, QAService | None] = {"service": service}

    def _get_service() -> QAService:
        if holder["service"] is None:
            holder["service"] = create_default_service()
            app.state.qa_service = holder["service"]
        return holder["service"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _get_service()
        try:
            yield
        finally:
            if owns_service and holder["service"] is not None:
                await holder["service"].aclose()
                holder["service"] = None
                _app.state.qa_service = None

    app = FastAPI(
        title="Verifiable & Adaptive Vietnamese QA (Combo 1 Production)",
        description=(
            "Hệ thống Hỏi đáp Tiếng Việt Combo 1: Docling + Parent-Child Chunking + "
            "Hybrid Retrieval 3 tầng (Qdrant bge-m3 + BM25 + RRF + Reranker) + "
            "Cascade Smart Router + SSE 5 event + Langfuse Observability."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.qa_service = service

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def disable_static_browser_cache(request: Request, call_next: Any) -> Response:
        t0 = time.perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": f"Lỗi nội bộ máy chủ ({type(exc).__name__}): {exc}",
                "path": request.url.path,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/", include_in_schema=False)
    def serve_demo_ui() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy giao diện Demo tại app/static/index.html.",
            )
        return FileResponse(
            index_file,
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Kiểm tra trạng thái Qdrant, SQLite Docstore, BM25, mô hình và Langfuse."""
        return _get_service().health_info()

    @app.post(
        "/api/v1/ingest",
        response_model=DocumentSummary,
        status_code=status.HTTP_201_CREATED,
    )
    async def ingest_uploaded_file(
        file: Annotated[UploadFile, File(...)],
        doc_id: Annotated[str | None, Form()] = None,
        title: Annotated[str | None, Form()] = None,
    ) -> DocumentSummary:
        """Upload PDF/DOCX/MD có giới hạn dung lượng, chạy Docling + Parent-Child trên thread."""
        svc = _get_service()
        max_bytes = svc.cfg.base.server.max_upload_size_mb * 1024 * 1024
        raw_bytes = await _read_upload_bounded(file, max_bytes=max_bytes)
        filename = file.filename or ""
        try:
            return await asyncio.to_thread(
                svc.ingest_upload,
                filename,
                raw_bytes,
                doc_id=doc_id,
                title=title,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @app.post("/api/v1/query/stream")
    async def query_stream(payload: QueryStreamRequest) -> EventSourceResponse:
        """SSE streaming chuẩn 5 event (`status`, `sources`, `token`, `citations`, `done`)."""
        svc = _get_service()

        async def _event_generator() -> AsyncIterator[dict[str, str]]:
            async for event_name, data in svc.astream_query_events(
                payload.question,
                mode=payload.mode,
                top_k=payload.top_k,
            ):
                yield {
                    "event": event_name,
                    "data": json.dumps(data, ensure_ascii=False),
                }

        return EventSourceResponse(_event_generator())

    @app.post("/api/v1/query", response_model=CascadeQAResponse)
    async def query_sync(payload: QueryStreamRequest) -> CascadeQAResponse:
        """Endpoint đồng bộ JSON (hỗ trợ đầy đủ `auto_router` / `extractive_only` / `rag_only`)."""
        return await _get_service().aanswer(
            payload.question,
            top_k=payload.top_k,
            mode=payload.mode,
        )

    @app.post("/api/v1/feedback", response_model=FeedbackRecord)
    def submit_feedback(payload: FeedbackRequest) -> FeedbackRecord:
        """Ghi nhận đánh giá hữu ích/không hữu ích lên Langfuse theo `trace_id`."""
        return _get_service().record_feedback(
            payload.trace_id,
            helpful=payload.helpful,
            comment=payload.comment,
        )

    @app.get("/api/v1/parents/{parent_id}", response_model=Combo1ParentChunk)
    def get_parent_chunk(parent_id: str) -> Combo1ParentChunk:
        """Tra cứu nguyên văn Parent Chunk từ SQLite Parent Docstore phục vụ highlight UI."""
        try:
            return _get_service().get_parent(parent_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @app.get("/api/documents", response_model=list[DocumentSummary])
    def list_documents() -> list[DocumentSummary]:
        return _get_service().list_documents()

    @app.get("/api/v1/datasets", response_model=list[LocalDatasetInfo])
    def list_local_datasets() -> list[LocalDatasetInfo]:
        """Liệt kê các bộ dữ liệu sẵn có trên máy để nạp 1 chạm từ giao diện Web UI."""
        return _get_service().list_available_datasets()

    @app.post("/api/v1/datasets/load", response_model=LoadDatasetResponse)
    async def load_local_dataset(payload: LoadDatasetRequest) -> LoadDatasetResponse:
        """Nạp 1 chạm bộ dữ liệu cục bộ vào chỉ mục và trả về câu hỏi gợi ý tương ứng."""
        svc = _get_service()
        try:
            return await asyncio.to_thread(
                svc.load_builtin_dataset,
                payload.dataset_id,
                max_docs=payload.max_docs,
                replace_existing=payload.replace_existing,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @app.get("/api/v1/suggested-questions", response_model=list[SuggestedQuestion])
    def suggested_questions(
        limit: int = 12,
        doc_id: str | None = None,
    ) -> list[SuggestedQuestion]:
        """Trả về bộ câu hỏi gợi ý động phù hợp với tài liệu/dữ liệu vừa nạp."""
        return _get_service().get_suggested_questions(limit=limit, doc_id=doc_id)

    @app.delete("/api/documents")
    async def clear_documents() -> dict[str, Any]:
        """Xóa toàn bộ tài liệu đang nạp khỏi SQLite, BM25 và Vector Store."""
        svc = _get_service()
        await asyncio.to_thread(svc.clear_all_documents)
        return {"cleared": True}

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict[str, Any]:
        """Xóa một tài liệu khỏi kho SQLite, BM25 và Vector Store."""
        svc = _get_service()
        try:
            return await asyncio.to_thread(svc.delete_document, doc_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @app.get("/api/documents/{doc_id}", response_model=DocumentDetail)
    def get_document(doc_id: str) -> DocumentDetail:
        try:
            return _get_service().get_document(doc_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @app.post(
        "/api/documents/ingest",
        response_model=DocumentSummary,
        status_code=status.HTTP_201_CREATED,
    )
    async def ingest_document_json(payload: IngestDocumentRequest) -> DocumentSummary:
        svc = _get_service()
        try:
            return await asyncio.to_thread(
                svc.ingest_document,
                doc_id=payload.doc_id,
                title=payload.title,
                content=payload.content,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    return app


app = create_app()

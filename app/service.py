"""Tầng dịch vụ ứng dụng Combo 1: Docling + Parent-Child + Qdrant/BM25 + Cascade + Langfuse."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig, load_config
from src.generation.llm_client import (
    AsyncLLMClientProtocol,
    OpenAICompatibleAsyncLLMClient,
)
from src.generation.prompt_builder import build_combo1_prompt
from src.generation.router import (
    ExtractiveReaderProtocol,
    resolve_default_extractive_reader,
)
from src.generation.smart_router import (
    CascadeQAResponse,
    CascadeRoute,
    CascadeSmartRouter,
    OfflineGroundedAsyncLLMClient,
    resolve_default_async_llm_client,
)
from src.generation.span_grounder import (
    GroundedCitationSpan,
    SpanGrounder,
    should_abstain_from_grounding,
)
from src.ingestion.docling_parser import (
    DoclingConverterProtocol,
    DoclingDocumentParser,
    ParsedDoclingDocument,
)
from src.ingestion.hf_datasets import (
    build_namsyntax_corpus_and_cases,
    load_legal_rag_benchmark_jsonl,
    load_parsed_documents_jsonl,
    parse_namsyntax_rag_row,
    parse_thangvip_qa_row,
    parse_vlsp_legal_corpus_row,
    parse_vlsp_qa_row,
)
from src.ingestion.parent_child_chunker import (
    Combo1ChunkedDocument,
    Combo1ParentChunk,
    ParentChildChunker,
    SQLiteParentDocstore,
)
from src.ingestion.text_norm import create_word_segmenter, normalize_nfc
from src.observability.tracing import FeedbackRecord, ObservabilityTracer
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import (
    BGEReranker,
    Combo1HybridRetriever,
    MockLexicalReranker,
    RerankerProtocol,
)
from src.retrieval.qdrant_store import (
    BGEEmbedder,
    ChildVectorStoreProtocol,
    DenseEmbedderProtocol,
    InMemoryQdrantChildStore,
    MockDenseEmbedder,
    QdrantChildStore,
)

QueryMode = Literal["auto_router", "extractive_only", "rag_only"]
QuestionCategory = Literal["factoid", "multi-hop", "unanswerable", "general"]

_HEADING_LINE_RE = re.compile(r"^#{1,4}\s+(.+)$", re.MULTILINE)
_TABLE_CAPTION_LINE_RE = re.compile(r"^\*\*(Bảng\s+\d+[^*]+)\*\*$", re.MULTILINE)
_FACT_CLAUSE_RE = re.compile(
    r"^([^|\n#]{12,95}?)\s+"
    r"(là|gồm|bao gồm|tối đa là|tối thiểu là|được quy định là)\s+"
    r"([^.\n]{2,120})",
    re.IGNORECASE,
)

_TINY_DEFAULT_QUESTIONS: tuple[tuple[str, QuestionCategory, str], ...] = (
    (
        "Thời hạn nộp đơn đề nghị phúc khảo bài thi kết thúc học phần là bao nhiêu ngày làm việc?",
        "factoid",
        "⚡ Tra cứu đơn",
    ),
    (
        "So sánh điều kiện và mức hưởng giữa học bổng loại Xuất sắc và loại Giỏi?",
        "multi-hop",
        "🤖 So sánh bảng biểu",
    ),
    (
        "Thủ đô của nước Pháp là thành phố nào?",
        "unanswerable",
        "🛡️ Ngoài tài liệu",
    ),
)


class SuggestedQuestion(BaseModel):
    """Câu hỏi gợi ý động đi kèm dữ liệu/tài liệu hiện có trên giao diện Demo."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    category: QuestionCategory = "general"
    label: str = "💬 Gợi ý"
    source_doc_id: str | None = None

    @model_validator(mode="after")
    def enforce_nfc(self) -> SuggestedQuestion:
        self.question = normalize_nfc(self.question).strip()
        self.label = normalize_nfc(self.label).strip()
        if self.source_doc_id is not None:
            self.source_doc_id = normalize_nfc(self.source_doc_id).strip()
        return self


class LocalDatasetInfo(BaseModel):
    """Thông tin một bộ dữ liệu có sẵn trong workspace để nạp 1 chạm ngay từ Web UI."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    name: str
    description: str
    available: bool
    num_items_hint: str
    default_max_docs: int = Field(ge=1)


class LoadDatasetResponse(BaseModel):
    """Kết quả nạp 1 chạm bộ dữ liệu vào hệ thống kèm câu hỏi mẫu tương ứng."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    documents_loaded: int = Field(ge=0)
    total_parents: int = Field(ge=0)
    total_children: int = Field(ge=0)
    sample_questions_added: int = Field(ge=0)
    first_doc_id: str | None = None
    documents: list[DocumentSummary] = Field(default_factory=list)
    suggested_questions: list[SuggestedQuestion] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    """Thông tin tóm tắt của một tài liệu đã phân tích và lập chỉ mục Combo 1."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    title: str
    char_count: int = Field(ge=0)
    num_parents: int = Field(ge=0)
    num_children: int = Field(ge=0)
    has_tables: bool = False
    parser_backend: str = "markdown_native"
    batch_documents_loaded: int = Field(default=1, ge=1)
    sample_questions_added: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def enforce_nfc(self) -> DocumentSummary:
        self.doc_id = normalize_nfc(self.doc_id)
        self.title = normalize_nfc(self.title)
        return self


class DocumentDetail(BaseModel):
    """Toàn văn tài liệu NFC và danh sách Parent Chunks phục vụ highlight trực tiếp trên UI."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    title: str
    content: str
    source_path: str | None = None
    has_tables: bool = False
    parser_backend: str = "markdown_native"
    parents: list[Combo1ParentChunk] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_nfc(self) -> DocumentDetail:
        self.doc_id = normalize_nfc(self.doc_id)
        self.title = normalize_nfc(self.title)
        self.content = normalize_nfc(self.content)
        return self


class StepLatencyBreakdown(BaseModel):
    """Độ trễ chi tiết (ms) từng bước pipeline Combo 1 gửi trong sự kiện SSE `done`."""

    model_config = ConfigDict(extra="forbid")

    retrieve_ms: float = Field(default=0.0, ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    router_ms: float = Field(default=0.0, ge=0.0)
    extractive_qa_ms: float = Field(default=0.0, ge=0.0)
    llm_generate_ms: float = Field(default=0.0, ge=0.0)
    span_grounding_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)


class QAService:
    """Dịch vụ Combo 1 Production: an toàn luồng, non-blocking async, Qdrant/SQLite & Langfuse."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        docstore_path: Path | str | None = None,
        docling_converter: DoclingConverterProtocol | None = None,
        embedder: DenseEmbedderProtocol | None = None,
        vector_store: ChildVectorStoreProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        llm_client: AsyncLLMClientProtocol | None = None,
        extractive_reader: ExtractiveReaderProtocol | None = None,
        extractive_checkpoint: Path | str | None = None,
        tracer: ObservabilityTracer | None = None,
        load_default_tiny_doc: bool = True,
        vlsp_corpus_jsonl: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self._write_lock = threading.RLock()
        self.segmenter = create_word_segmenter(cfg.base.nlp, project_root=cfg.project_root)

        self._using_default_docstore = docstore_path is None
        resolved_docstore_path = (
            Path(docstore_path)
            if docstore_path is not None
            else cfg.resolve_path(cfg.rag.chunking.docstore_sqlite_path)
        )
        self.docstore_path = resolved_docstore_path
        self.docstore = SQLiteParentDocstore(resolved_docstore_path)

        self.parser = DoclingDocumentParser(cfg.rag.docling, converter=docling_converter)
        self.chunker = ParentChildChunker(cfg.rag.chunking, docstore=self.docstore)

        active_embedder = embedder or self._resolve_default_embedder()
        active_store = vector_store or self._resolve_default_vector_store(active_embedder)
        active_reranker = reranker or self._resolve_default_reranker()

        self.retriever = Combo1HybridRetriever(
            cfg,
            docstore=self.docstore,
            segmenter=self.segmenter,
            embedder=active_embedder,
            vector_store=active_store,
            reranker=active_reranker,
        )

        self.extractive_reader: ExtractiveReaderProtocol = (
            extractive_reader
            or resolve_default_extractive_reader(
                cfg,
                segmenter=self.segmenter,
                checkpoint_path=extractive_checkpoint,
            )
        )
        self.llm_client: AsyncLLMClientProtocol = llm_client or self._resolve_default_llm_client()
        self.span_grounder = SpanGrounder(
            cfg.generation.generator,
            cfg.generation.span_grounding,
            segmenter=self.segmenter,
            extractive_reader=self.extractive_reader,
        )
        self.router = CascadeSmartRouter(
            cfg,
            retriever=self.retriever,
            llm_client=self.llm_client,
            extractive_reader=self.extractive_reader,
            span_grounder=self.span_grounder,
            segmenter=self.segmenter,
        )
        self.tracer = tracer or ObservabilityTracer.from_config(cfg)

        self._documents: dict[str, ParsedDoclingDocument] = {}
        self._chunked: dict[str, Combo1ChunkedDocument] = {}
        self._suggested_questions: list[SuggestedQuestion] = []
        self._hydrate_from_docstore()

        if load_default_tiny_doc and not self._documents:
            tiny_reg = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
            if tiny_reg.is_file():
                self.ingest_file(tiny_reg)

        if vlsp_corpus_jsonl is not None and vlsp_corpus_jsonl.is_file():
            self.ingest_vlsp_jsonl(vlsp_corpus_jsonl)

        self._seed_initial_suggested_questions()

    def _hydrate_from_docstore(self) -> None:
        """Khôi phục tài liệu & chỉ mục BM25/Dense từ SQLite Docstore sau khi khởi động lại."""
        persisted_docs = self.docstore.list_documents()
        if not persisted_docs:
            return
        with self._write_lock:
            all_children = []
            for doc in persisted_docs:
                chunked = self.chunker.chunk(doc, persist_parents=False)
                if not chunked.parents or not chunked.children:
                    continue
                self._documents[doc.doc_id] = doc
                self._chunked[doc.doc_id] = chunked
                all_children.extend(chunked.children)
            if all_children:
                bm25_loaded = False
                if self._using_default_docstore:
                    bm25_path = self.cfg.resolve_path(self.cfg.rag.bm25.index_path)
                    if bm25_path.is_file():
                        try:
                            cached_bm25 = BM25Retriever.load(
                                bm25_path,
                                self.cfg.rag.bm25,
                                self.cfg.base.nlp,
                                segmenter=self.segmenter,
                            )
                            if cached_bm25.size == len(all_children):
                                self.retriever.bm25 = cached_bm25
                                bm25_loaded = True
                        except Exception:
                            bm25_loaded = False
                if not bm25_loaded:
                    self.retriever.bm25.fit(all_children)
                if self.retriever.dense.store.count() < len(all_children):
                    self.retriever.dense.index_children(all_children)

    def _should_use_bge_models(self) -> bool:
        mode = self.cfg.rag.runtime_backend
        if mode == "mock":
            return False
        if mode == "bge":
            return True
        # Chế độ "auto": local_smoke dùng mock nhẹ; local_demo/colab ưu tiên BGE nếu đã cài gói
        if self.cfg.base.project.environment == "local_smoke":
            return False
        return importlib.util.find_spec("sentence_transformers") is not None

    def _resolve_default_embedder(self) -> DenseEmbedderProtocol:
        if self._should_use_bge_models():
            return BGEEmbedder(self.cfg.rag.dense)
        return MockDenseEmbedder(
            embedding_dim=self.cfg.rag.dense.embedding_dim,
            segmenter=self.segmenter,
            normalize=self.cfg.rag.dense.normalize_embeddings,
        )

    def _resolve_default_reranker(self) -> RerankerProtocol:
        if self._should_use_bge_models():
            return BGEReranker(self.cfg.rag.reranker)
        return MockLexicalReranker(self.segmenter)

    def close(self) -> None:
        """Đóng SQLite Parent Docstore, QdrantClient và đẩy nốt trace Langfuse an toàn."""
        self.tracer.flush()
        store_close = getattr(self.retriever.dense.store, "close", None)
        if callable(store_close):
            store_close()
        self.docstore.close()

    async def aclose(self) -> None:
        """Đóng đồng thời connection pool LLM bất đồng bộ, Langfuse và SQLite khi shutdown."""
        if isinstance(self.llm_client, OpenAICompatibleAsyncLLMClient):
            await self.llm_client.aclose()
        self.close()

    def _resolve_default_vector_store(
        self,
        embedder: DenseEmbedderProtocol,
    ) -> ChildVectorStoreProtocol:
        has_qdrant_pkg = importlib.util.find_spec("qdrant_client") is not None
        if self.cfg.rag.qdrant.mode == "server":
            if not has_qdrant_pkg:
                return InMemoryQdrantChildStore(distance=self.cfg.rag.qdrant.distance)
            api_key = (
                self.cfg.env.qdrant_api_key.get_secret_value()
                if self.cfg.env.qdrant_api_key
                else None
            )
            return QdrantChildStore(
                self.cfg.rag.qdrant,
                embedding_dim=embedder.embedding_dim,
                api_key=api_key,
                project_root=self.cfg.project_root,
            )
        if self.cfg.rag.qdrant.mode == "local" and self._using_default_docstore and has_qdrant_pkg:
            local_dir = self.cfg.resolve_path(self.cfg.rag.qdrant.local_path)
            if (local_dir / "meta.json").is_file():
                q_store = QdrantChildStore(
                    self.cfg.rag.qdrant,
                    embedding_dim=embedder.embedding_dim,
                    project_root=self.cfg.project_root,
                )
                try:
                    q_store.ensure_collection()
                    return q_store
                except Exception:
                    q_store.close(force=True)
        return InMemoryQdrantChildStore(distance=self.cfg.rag.qdrant.distance)

    def _resolve_default_llm_client(self) -> AsyncLLMClientProtocol:
        return resolve_default_async_llm_client(self.cfg, segmenter=self.segmenter)

    def _index_parsed_document(self, parsed_doc: ParsedDoclingDocument) -> DocumentSummary:
        chunked = self.chunker.chunk(parsed_doc, persist_parents=False)
        if not chunked.parents or not chunked.children:
            raise ValueError(
                f"Tài liệu '{parsed_doc.doc_id}' không có nội dung hợp lệ để lập chỉ mục."
            )
        # Tính embedding trước khi xóa bản cũ để lỗi mạng/embedder không làm mất dữ liệu đang chạy
        vectors = self.retriever.dense.embed_children(chunked.children)

        with self._write_lock:
            self.retriever.dense.store.delete_by_doc_id(parsed_doc.doc_id)
            self.retriever.dense.upsert_embedded_children(chunked.children, vectors)
            self.docstore.replace_document(parsed_doc, chunked.parents)

            self._documents[parsed_doc.doc_id] = parsed_doc
            self._chunked[parsed_doc.doc_id] = chunked

            all_children = [ch for cd in self._chunked.values() for ch in cd.children]
            self.retriever.bm25.fit(all_children)
            added_q = self._register_suggested_questions(
                self._auto_generate_questions_for_doc(parsed_doc),
                prepend=True,
            )

            return DocumentSummary(
                doc_id=parsed_doc.doc_id,
                title=parsed_doc.title,
                char_count=len(parsed_doc.markdown_content),
                num_parents=len(chunked.parents),
                num_children=len(chunked.children),
                has_tables=parsed_doc.has_tables,
                parser_backend=parsed_doc.parser_backend,
                batch_documents_loaded=1,
                sample_questions_added=added_q,
            )

    def ingest_parsed_documents(
        self,
        parsed_docs: Sequence[ParsedDoclingDocument],
    ) -> list[DocumentSummary]:
        """Nạp hàng loạt văn bản đã phân tích (embed trước khi ghi để tránh mất dữ liệu khi lỗi)."""
        prepared: list[tuple[ParsedDoclingDocument, Combo1ChunkedDocument, list[list[float]]]] = []
        for parsed_doc in parsed_docs:
            chunked = self.chunker.chunk(parsed_doc, persist_parents=False)
            if not chunked.parents or not chunked.children:
                continue
            vectors = self.retriever.dense.embed_children(chunked.children)
            prepared.append((parsed_doc, chunked, vectors))

        summaries: list[DocumentSummary] = []
        if not prepared:
            return summaries

        with self._write_lock:
            for parsed_doc, chunked, vectors in prepared:
                self.retriever.dense.store.delete_by_doc_id(parsed_doc.doc_id)
                self.retriever.dense.upsert_embedded_children(chunked.children, vectors)
                self.docstore.replace_document(parsed_doc, chunked.parents)

                self._documents[parsed_doc.doc_id] = parsed_doc
                self._chunked[parsed_doc.doc_id] = chunked
                summaries.append(
                    DocumentSummary(
                        doc_id=parsed_doc.doc_id,
                        title=parsed_doc.title,
                        char_count=len(parsed_doc.markdown_content),
                        num_parents=len(chunked.parents),
                        num_children=len(chunked.children),
                        has_tables=parsed_doc.has_tables,
                        parser_backend=parsed_doc.parser_backend,
                    )
                )

            all_children = [ch for cd in self._chunked.values() for ch in cd.children]
            self.retriever.bm25.fit(all_children)
            for doc_for_q in [p[0] for p in prepared[:4]]:
                self._register_suggested_questions(
                    self._auto_generate_questions_for_doc(doc_for_q),
                    prepend=False,
                )
        return summaries

    def ingest_vlsp_jsonl(
        self,
        jsonl_path: Path,
        *,
        max_documents: int | None = None,
    ) -> list[DocumentSummary]:
        """Nạp corpus pháp luật VLSP 2025 đã xuất JSONL từ Colab vào Demo Milestone 5."""
        docs = load_parsed_documents_jsonl(jsonl_path, max_documents=max_documents)
        return self.ingest_parsed_documents(docs)

    def ingest_file(
        self,
        path: Path,
        *,
        doc_id: str | None = None,
        title: str | None = None,
    ) -> DocumentSummary:
        """Phân tích PDF/DOCX/Markdown bằng Docling + Parent-Child và đánh chỉ mục Qdrant/BM25."""
        parsed = self.parser.parse_file(path, doc_id=doc_id)
        if title and title.strip():
            parsed = parsed.model_copy(update={"title": normalize_nfc(title.strip())})
        return self._index_parsed_document(parsed)

    def ingest_upload(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        doc_id: str | None = None,
        title: str | None = None,
    ) -> DocumentSummary:
        """Tiếp nhận tệp tải lên qua multipart (`PDF/DOCX/MD/TXT`), kiểm tra định dạng và nạp."""
        clean_name = Path(normalize_nfc(filename)).name
        suffix = Path(clean_name).suffix.lower()
        allowed = {ext.lower() for ext in self.cfg.rag.docling.supported_extensions}
        if not suffix or suffix not in allowed:
            raise ValueError(
                f"Định dạng tệp '{suffix or '(trống)'}' không được hỗ trợ. "
                f"Chỉ chấp nhận: {sorted(allowed)}."
            )
        if not raw_bytes:
            raise ValueError("Tệp tải lên bị rỗng, không có dữ liệu để lập chỉ mục.")

        resolved_doc_id = normalize_nfc((doc_id or Path(clean_name).stem).strip())
        if not resolved_doc_id:
            raise ValueError("Không xác định được `doc_id` hợp lệ từ tên tệp tải lên.")

        with tempfile.TemporaryDirectory(prefix="vn_qa_upload_") as tmp_dir:
            tmp_path = Path(tmp_dir) / clean_name
            tmp_path.write_bytes(raw_bytes)
            if suffix in {".json", ".jsonl"}:
                return self._ingest_structured_upload(
                    tmp_path,
                    doc_id=resolved_doc_id,
                    title=title,
                )
            return self.ingest_file(tmp_path, doc_id=resolved_doc_id, title=title)

    @staticmethod
    def _category_label(category: QuestionCategory) -> str:
        if category == "factoid":
            return "⚡ Factoid (Extractive)"
        if category == "multi-hop":
            return "🤖 Multi-hop (RAG)"
        if category == "unanswerable":
            return "🛡️ Không có đáp án"
        return "💬 Hỏi tài liệu"

    def _register_suggested_questions(
        self,
        items: Sequence[SuggestedQuestion],
        *,
        prepend: bool = True,
        max_keep: int = 120,
    ) -> int:
        if not items:
            return 0
        added = 0
        with self._write_lock:
            existing = {q.question for q in self._suggested_questions}
            fresh: list[SuggestedQuestion] = []
            for item in items:
                if item.question and item.question not in existing:
                    existing.add(item.question)
                    fresh.append(item)
                    added += 1
            if prepend:
                self._suggested_questions = (fresh + self._suggested_questions)[:max_keep]
            else:
                self._suggested_questions = (self._suggested_questions + fresh)[:max_keep]
        return added

    def _auto_generate_questions_for_doc(
        self,
        doc: ParsedDoclingDocument,
    ) -> list[SuggestedQuestion]:
        tiny_stem = normalize_nfc(
            self.cfg.resolve_path(self.cfg.base.paths.tiny_regulation_path).stem
        )
        if doc.doc_id == tiny_stem:
            return [
                SuggestedQuestion(
                    question=q,
                    category=cat,
                    label=lbl,
                    source_doc_id=doc.doc_id,
                )
                for q, cat, lbl in _TINY_DEFAULT_QUESTIONS
            ]

        suggestions: list[SuggestedQuestion] = []
        tag_short = doc.doc_id[:20]
        headings = [
            normalize_nfc(m.group(1)).strip()
            for m in _HEADING_LINE_RE.finditer(doc.markdown_content)
        ]
        dieu_headings = [h for h in headings if h.lower().startswith("điều")]
        for h in dieu_headings[:2]:
            suggestions.append(
                SuggestedQuestion(
                    question=f"Theo {doc.title}, {h} quy định những nội dung chính nào?",
                    category="factoid",
                    label=f"⚡ {tag_short}",
                    source_doc_id=doc.doc_id,
                )
            )

        captions = [
            normalize_nfc(m.group(1)).strip()
            for m in _TABLE_CAPTION_LINE_RE.finditer(doc.markdown_content)
        ]
        if captions:
            suggestions.append(
                SuggestedQuestion(
                    question=f"So sánh các mức quy định trong {captions[0]} của {doc.title}?",
                    category="multi-hop",
                    label="🤖 Bảng biểu",
                    source_doc_id=doc.doc_id,
                )
            )
        elif doc.has_tables:
            suggestions.append(
                SuggestedQuestion(
                    question=f"So sánh và tổng hợp dữ liệu trong bảng biểu của {doc.title}?",
                    category="multi-hop",
                    label="🤖 Bảng biểu",
                    source_doc_id=doc.doc_id,
                )
            )

        # Trích câu hỏi trực tiếp từ mệnh đề thực tế trong văn bản (hỗ trợ cả văn xuôi tự do)
        for raw_line in doc.markdown_content.splitlines():
            clean_line = normalize_nfc(raw_line).strip()
            if (
                not clean_line
                or clean_line.startswith(("#", "|", "**Bảng"))
                or len(clean_line) < 25
            ):
                continue
            for sent in re.split(r"(?<=[.!?])\s+", clean_line):
                sent_clean = sent.strip().rstrip(".!?")
                if len(sent_clean) < 22:
                    continue
                m_clause = _FACT_CLAUSE_RE.match(sent_clean)
                if m_clause:
                    subj = re.sub(r"^(?:Khoản\s+\d+\.?|\d+\.|[a-zđ]\))\s*", "", m_clause.group(1))
                    verb = m_clause.group(2).lower()
                    rhs = m_clause.group(3).strip()
                    has_num = bool(re.search(r"\d", rhs))
                    q_tail = (
                        "là bao nhiêu?"
                        if (has_num and "là" in verb)
                        else ("bao gồm những gì?" if "gồm" in verb else "được quy định thế nào?")
                    )
                    q_built = f"{subj.strip()} {q_tail}"
                else:
                    words = re.sub(r"^(?:Khoản\s+\d+\.?|\d+\.|[a-zđ]\))\s*", "", sent_clean).split()
                    if len(words) < 6:
                        continue
                    anchor = " ".join(words[: min(12, len(words))])
                    has_num = bool(re.search(r"\d", sent_clean))
                    q_built = (
                        f"Mức hoặc con số cụ thể đối với '{anchor}' là bao nhiêu?"
                        if has_num
                        else f"Nội dung quy định cụ thể về '{anchor}' như thế nào?"
                    )
                if len(suggestions) < 3:
                    suggestions.append(
                        SuggestedQuestion(
                            question=q_built,
                            category="factoid",
                            label=f"⚡ {tag_short}",
                            source_doc_id=doc.doc_id,
                        )
                    )
                if len(suggestions) >= 3:
                    break
            if len(suggestions) >= 3:
                break

        if not suggestions:
            sub_headings = [h for h in headings if h != doc.title]
            topic = sub_headings[0] if sub_headings else doc.title
            suggestions.append(
                SuggestedQuestion(
                    question=f"Tài liệu nêu nội dung gì về {topic}?",
                    category="general",
                    label=f"💬 {tag_short}",
                    source_doc_id=doc.doc_id,
                )
            )
        return suggestions

    def _seed_initial_suggested_questions(self) -> None:
        tiny_stem = normalize_nfc(
            self.cfg.resolve_path(self.cfg.base.paths.tiny_regulation_path).stem
        )
        with self._write_lock:
            doc_ids = list(self._documents.keys())
        if not doc_ids:
            return
        # Nếu đang nạp kho luật thangvip (như Bước 7B), nạp kèm câu hỏi thật từ val.jsonl
        has_real_legal_qa = False
        if any(did.startswith("law_") for did in doc_ids):
            val_qa_path = (
                self.cfg.resolve_path(self.cfg.base.paths.data_raw_dir)
                / "thangvip_legal_qa"
                / "val.jsonl"
            )
            if val_qa_path.is_file():
                matched = self._load_matching_legal_qa_questions(val_qa_path, doc_ids, limit=24)
                if matched:
                    self._register_suggested_questions(matched, prepend=True)
                    has_real_legal_qa = True
        for did in doc_ids[:4]:
            if did == tiny_stem and any(d.startswith("law_") for d in doc_ids):
                continue
            doc = self._documents.get(did)
            if doc is not None:
                self._register_suggested_questions(
                    self._auto_generate_questions_for_doc(doc),
                    prepend=(not has_real_legal_qa and did != tiny_stem),
                )

    def _load_matching_legal_qa_questions(
        self,
        qa_jsonl_path: Path,
        doc_ids: Sequence[str],
        *,
        limit: int = 24,
    ) -> list[SuggestedQuestion]:
        doc_haystack = " ".join(doc_ids).lower()
        found: list[SuggestedQuestion] = []
        try:
            with qa_jsonl_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    row = json.loads(stripped)
                    q_text = normalize_nfc(str(row.get("question") or "")).strip()
                    if not q_text:
                        continue
                    refs = row.get("cited_law_refs") or []
                    matched_doc: str | None = None
                    for ref in refs:
                        folded = normalize_nfc(str(ref)).lower().replace("/", "_").replace("đ", "d")
                        if folded and folded in doc_haystack:
                            for did in doc_ids:
                                if folded in did.lower():
                                    matched_doc = did
                                    break
                        if matched_doc:
                            break
                    if matched_doc:
                        found.append(
                            SuggestedQuestion(
                                question=q_text,
                                category="factoid",
                                label=f"⚖️ {matched_doc}",
                                source_doc_id=matched_doc,
                            )
                        )
                        if len(found) >= limit:
                            break
        except Exception:
            return found
        return found

    def _ingest_structured_upload(
        self,
        file_path: Path,
        *,
        doc_id: str,
        title: str | None,
        max_docs: int = 25,
    ) -> DocumentSummary:
        """Nhận diện tự động tệp `.json`/`.jsonl` (ViQuAD, NamSyntax, thangvip, Docling JSONL)."""
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Tệp JSON/JSONL không hợp lệ chuẩn UTF-8.") from exc

        suffix = file_path.suffix.lower()
        parsed_docs: list[ParsedDoclingDocument] = []
        extracted_questions: list[SuggestedQuestion] = []

        if suffix == ".json":
            try:
                payload = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Tệp JSON sai cú pháp: {exc}") from exc

            if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                # Định dạng UIT-ViQuAD 2.0 / SQuAD v2.0
                for a_idx, article in enumerate(payload["data"]):
                    art_title = normalize_nfc(str(article.get("title") or f"{doc_id}_{a_idx}"))
                    for para in article.get("paragraphs", []):
                        ctx = normalize_nfc(str(para.get("context") or "")).strip()
                        if not ctx:
                            continue
                        p_doc_id = f"{doc_id}_p{len(parsed_docs) + 1:03d}"
                        md = f"# {art_title}\n\n{ctx}"
                        parsed_docs.append(
                            self.parser.parse_markdown_text(
                                md, doc_id=p_doc_id, title=art_title, source_path=file_path.name
                            )
                        )
                        for qa in para.get("qas", [])[:2]:
                            q_str = normalize_nfc(str(qa.get("question") or "")).strip()
                            if q_str:
                                is_imp = bool(qa.get("is_impossible", False))
                                cat: QuestionCategory = "unanswerable" if is_imp else "factoid"
                                extracted_questions.append(
                                    SuggestedQuestion(
                                        question=q_str,
                                        category=cat,
                                        label=self._category_label(cat),
                                        source_doc_id=p_doc_id,
                                    )
                                )
                        if len(parsed_docs) >= max_docs:
                            break
                    if len(parsed_docs) >= max_docs:
                        break
            else:
                pretty = json.dumps(payload, ensure_ascii=False, indent=2)
                md = f"# {title or doc_id}\n\n{pretty}"
                parsed_docs.append(
                    self.parser.parse_markdown_text(
                        md, doc_id=doc_id, title=title or doc_id, source_path=file_path.name
                    )
                )
        else:
            rows: list[dict[str, Any]] = []
            for line in raw_text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Tệp JSONL chứa dòng JSON lỗi: {exc}") from exc
                if isinstance(obj, dict):
                    rows.append(obj)
            if not rows:
                raise ValueError("Tệp JSONL không có bản ghi hợp lệ nào.")

            first = rows[0]
            if "markdown_content" in first and "doc_id" in first:
                parsed_docs = [
                    ParsedDoclingDocument.model_validate(r) for r in rows[: min(max_docs, 10)]
                ]
            elif "ground_truth_context" in first or "ground_truth_contexts" in first:
                samples = [
                    s
                    for idx, r in enumerate(rows[:max_docs])
                    if (s := parse_namsyntax_rag_row(r, index=idx)) is not None
                ]
                parsed_docs, _, _ = build_namsyntax_corpus_and_cases(samples, parser=self.parser)
                ctx_doc_map = {
                    normalize_nfc(d.markdown_content.split("\n\n", 1)[-1]).strip(): d.doc_id
                    for d in parsed_docs
                }
                for s in samples:
                    cat = s.question_type
                    first_ctx = (
                        normalize_nfc(s.ground_truth_contexts[0]).strip()
                        if s.ground_truth_contexts
                        else ""
                    )
                    extracted_questions.append(
                        SuggestedQuestion(
                            question=s.question,
                            category=cat,
                            label=self._category_label(cat),
                            source_doc_id=ctx_doc_map.get(first_ctx),
                        )
                    )
            elif "article_content" in first and "doc_name" in first:
                for idx, r in enumerate(rows[:max_docs]):
                    doc_item = parse_vlsp_legal_corpus_row(r, parser=self.parser)
                    if doc_item is not None:
                        parsed_docs.append(doc_item)
                    for qa in parse_thangvip_qa_row(r, row_index=idx)[:2]:
                        extracted_questions.append(
                            SuggestedQuestion(
                                question=qa.question,
                                category="factoid",
                                label=self._category_label("factoid"),
                                source_doc_id=doc_item.doc_id if doc_item else None,
                            )
                        )
            elif "question" in first and "answer" in first:
                lines_md = [f"# {title or doc_id}"]
                for idx, r in enumerate(rows[:max_docs], start=1):
                    parsed_qa = parse_vlsp_qa_row(r, index=idx)
                    if parsed_qa is None:
                        continue
                    lines_md.append(f"### Điều {idx}. {parsed_qa.question}\n{parsed_qa.answer}")
                    extracted_questions.append(
                        SuggestedQuestion(
                            question=parsed_qa.question,
                            category="factoid",
                            label=self._category_label("factoid"),
                            source_doc_id=doc_id,
                        )
                    )
                parsed_docs.append(
                    self.parser.parse_markdown_text(
                        "\n\n".join(lines_md),
                        doc_id=doc_id,
                        title=title or doc_id,
                        source_path=file_path.name,
                    )
                )
            else:
                pretty = "\n\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:max_docs])
                parsed_docs.append(
                    self.parser.parse_markdown_text(
                        f"# {title or doc_id}\n\n{pretty}",
                        doc_id=doc_id,
                        title=title or doc_id,
                        source_path=file_path.name,
                    )
                )

        if not parsed_docs:
            raise ValueError("Không trích xuất được văn bản hợp lệ nào từ tệp đã tải lên.")

        summaries = self.ingest_parsed_documents(parsed_docs)
        if not summaries:
            raise ValueError("Tài liệu tải lên không tạo được đoạn chunk hợp lệ.")

        if extracted_questions:
            added_q = self._register_suggested_questions(extracted_questions, prepend=True)
        else:
            added_q = 0
            for d in parsed_docs[:3]:
                added_q += self._register_suggested_questions(
                    self._auto_generate_questions_for_doc(d), prepend=True
                )
        return summaries[0].model_copy(
            update={
                "batch_documents_loaded": len(summaries),
                "sample_questions_added": added_q,
            }
        )

    def clear_all_documents(self) -> None:
        """Xóa sạch toàn bộ tài liệu đang nạp trong bộ nhớ, SQLite, BM25 và vector store."""
        with self._write_lock:
            for doc_id in list(self._documents.keys()):
                self.retriever.dense.store.delete_by_doc_id(doc_id)
                self.docstore.delete_doc(doc_id)
            self._documents.clear()
            self._chunked.clear()
            self._suggested_questions.clear()
            self.retriever.bm25.fit([])

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        """Xóa nguyên tử một tài liệu khỏi SQLite, Dense store, BM25 và danh sách gợi ý."""
        key = normalize_nfc(doc_id).strip()
        with self._write_lock:
            if key not in self._documents:
                raise KeyError(f"Không tìm thấy tài liệu có doc_id='{key}'.")
            self.retriever.dense.store.delete_by_doc_id(key)
            self.docstore.delete_doc(key)
            self._documents.pop(key, None)
            self._chunked.pop(key, None)
            self._suggested_questions = [
                q for q in self._suggested_questions if q.source_doc_id != key
            ]
            all_children = [ch for cd in self._chunked.values() for ch in cd.children]
            self.retriever.bm25.fit(all_children)
        return {"deleted": True, "doc_id": key}

    def list_available_datasets(self) -> list[LocalDatasetInfo]:
        """Liệt kê các bộ dữ liệu sẵn có trong workspace để nạp 1 chạm ngay từ giao diện Demo."""
        raw_dir = self.cfg.resolve_path(self.cfg.base.paths.data_raw_dir)
        tiny_reg = self.cfg.resolve_path(self.cfg.base.paths.tiny_regulation_path)
        namsyntax_path = raw_dir / "namsyntax_legal_rag" / "legal_rag_benchmark.jsonl"
        thangvip_path = raw_dir / "thangvip_legal_qa" / "legal_corpus_docs.jsonl"
        viquad_val_path = raw_dir / "uit_viquad2" / "validation.json"

        return [
            LocalDatasetInfo(
                dataset_id="namsyntax_legal_rag",
                name="NamSyntax Legal RAG (3 nhánh: Factoid / Multi-hop / Unanswerable)",
                description=(
                    "Bộ pháp luật chuẩn RAG kèm sẵn câu hỏi đủ 3 nhánh để test Cascade Router, "
                    "trích dẫn [1][2] và khả năng từ chối (Abstention)."
                ),
                available=namsyntax_path.is_file(),
                num_items_hint="420 câu hỏi · 473 ngữ cảnh luật",
                default_max_docs=30,
            ),
            LocalDatasetInfo(
                dataset_id="thangvip_legal_qa",
                name="Thangvip Pháp luật Việt Nam (Bộ luật đầy đủ + QA thật)",
                description=(
                    "Các văn bản Luật/Nghị định đầy đủ Điều/Khoản kèm câu hỏi hỏi đáp pháp luật "
                    "thật đã đối khớp điều luật."
                ),
                available=thangvip_path.is_file(),
                num_items_hint="141 văn bản luật · 29.145 cặp QA",
                default_max_docs=5,
            ),
            LocalDatasetInfo(
                dataset_id="uit_viquad2",
                name="UIT-ViQuAD 2.0 (Validation — HasAns & NoAns)",
                description=(
                    "Đoạn văn đọc hiểu tiếng Việt kèm câu hỏi trả lời được (Extractive) "
                    "và câu hỏi bẫy không có đáp án."
                ),
                available=viquad_val_path.is_file(),
                num_items_hint="3.814 câu hỏi có nhãn",
                default_max_docs=15,
            ),
            LocalDatasetInfo(
                dataset_id="tiny_regulation",
                name="Quy chế Đào tạo mẫu (có 2 bảng biểu Markdown)",
                description=(
                    "Tài liệu quy chế học vụ nhỏ gọn có bảng quy đổi thang điểm 4 và bảng "
                    "học bổng, lý tưởng để demo tô sáng bảng."
                ),
                available=tiny_reg.is_file(),
                num_items_hint="1 tài liệu · 2 bảng biểu",
                default_max_docs=1,
            ),
        ]

    def load_builtin_dataset(
        self,
        dataset_id: str,
        *,
        max_docs: int | None = None,
        replace_existing: bool = False,
    ) -> LoadDatasetResponse:
        """Nạp 1 chạm bộ dữ liệu cục bộ vào QAService kèm bộ câu hỏi mẫu tương ứng."""
        raw_dir = self.cfg.resolve_path(self.cfg.base.paths.data_raw_dir)
        tiny_reg = self.cfg.resolve_path(self.cfg.base.paths.tiny_regulation_path)

        if replace_existing:
            self.clear_all_documents()

        summaries: list[DocumentSummary] = []
        new_questions: list[SuggestedQuestion] = []

        if dataset_id == "tiny_regulation":
            if not tiny_reg.is_file():
                raise FileNotFoundError(f"Không tìm thấy quy chế mẫu tại {tiny_reg}.")
            summaries = [self.ingest_file(tiny_reg)]
            new_questions = [
                SuggestedQuestion(
                    question=q, category=cat, label=lbl, source_doc_id=summaries[0].doc_id
                )
                for q, cat, lbl in _TINY_DEFAULT_QUESTIONS
            ]
        elif dataset_id == "namsyntax_legal_rag":
            bench_path = raw_dir / "namsyntax_legal_rag" / "legal_rag_benchmark.jsonl"
            if not bench_path.is_file():
                raise FileNotFoundError(
                    f"Chưa tải bộ NamSyntax tại {bench_path}. "
                    "Hãy chạy [Bước 2] hoặc `uv run python scripts/download_datasets.py`."
                )
            limit = max(1, max_docs or 30)
            all_samples = load_legal_rag_benchmark_jsonl(bench_path)
            # Chọn cân bằng đủ cả 3 nhánh factoid / multi-hop / unanswerable
            buckets: dict[str, list[Any]] = {"factoid": [], "multi-hop": [], "unanswerable": []}
            for s in all_samples:
                buckets.setdefault(s.question_type, []).append(s)
            chosen: list[Any] = []
            idx_round = 0
            while len(chosen) < min(limit, len(all_samples)):
                progressed = False
                for key in ("factoid", "multi-hop", "unanswerable"):
                    if idx_round < len(buckets[key]):
                        chosen.append(buckets[key][idx_round])
                        progressed = True
                        if len(chosen) >= limit:
                            break
                if not progressed:
                    break
                idx_round += 1

            docs, _, _ = build_namsyntax_corpus_and_cases(chosen, parser=self.parser)
            summaries = self.ingest_parsed_documents(docs)
            ctx_doc_map = {
                normalize_nfc(d.markdown_content.split("\n\n", 1)[-1]).strip(): d.doc_id
                for d in docs
            }
            for s in chosen:
                cat: QuestionCategory = s.question_type
                first_ctx = (
                    normalize_nfc(s.ground_truth_contexts[0]).strip()
                    if s.ground_truth_contexts
                    else ""
                )
                new_questions.append(
                    SuggestedQuestion(
                        question=s.question,
                        category=cat,
                        label=self._category_label(cat),
                        source_doc_id=ctx_doc_map.get(first_ctx),
                    )
                )
        elif dataset_id == "thangvip_legal_qa":
            corpus_path = raw_dir / "thangvip_legal_qa" / "legal_corpus_docs.jsonl"
            if not corpus_path.is_file():
                raise FileNotFoundError(
                    f"Chưa tải bộ thangvip tại {corpus_path}. "
                    "Hãy chạy [Bước 2] hoặc `uv run python scripts/download_datasets.py`."
                )
            limit = max(1, max_docs or 5)
            docs = load_parsed_documents_jsonl(corpus_path, max_documents=limit)
            summaries = self.ingest_parsed_documents(docs)
            loaded_ids = [s.doc_id for s in summaries]
            val_path = raw_dir / "thangvip_legal_qa" / "val.jsonl"
            if val_path.is_file():
                new_questions.extend(
                    self._load_matching_legal_qa_questions(val_path, loaded_ids, limit=18)
                )
            if not new_questions:
                for d in docs[:3]:
                    new_questions.extend(self._auto_generate_questions_for_doc(d))
        elif dataset_id == "uit_viquad2":
            val_path = raw_dir / "uit_viquad2" / "validation.json"
            if not val_path.is_file():
                raise FileNotFoundError(
                    f"Chưa tải bộ UIT-ViQuAD 2.0 tại {val_path}. "
                    "Hãy chạy [Bước 2] hoặc `uv run python scripts/download_datasets.py`."
                )
            limit = max(1, max_docs or 15)
            raw_payload = json.loads(val_path.read_text(encoding="utf-8"))
            docs_vq: list[ParsedDoclingDocument] = []
            for a_idx, article in enumerate(raw_payload.get("data", [])):
                art_title = normalize_nfc(str(article.get("title") or f"ViQuAD_{a_idx}"))
                for para in article.get("paragraphs", []):
                    ctx = normalize_nfc(str(para.get("context") or "")).strip()
                    if not ctx:
                        continue
                    p_doc_id = f"viquad_val_{len(docs_vq) + 1:03d}"
                    docs_vq.append(
                        self.parser.parse_markdown_text(
                            f"# {art_title}\n\n{ctx}",
                            doc_id=p_doc_id,
                            title=art_title,
                            source_path="uit_viquad2/validation.json",
                        )
                    )
                    for qa in para.get("qas", [])[:2]:
                        q_str = normalize_nfc(str(qa.get("question") or "")).strip()
                        if q_str:
                            cat_vq: QuestionCategory = (
                                "unanswerable" if qa.get("is_impossible") else "factoid"
                            )
                            new_questions.append(
                                SuggestedQuestion(
                                    question=q_str,
                                    category=cat_vq,
                                    label=self._category_label(cat_vq),
                                    source_doc_id=p_doc_id,
                                )
                            )
                    if len(docs_vq) >= limit:
                        break
                if len(docs_vq) >= limit:
                    break
            summaries = self.ingest_parsed_documents(docs_vq)
        else:
            raise ValueError(f"Mã bộ dữ liệu không hợp lệ: '{dataset_id}'.")

        added_q = self._register_suggested_questions(new_questions, prepend=True)
        return LoadDatasetResponse(
            dataset_id=dataset_id,
            documents_loaded=len(summaries),
            total_parents=self.docstore.count(),
            total_children=self.retriever.bm25.size,
            sample_questions_added=added_q,
            first_doc_id=summaries[0].doc_id if summaries else None,
            documents=summaries,
            suggested_questions=self.get_suggested_questions(limit=12),
        )

    def get_suggested_questions(
        self,
        *,
        limit: int = 12,
        doc_id: str | None = None,
    ) -> list[SuggestedQuestion]:
        """Trả về danh sách câu hỏi gợi ý động khớp với tài liệu/bộ dữ liệu đang nạp."""
        with self._write_lock:
            pool = list(self._suggested_questions)
            if doc_id:
                key = normalize_nfc(doc_id).strip()
                doc_specific = [q for q in pool if q.source_doc_id == key]
                if not doc_specific and key in self._documents:
                    doc_specific = self._auto_generate_questions_for_doc(self._documents[key])
                others = [q for q in pool if q.source_doc_id != key]
                ordered = doc_specific + others
            else:
                ordered = pool
        return ordered[: max(1, limit)]

    def ingest_document(
        self,
        doc_id: str,
        title: str,
        content: str,
        *,
        source_path: str | None = None,
    ) -> DocumentSummary:
        """Nạp trực tiếp văn bản Markdown/quy chế (hỗ trợ Chương/Điều/Khoản và bảng biểu)."""
        clean_id = normalize_nfc(doc_id).strip()
        if not clean_id:
            raise ValueError("Mã tài liệu `doc_id` không được để trống.")
        if not normalize_nfc(content).strip():
            raise ValueError("Nội dung tài liệu không được chỉ chứa khoảng trắng.")
        parsed = self.parser.parse_markdown_text(
            content,
            doc_id=clean_id,
            title=title.strip() or None,
            source_path=source_path,
        )
        return self._index_parsed_document(parsed)

    def list_documents(self) -> list[DocumentSummary]:
        with self._write_lock:
            summaries: list[DocumentSummary] = []
            for doc_id, doc in self._documents.items():
                cd = self._chunked.get(doc_id)
                summaries.append(
                    DocumentSummary(
                        doc_id=doc.doc_id,
                        title=doc.title,
                        char_count=len(doc.markdown_content),
                        num_parents=len(cd.parents) if cd else 0,
                        num_children=len(cd.children) if cd else 0,
                        has_tables=doc.has_tables,
                        parser_backend=doc.parser_backend,
                    )
                )
            return summaries

    def get_document(self, doc_id: str) -> DocumentDetail:
        key = normalize_nfc(doc_id)
        with self._write_lock:
            if key not in self._documents:
                raise KeyError(f"Không tìm thấy tài liệu có doc_id='{key}'.")
            doc = self._documents[key]
            cd = self._chunked.get(key)
            return DocumentDetail(
                doc_id=doc.doc_id,
                title=doc.title,
                content=doc.markdown_content,
                source_path=doc.source_path,
                has_tables=doc.has_tables,
                parser_backend=doc.parser_backend,
                parents=cd.parents if cd else [],
            )

    def get_parent(self, parent_id: str) -> Combo1ParentChunk:
        """Tra cứu nguyên văn Parent Chunk từ SQLite Parent Docstore theo `parent_id`."""
        key = normalize_nfc(parent_id)
        parent = self.docstore.get_parent(key)
        if parent is None:
            raise KeyError(f"Không tìm thấy Parent Chunk có parent_id='{key}'.")
        return parent

    def record_feedback(
        self,
        trace_id: str,
        *,
        helpful: bool,
        comment: str = "",
    ) -> FeedbackRecord:
        """Ghi nhận đánh giá hữu ích/không hữu ích lên Langfuse theo `trace_id`."""
        return self.tracer.record_feedback(trace_id, helpful=helpful, comment=comment)

    def health_info(self) -> dict[str, Any]:
        """Báo cáo trạng thái đầy đủ của Qdrant, SQLite Docstore, BM25, mô hình và Langfuse."""
        qdrant_count = self.retriever.dense.store.count()
        parent_count = self.docstore.count()
        bm25_count = self.retriever.bm25.size

        return {
            "status": "ok",
            "project": self.cfg.base.project.name,
            "environment": self.cfg.base.project.environment,
            "config_hash": self.cfg.config_hash(),
            "num_documents": len(self._documents),
            "num_parents": parent_count,
            "num_children": bm25_count,
            "qdrant": {
                "status": "ok",
                "mode": self.cfg.rag.qdrant.mode,
                "url": self.cfg.rag.qdrant.url,
                "collection": self.cfg.rag.qdrant.collection_name,
                "backend": type(self.retriever.dense.store).__name__,
                "indexed_children": qdrant_count,
            },
            "docstore": {
                "status": "ok",
                "sqlite_path": str(self.docstore_path),
                "num_parents": parent_count,
            },
            "bm25": {
                "status": "ok",
                "indexed_children": bm25_count,
            },
            "models": {
                "runtime_backend": self.cfg.rag.runtime_backend,
                "extractive": self.cfg.extractive.model.backbone,
                "extractive_backend": type(self.extractive_reader).__name__,
                "extractive_checkpoint": getattr(self.extractive_reader, "checkpoint_path", None),
                "extractive_threshold": getattr(
                    self.extractive_reader,
                    "no_answer_threshold",
                    self.cfg.extractive.no_answer.threshold,
                ),
                "dense": self.cfg.rag.dense.model_name,
                "dense_backend": type(self.retriever.dense.embedder).__name__,
                "reranker": self.cfg.rag.reranker.model_name,
                "reranker_backend": type(self.retriever.reranker).__name__,
                "llm": self.cfg.generation.generator.model_name,
                "llm_backend": type(self.llm_client).__name__,
            },
            "langfuse": self.tracer.status(),
        }

    @staticmethod
    def _iter_word_deltas(text: str) -> Iterator[str]:
        words = text.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")

    async def aanswer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: QueryMode = "auto_router",
    ) -> CascadeQAResponse:
        """Trả lời bất đồng bộ qua CascadeSmartRouter Combo 1 theo đúng `mode`."""
        return await self.router.aanswer(question, top_k=top_k, mode=mode)

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: QueryMode = "auto_router",
    ) -> CascadeQAResponse:
        """Trả lời đồng bộ tiện lợi cho CLI và kiểm thử."""
        return asyncio.run(self.aanswer(question, top_k=top_k, mode=mode))

    async def astream_query_events(
        self,
        question: str,
        *,
        mode: QueryMode = "auto_router",
        top_k: int | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Phát chuẩn 5 event SSE (`status`, `sources`, `token`, `citations`, `done`) an toàn."""
        q_nfc = normalize_nfc(question).strip()
        t_total = time.perf_counter()
        lat = StepLatencyBreakdown()

        trace = self.tracer.start_trace(
            name="vn_qa_rag_query",
            input_data={"question": q_nfc, "mode": mode, "top_k": top_k},
            metadata={"config_hash": self.cfg.config_hash()},
        )

        # Event 1: status (retrieving)
        yield (
            "status",
            {
                "stage": "retrieving",
                "mode": mode,
                "route": None,
                "reason": "hybrid_dense_bm25_rrf",
                "trace_id": trace.trace_id,
            },
        )

        # Span 1: retrieve (đẩy sang thread pool tránh block asyncio event loop)
        with trace.span("retrieve", input_data={"query": q_nfc, "mode": "hybrid_rerank"}) as sp:
            stage1 = await asyncio.to_thread(
                self.retriever.search_stage1_candidates,
                q_nfc,
                mode="hybrid_rerank",
            )
            sp.update(
                output={
                    "bm25_hits": len(stage1.bm25_hits),
                    "dense_hits": len(stage1.dense_hits),
                    "rrf_hits": len(stage1.rrf_hits),
                }
            )
        lat.retrieve_ms = stage1.retrieval_ms

        # Span 2: rerank (Cross-Encoder Reranker + Parent Chunk Expansion trên thread pool)
        with trace.span(
            "rerank",
            input_data={"candidates": len(stage1.stage_hits), "top_k": top_k},
        ) as sp:
            retrieval = await asyncio.to_thread(
                self.retriever.rerank_and_expand,
                stage1,
                top_k=top_k,
            )
            sp.update(
                output={
                    "num_parents": len(retrieval.parents),
                    "top_rerank_score": retrieval.top_rerank_score,
                    "early_abstention": retrieval.early_abstention_triggered,
                }
            )
        lat.rerank_ms = round(retrieval.rerank_ms + retrieval.expansion_ms, 3)

        parents = retrieval.parents
        max_rerank = retrieval.top_rerank_score

        # Event 2: sources (Parent Chunks kèm raw_text + metadata Combo 1)
        sources_payload = [
            {
                "index": idx,
                "parent_id": p.parent_id,
                "doc_id": p.doc_id,
                "hierarchy_path": p.hierarchy_path,
                "page_no": p.page_no,
                "has_table": p.has_table,
                "score": p.score,
                "start_char": p.start_char,
                "end_char": p.end_char,
                "raw_text": p.text,
            }
            for idx, p in enumerate(parents, start=1)
        ]
        yield (
            "sources",
            {
                "sources": sources_payload,
                "max_rerank_score": max_rerank,
                "trace_id": trace.trace_id,
            },
        )

        # Span 3: router (dùng ngưỡng thống nhất `cfg.early_abstention_threshold`)
        t_route = time.perf_counter()
        with trace.span(
            "router",
            input_data={"mode": mode, "max_rerank_score": max_rerank},
        ) as sp:
            min_rerank = self.cfg.early_abstention_threshold
            early_abstain = (not parents) or (max_rerank < min_rerank)
            needs_synthesis = self.router.is_synthesis_query(q_nfc)

            if early_abstain:
                planned_branch: Literal["abstain", "extractive", "rag"] = "abstain"
                plan_reason = "early_abstention_low_rerank_score"
            elif mode == "extractive_only":
                planned_branch = "extractive"
                plan_reason = "forced_extractive_only"
            elif mode == "rag_only":
                planned_branch = "rag"
                plan_reason = "forced_rag_only"
            elif self.cfg.generation.router.enabled and not needs_synthesis:
                planned_branch = "extractive"
                plan_reason = "candidate_fast_path_extractive"
            else:
                planned_branch = "rag"
                plan_reason = "synthesis_query_rag" if needs_synthesis else "rag_default"

            sp.update(
                output={
                    "planned_branch": planned_branch,
                    "reason": plan_reason,
                    "needs_synthesis": needs_synthesis,
                }
            )
        lat.router_ms = round((time.perf_counter() - t_route) * 1000.0, 3)

        # Nhánh 1: Early Abstention
        if planned_branch == "abstain":
            abstention = self.cfg.generation.generator.abstention_message
            yield (
                "status",
                {
                    "stage": "routed",
                    "mode": mode,
                    "route": "abstain",
                    "reason": plan_reason,
                    "trace_id": trace.trace_id,
                },
            )
            for delta in self._iter_word_deltas(abstention):
                yield ("token", {"delta": delta})
            yield ("citations", {"citations": [], "grounding": None})
            lat.total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            trace.finalize(output={"route_used": "abstain", "is_abstained": True})
            yield (
                "done",
                {
                    "answer": abstention,
                    "route_used": "abstain",
                    "mode": mode,
                    "routing_reason": plan_reason,
                    "is_abstained": True,
                    "confidence": 1.0,
                    "max_rerank_score": max_rerank,
                    "latency_ms": lat.model_dump(mode="json"),
                    "trace_id": trace.trace_id,
                },
            )
            return

        fallback_reason = plan_reason

        # Nhánh 2: Fast Path Extractive QA (hoặc chế độ extractive_only)
        if planned_branch == "extractive":
            top_parent = parents[0]
            t_ext = time.perf_counter()
            with trace.span(
                "extractive_qa",
                input_data={"parent_id": top_parent.parent_id, "mode": mode},
            ) as sp:
                pred = await asyncio.to_thread(
                    self.extractive_reader.extract,
                    q_nfc,
                    top_parent.text,
                    example_id=top_parent.parent_id,
                )
                sp.update(
                    output={
                        "is_unanswerable": pred.is_unanswerable,
                        "confidence": pred.confidence,
                        "char_start": pred.char_start,
                        "char_end": pred.char_end,
                    }
                )
            lat.extractive_qa_ms = round((time.perf_counter() - t_ext) * 1000.0, 3)

            min_conf = self.cfg.generation.router.extractive_min_confidence
            valid_span = (
                not pred.is_unanswerable
                and pred.confidence >= min_conf
                and pred.char_start is not None
                and pred.char_end is not None
                and 0 <= pred.char_start < pred.char_end <= len(top_parent.text)
            )
            if valid_span and pred.char_start is not None and pred.char_end is not None:
                s_char, e_char = pred.char_start, pred.char_end
                quote = top_parent.text[s_char:e_char]
                citation = GroundedCitationSpan(
                    citation_id=1,
                    parent_id=top_parent.parent_id,
                    doc_id=top_parent.doc_id,
                    hierarchy_path=top_parent.hierarchy_path,
                    page_no=top_parent.page_no,
                    has_table=top_parent.has_table,
                    start_char=s_char,
                    end_char=e_char,
                    global_start_char=top_parent.start_char + s_char,
                    global_end_char=top_parent.start_char + e_char,
                    quote=quote,
                    claim_text=quote,
                    grounding_method="extractive_qa",
                    grounding_score=pred.confidence,
                )
                ans_text = (
                    f"{quote} [1]"
                    if self.cfg.generation.generator.require_inline_citations
                    else quote
                )
                ext_reason = (
                    "forced_extractive_only"
                    if mode == "extractive_only"
                    else "fast_path_extractive_qa"
                )
                yield (
                    "status",
                    {
                        "stage": "routed",
                        "mode": mode,
                        "route": "extractive",
                        "reason": ext_reason,
                        "trace_id": trace.trace_id,
                    },
                )
                for delta in self._iter_word_deltas(ans_text):
                    yield ("token", {"delta": delta})
                yield (
                    "citations",
                    {"citations": [citation.model_dump(mode="json")], "grounding": None},
                )
                lat.total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
                trace.finalize(output={"route_used": "extractive", "confidence": pred.confidence})
                yield (
                    "done",
                    {
                        "answer": ans_text,
                        "route_used": "extractive",
                        "mode": mode,
                        "routing_reason": ext_reason,
                        "is_abstained": False,
                        "confidence": pred.confidence,
                        "max_rerank_score": max_rerank,
                        "latency_ms": lat.model_dump(mode="json"),
                        "trace_id": trace.trace_id,
                    },
                )
                return

            if mode == "extractive_only" or (
                pred.is_unanswerable and not self.cfg.generation.router.escalate_on_no_answer
            ):
                abstention = self.cfg.generation.generator.abstention_message
                abs_reason = (
                    "extractive_only_no_answer"
                    if mode == "extractive_only"
                    else "extractive_no_answer"
                )
                yield (
                    "status",
                    {
                        "stage": "routed",
                        "mode": mode,
                        "route": "abstain",
                        "reason": abs_reason,
                        "trace_id": trace.trace_id,
                    },
                )
                for delta in self._iter_word_deltas(abstention):
                    yield ("token", {"delta": delta})
                yield ("citations", {"citations": [], "grounding": None})
                lat.total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
                trace.finalize(output={"route_used": "abstain", "is_abstained": True})
                yield (
                    "done",
                    {
                        "answer": abstention,
                        "route_used": "abstain",
                        "mode": mode,
                        "routing_reason": abs_reason,
                        "is_abstained": True,
                        "confidence": pred.confidence,
                        "max_rerank_score": max_rerank,
                        "latency_ms": lat.model_dump(mode="json"),
                        "trace_id": trace.trace_id,
                    },
                )
                return

            fallback_reason = (
                "fallback_after_extractive_no_answer"
                if pred.is_unanswerable
                else "fallback_after_extractive_low_confidence"
            )

        # Nhánh 3: Fallback LLM Streaming + Span Grounding (bảo vệ lỗi mạng để luôn phát `done`)
        yield (
            "status",
            {
                "stage": "routed",
                "mode": mode,
                "route": "rag",
                "reason": fallback_reason,
                "trace_id": trace.trace_id,
            },
        )
        built_prompt = build_combo1_prompt(q_nfc, parents, self.cfg.generation.generator)

        # Span 5: llm_generate
        t_llm = time.perf_counter()
        chunks: list[str] = []
        stream_error: str | None = None
        with trace.span(
            "llm_generate",
            input_data={
                "model": self.cfg.generation.generator.model_name,
                "num_sources": len(parents),
            },
        ) as sp:
            try:
                if isinstance(self.llm_client, OfflineGroundedAsyncLLMClient):
                    token_stream = self.llm_client.astream_built_prompt(
                        built_prompt,
                        self.cfg.generation.generator,
                    )
                else:
                    token_stream = self.llm_client.astream(
                        built_prompt.messages,
                        self.cfg.generation.generator,
                    )
                async for delta in token_stream:
                    chunks.append(delta)
                    yield ("token", {"delta": delta})
                raw_answer = normalize_nfc("".join(chunks).strip())
                sp.update(output={"answer_chars": len(raw_answer), "chunks": len(chunks)})
            except Exception as exc:
                stream_error = str(exc)
                raw_answer = ""
                sp.update(output={"error": stream_error, "chunks": len(chunks)})
        lat.llm_generate_ms = round((time.perf_counter() - t_llm) * 1000.0, 3)

        if stream_error is not None:
            fallback_msg = self.cfg.generation.generator.abstention_message
            if not chunks:
                yield ("token", {"delta": fallback_msg})
            yield ("citations", {"citations": [], "grounding": None})
            lat.total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            trace.finalize(output={"route_used": "abstain", "error": stream_error})
            yield (
                "done",
                {
                    "answer": fallback_msg,
                    "route_used": "abstain",
                    "mode": mode,
                    "routing_reason": "llm_stream_error",
                    "is_abstained": True,
                    "confidence": 0.0,
                    "max_rerank_score": max_rerank,
                    "latency_ms": lat.model_dump(mode="json"),
                    "trace_id": trace.trace_id,
                    "error": stream_error,
                },
            )
            return

        # Span 6: span_grounding (chạy trên thread pool tránh block event loop)
        t_grd = time.perf_counter()
        with trace.span("span_grounding", input_data={"answer_chars": len(raw_answer)}) as sp:
            grounding = await asyncio.to_thread(
                self.span_grounder.ground,
                q_nfc,
                raw_answer,
                parents,
            )
            sp.update(
                output={
                    "is_abstained": grounding.is_abstained,
                    "is_valid": grounding.is_valid,
                    "invalid_citation_ids": grounding.invalid_citation_ids,
                    "num_grounded_spans": len(grounding.grounded_spans),
                    "support_ratio": grounding.support_ratio,
                }
            )
        lat.span_grounding_ms = round((time.perf_counter() - t_grd) * 1000.0, 3)

        grounding_failed = not grounding.is_abstained and should_abstain_from_grounding(
            grounding, self.cfg.generation.span_grounding
        )
        is_abstained = grounding.is_abstained or grounding_failed
        route_used: CascadeRoute = "abstain" if is_abstained else "rag"
        final_reason = "grounding_verification_failed" if grounding_failed else fallback_reason
        final_answer = (
            self.cfg.generation.generator.abstention_message
            if grounding_failed
            else grounding.answer
        )
        final_citations = [] if grounding_failed else grounding.grounded_spans
        final_conf = (
            0.0
            if grounding_failed
            else (1.0 if grounding.is_abstained else grounding.support_ratio)
        )
        lat.total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)

        # Event 4: citations
        yield (
            "citations",
            {
                "citations": [c.model_dump(mode="json") for c in final_citations],
                "grounding": grounding.model_dump(mode="json"),
            },
        )

        trace.finalize(
            output={
                "route_used": route_used,
                "routing_reason": final_reason,
                "is_abstained": is_abstained,
                "confidence": final_conf,
                "num_citations": len(final_citations),
            }
        )

        # Event 5: done
        yield (
            "done",
            {
                "answer": final_answer,
                "route_used": route_used,
                "mode": mode,
                "routing_reason": final_reason,
                "is_abstained": is_abstained,
                "confidence": final_conf,
                "max_rerank_score": max_rerank,
                "latency_ms": lat.model_dump(mode="json"),
                "trace_id": trace.trace_id,
            },
        )


def create_default_service(config_dir: Path | None = None) -> QAService:
    """Khởi tạo QAService Combo 1 mặc định đọc toàn bộ thông số từ `configs/*.yaml` và `.env`."""
    cfg = load_config(config_dir)
    return QAService(cfg)

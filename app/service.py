"""Tầng dịch vụ ứng dụng Combo 1: Docling + Parent-Child + Qdrant/BM25 + Cascade + Langfuse."""

from __future__ import annotations

import asyncio
import importlib.util
import re
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig, GeneratorConfig, load_config
from src.generation.generator import GroundedExtractiveSynthesisBackend
from src.generation.llm_client import (
    AsyncLLMClientProtocol,
    ChatMessage,
    OpenAICompatibleAsyncLLMClient,
)
from src.generation.prompt_builder import BuiltPrompt, build_combo1_prompt
from src.generation.prompting import ContextItem, PromptBundle
from src.generation.router import ExtractiveReaderProtocol, SmokeHeuristicExtractiveReader
from src.generation.smart_router import CascadeQAResponse, CascadeRoute, CascadeSmartRouter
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
from src.ingestion.hf_datasets import load_parsed_documents_jsonl
from src.ingestion.parent_child_chunker import (
    Combo1ChunkedDocument,
    Combo1ParentChunk,
    ParentChildChunker,
    SQLiteParentDocstore,
)
from src.ingestion.text_norm import WordSegmenter, create_word_segmenter, normalize_nfc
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

_GENERIC_BLOCK_RE = re.compile(r"^\[(\d+)\]\s*(?:[^\n]*)\n", re.MULTILINE)
_QUESTION_FALLBACK_RE = re.compile(
    r"(?:Câu hỏi|Question|Yêu cầu)\s*:\s*(.+?)(?:\n\n|\Z)", re.DOTALL
)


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


class OfflineGroundedAsyncLLMClient:
    """Async LLM client offline bám sát bằng chứng (không phụ thuộc cứng chuỗi template YAML)."""

    def __init__(
        self,
        segmenter: WordSegmenter,
        *,
        generator_cfg: GeneratorConfig | None = None,
    ) -> None:
        min_cov = generator_cfg.offline_min_query_coverage if generator_cfg else 0.45
        max_sent = generator_cfg.offline_max_sentences if generator_cfg else 3
        self._synth = GroundedExtractiveSynthesisBackend(
            segmenter=segmenter,
            min_query_coverage=min_cov,
            max_sentences=max_sent,
        )

    @staticmethod
    def _bundle_from_built_prompt(built_prompt: BuiltPrompt) -> PromptBundle:
        contexts = [
            ContextItem(
                index=src.index,
                parent_id=src.parent_id,
                doc_id=src.doc_id,
                section_path=src.hierarchy_path,
                is_table=src.has_table,
                char_start=src.start_char,
                char_end=src.end_char,
                text=src.text,
            )
            for src in built_prompt.sources
        ]
        return PromptBundle(
            question=built_prompt.question,
            system_prompt=built_prompt.system_prompt,
            user_prompt=built_prompt.user_prompt,
            full_prompt=built_prompt.full_prompt,
            contexts=contexts,
        )

    @staticmethod
    def _parse_prompt_bundle(messages: Sequence[ChatMessage]) -> PromptBundle:
        system_prompt = ""
        user_prompt = ""
        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            elif msg.role == "user":
                user_prompt = msg.content

        q_match = _QUESTION_FALLBACK_RE.search(user_prompt)
        if q_match:
            question = normalize_nfc(q_match.group(1).strip())
            context_region = user_prompt[: q_match.start()]
        else:
            paragraphs = [p.strip() for p in user_prompt.split("\n\n") if p.strip()]
            question = normalize_nfc(paragraphs[-1]) if paragraphs else normalize_nfc(user_prompt)
            context_region = "\n\n".join(paragraphs[:-1]) if len(paragraphs) > 1 else user_prompt

        matches = list(_GENERIC_BLOCK_RE.finditer(context_region))
        contexts: list[ContextItem] = []
        for idx, match in enumerate(matches):
            body_start = match.end()
            body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(context_region)
            body = normalize_nfc(context_region[body_start:body_end].strip())
            if not body:
                continue
            cit_idx = int(match.group(1))
            contexts.append(
                ContextItem(
                    index=cit_idx,
                    parent_id=f"src:p{cit_idx:04d}",
                    doc_id=f"src_{cit_idx}",
                    section_path="",
                    is_table="|" in body,
                    char_start=0,
                    char_end=len(body),
                    text=body,
                )
            )

        return PromptBundle(
            question=question or "câu hỏi",
            system_prompt=system_prompt or "system",
            user_prompt=user_prompt or "user",
            full_prompt=f"{system_prompt}\n\n{user_prompt}",
            contexts=contexts,
        )

    async def acomplete(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> str:
        bundle = self._parse_prompt_bundle(messages)
        return self._synth.generate(bundle, generator_cfg)

    async def astream(
        self,
        messages: Sequence[ChatMessage],
        generator_cfg: GeneratorConfig,
    ) -> AsyncIterator[str]:
        full = await self.acomplete(messages, generator_cfg)
        words = full.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")

    async def astream_built_prompt(
        self,
        built_prompt: BuiltPrompt,
        generator_cfg: GeneratorConfig,
    ) -> AsyncIterator[str]:
        """Tổng hợp trực tiếp từ `BuiltPrompt` cấu trúc (bền vững khi tùy biến YAML template)."""
        bundle = self._bundle_from_built_prompt(built_prompt)
        full = await asyncio.to_thread(self._synth.generate, bundle, generator_cfg)
        words = full.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")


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
            extractive_reader or SmokeHeuristicExtractiveReader(self.segmenter)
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
        self._hydrate_from_docstore()

        if load_default_tiny_doc:
            tiny_reg = cfg.resolve_path(cfg.base.paths.tiny_regulation_path)
            if tiny_reg.is_file() and normalize_nfc(tiny_reg.stem) not in self._documents:
                self.ingest_file(tiny_reg)

        if vlsp_corpus_jsonl is not None and vlsp_corpus_jsonl.is_file():
            self.ingest_vlsp_jsonl(vlsp_corpus_jsonl)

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
        env = self.cfg.env
        if (
            self.cfg.base.project.environment != "local_smoke"
            and (env.llm_base_url or env.llm_api_key)
            and self.cfg.generation.generator.provider
            in ("openai_compatible", "groq", "gemini", "openai", "ollama")
        ):
            return OpenAICompatibleAsyncLLMClient.from_config(self.cfg)
        return OfflineGroundedAsyncLLMClient(
            segmenter=self.segmenter,
            generator_cfg=self.cfg.generation.generator,
        )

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

            return DocumentSummary(
                doc_id=parsed_doc.doc_id,
                title=parsed_doc.title,
                char_count=len(parsed_doc.markdown_content),
                num_parents=len(chunked.parents),
                num_children=len(chunked.children),
                has_tables=parsed_doc.has_tables,
                parser_backend=parsed_doc.parser_backend,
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
            return self.ingest_file(tmp_path, doc_id=resolved_doc_id, title=title)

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

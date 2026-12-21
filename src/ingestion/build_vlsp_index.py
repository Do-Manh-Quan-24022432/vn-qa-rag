"""CLI xây dựng chỉ mục Combo 1 theo lô (streaming) và benchmark Retrieval trên VLSP 2025."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from src.config import AppConfig, load_config
from src.evaluation.retrieval_eval import (
    run_combo1_retrieval_benchmark,
    target_matches_haystack,
)
from src.ingestion.docling_parser import ParsedDoclingDocument
from src.ingestion.hf_datasets import (
    iter_vlsp_legal_corpus,
    load_parsed_documents_jsonl,
    load_vlsp_qa_non_reasoning,
    split_vlsp_qa_deterministic,
    vlsp_samples_to_retrieval_cases,
)
from src.ingestion.parent_child_chunker import (
    Combo1ChildChunk,
    ParentChildChunker,
    SQLiteParentDocstore,
)
from src.ingestion.text_norm import create_word_segmenter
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


def build_vlsp_combo1_index(
    cfg: AppConfig,
    docs: Iterable[ParsedDoclingDocument],
    *,
    docstore_path: Path | None = None,
    bm25_index_path: Path | None = None,
    export_jsonl_path: Path | None = None,
    skip_export_write: bool = False,
    embedder: DenseEmbedderProtocol | None = None,
    vector_store: ChildVectorStoreProtocol | None = None,
    reranker: RerankerProtocol | None = None,
) -> tuple[Combo1HybridRetriever, dict[str, Any]]:
    """Chunking Parent-Child + lưu SQLite Docstore + upsert Qdrant theo batch tránh OOM."""
    resolved_db = docstore_path or cfg.resolve_path(cfg.rag.chunking.docstore_sqlite_path)
    resolved_bm25 = bm25_index_path or cfg.resolve_path(cfg.rag.bm25.index_path)
    resolved_export = export_jsonl_path or cfg.resolve_path(
        cfg.base.datasets.legal_corpus.export_jsonl_path
    )
    resolved_export.parent.mkdir(parents=True, exist_ok=True)

    segmenter = create_word_segmenter(cfg.base.nlp, project_root=cfg.project_root)
    docstore = SQLiteParentDocstore(resolved_db)
    chunker = ParentChildChunker(cfg.rag.chunking, docstore=docstore)

    active_embedder: DenseEmbedderProtocol = embedder or MockDenseEmbedder(
        embedding_dim=cfg.rag.dense.embedding_dim,
        segmenter=segmenter,
        normalize=cfg.rag.dense.normalize_embeddings,
    )
    active_store: ChildVectorStoreProtocol = vector_store or InMemoryQdrantChildStore(
        distance=cfg.rag.qdrant.distance
    )
    active_reranker: RerankerProtocol = reranker or MockLexicalReranker(segmenter)

    retriever = Combo1HybridRetriever(
        cfg,
        docstore=docstore,
        segmenter=segmenter,
        embedder=active_embedder,
        vector_store=active_store,
        reranker=active_reranker,
    )

    batch_limit = max(1, cfg.rag.dense.upsert_batch_size)
    pending_children: list[Combo1ChildChunk] = []
    all_children_for_bm25: list[Combo1ChildChunk] = []
    indexed_doc_ids: list[str] = []
    num_docs = 0
    num_parents = 0

    tmp_export = resolved_export.with_name(f".{resolved_export.name}.tmp")
    export_fh = None if skip_export_write else tmp_export.open("w", encoding="utf-8")
    try:
        for doc in docs:
            num_docs += 1
            indexed_doc_ids.append(doc.doc_id)
            if export_fh is not None:
                export_fh.write(json.dumps(doc.model_dump(mode="json"), ensure_ascii=False) + "\n")
            chunked = chunker.chunk(doc, persist_parents=False)
            docstore.replace_document(doc, chunked.parents)
            num_parents += len(chunked.parents)
            pending_children.extend(chunked.children)
            all_children_for_bm25.extend(chunked.children)

            if len(pending_children) >= batch_limit:
                retriever.dense.index_children(pending_children)
                pending_children.clear()
    except Exception:
        if export_fh is not None:
            export_fh.close()
        if tmp_export.exists():
            tmp_export.unlink(missing_ok=True)
        docstore.close()
        raise
    finally:
        if export_fh is not None and not export_fh.closed:
            export_fh.close()

    if num_docs == 0:
        if tmp_export.exists():
            tmp_export.unlink(missing_ok=True)
        docstore.close()
        raise ValueError("Danh sách văn bản pháp luật không được rỗng.")

    if not skip_export_write and tmp_export.is_file():
        os.replace(tmp_export, resolved_export)

    if pending_children:
        retriever.dense.index_children(pending_children)
        pending_children.clear()

    retriever.bm25.fit(all_children_for_bm25)
    retriever.bm25.save(resolved_bm25)

    stats = {
        "num_documents": num_docs,
        "num_parents": num_parents,
        "num_children": len(all_children_for_bm25),
        "indexed_doc_ids": indexed_doc_ids,
        "docstore_path": str(resolved_db.resolve()),
        "bm25_index_path": str(resolved_bm25.resolve()),
        "export_jsonl_path": str(resolved_export.resolve()),
        "embedder": type(active_embedder).__name__,
        "vector_store": type(active_store).__name__,
        "reranker": type(active_reranker).__name__,
    }
    return retriever, stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "CLI lập chỉ mục Combo 1 cho `longstnguyen/vlsp2025-legal-corpus` "
            "và benchmark truy hồi trên `longstnguyen/vlsp2025-qa-non-reasoning`."
        )
    )
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--source", choices=("hf", "jsonl"), default="hf")
    parser.add_argument("--jsonl-path", type=Path, default=None)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--embedder", choices=("bge_m3", "mock"), default="bge_m3")
    parser.add_argument("--reranker", choices=("bge_reranker", "mock"), default="bge_reranker")
    parser.add_argument("--qdrant-backend", choices=("qdrant", "memory"), default="qdrant")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--docstore-path", type=Path, default=None)
    parser.add_argument("--bm25-index-path", type=Path, default=None)
    parser.add_argument("--export-jsonl-path", type=Path, default=None)
    parser.add_argument("--run-retrieval-eval", action="store_true")
    parser.add_argument("--max-eval-queries", type=int, default=None)
    parser.add_argument("--eval-output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config_dir)
    segmenter = create_word_segmenter(cfg.base.nlp, project_root=cfg.project_root)

    resolved_export_path = args.export_jsonl_path or cfg.resolve_path(
        cfg.base.datasets.legal_corpus.export_jsonl_path
    )
    skip_export = False
    if args.source == "jsonl":
        source_path = args.jsonl_path or cfg.resolve_path(
            cfg.base.datasets.legal_corpus.export_jsonl_path
        )
        skip_export = source_path.resolve() == resolved_export_path.resolve()
        docs: Iterable[ParsedDoclingDocument] = load_parsed_documents_jsonl(
            source_path, max_documents=args.max_docs
        )
    else:
        docs = iter_vlsp_legal_corpus(cfg, max_documents=args.max_docs)

    embedder: DenseEmbedderProtocol = (
        BGEEmbedder(cfg.rag.dense, device=args.device)
        if args.embedder == "bge_m3"
        else MockDenseEmbedder(
            embedding_dim=cfg.rag.dense.embedding_dim,
            segmenter=segmenter,
            normalize=cfg.rag.dense.normalize_embeddings,
        )
    )
    reranker: RerankerProtocol = (
        BGEReranker(cfg.rag.reranker, device=args.device)
        if args.reranker == "bge_reranker"
        else MockLexicalReranker(segmenter)
    )

    if args.qdrant_backend == "qdrant":
        api_key = cfg.env.qdrant_api_key.get_secret_value() if cfg.env.qdrant_api_key else None
        vector_store: ChildVectorStoreProtocol = QdrantChildStore(
            cfg.rag.qdrant,
            embedding_dim=embedder.embedding_dim,
            api_key=api_key,
            project_root=cfg.project_root,
        )
    else:
        vector_store = InMemoryQdrantChildStore(distance=cfg.rag.qdrant.distance)

    retriever, stats = build_vlsp_combo1_index(
        cfg,
        docs,
        docstore_path=args.docstore_path,
        bm25_index_path=args.bm25_index_path,
        export_jsonl_path=resolved_export_path,
        skip_export_write=skip_export,
        embedder=embedder,
        vector_store=vector_store,
        reranker=reranker,
    )

    indexed_haystack = " ".join(stats.get("indexed_doc_ids", []))
    output: dict[str, Any] = {
        "index_stats": {k: v for k, v in stats.items() if k != "indexed_doc_ids"}
    }
    try:
        if args.run_retrieval_eval:
            qa_cfg = cfg.base.datasets.legal_qa
            all_samples = load_vlsp_qa_non_reasoning(cfg)
            _, val_samples, _ = split_vlsp_qa_deterministic(
                all_samples,
                val_ratio=qa_cfg.val_ratio,
                test_ratio=qa_cfg.test_ratio,
                seed=cfg.base.project.seed,
            )
            max_q = (
                args.max_eval_queries
                if args.max_eval_queries is not None
                else qa_cfg.max_eval_samples
            )
            raw_cases = vlsp_samples_to_retrieval_cases(val_samples, max_cases=None)
            # Khi lập chỉ mục tập con (--max-docs), chỉ chấm câu hỏi có tài liệu đích trong chỉ mục
            in_corpus_cases = [
                c
                for c in raw_cases
                if any(
                    target_matches_haystack(t.split("::", 1)[0], indexed_haystack)
                    for t in c.relevant_targets
                    if "::" in t
                )
                or all("::" not in t for t in c.relevant_targets)
            ]
            cases = (
                (in_corpus_cases or raw_cases)[:max_q]
                if max_q is not None
                else (in_corpus_cases or raw_cases)
            )
            output["retrieval_eval_scope"] = {
                "total_val_cases": len(raw_cases),
                "in_corpus_cases": len(in_corpus_cases),
                "evaluated_cases": len(cases),
            }
            if cases:
                report = run_combo1_retrieval_benchmark(
                    retriever,
                    cases,
                    cfg,
                    output_dir=args.eval_output_dir,
                )
                output["retrieval_eval"] = report.model_dump(mode="json")
    finally:
        retriever.docstore.close()
        store_close = getattr(retriever.dense.store, "close", None)
        if callable(store_close):
            store_close()

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Bộ chuyển đổi dữ liệu Hugging Face chuẩn NFC cho Milestone 2–5.

Hỗ trợ 3 bộ dữ liệu chính khai báo trong `configs/base.yaml`:
- Milestone 2: `taidng/UIT-ViQuAD2.0` (HF Sequence format -> `ExtractiveExample`).
- Milestone 3 & 5: `longstnguyen/vlsp2025-legal-corpus` (struct metadata + chunks Chương/Điều ->
  `ParsedDoclingDocument` giữ nguyên phân cấp pháp luật Việt Nam).
- Milestone 3–5: `longstnguyen/vlsp2025-qa-non-reasoning` (ChatML `text` -> `VLSP2025QASample`,
  tách train/val/test xác định, xuất ca đánh giá Retrieval/RAG & mẫu SFT QLoRA).
"""

from __future__ import annotations

import json
import os
import random
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import AppConfig
from src.evaluation.rag_eval import Combo1RAGEvalCase
from src.evaluation.retrieval_eval import Combo1RetrievalBenchmarkCase
from src.extractive.dataset import AnswerSpan, ExtractiveExample
from src.ingestion.docling_parser import DoclingDocumentParser, ParsedDoclingDocument
from src.ingestion.text_norm import normalize_nfc, remap_char_offset_to_nfc

_CHATML_TURN_RE = re.compile(
    r"<\|im_start\|>\s*(system|user|assistant)\s*\n?(.*?)(?:<\|im_end\|>|(?=<\|im_start\|>)|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_DIEU_REF_RE = re.compile(r"(?<![^\W_])Điều\s+\d+[a-zđ]?(?![^\W_])", re.IGNORECASE)
_CHUONG_REF_RE = re.compile(
    r"(?<![^\W_])(?:Chương\s+(?:[IVXLCDM]+|\d+)|Phụ\s+lục\s+(?:[IVXLCDM]+|\d+))(?![^\W_])",
    re.IGNORECASE,
)
_DOC_IDENTITY_RE = re.compile(
    r"(?<![^\W_])\d+[A-Za-z]?/(?:"
    r"\d{4}/[A-ZĐƯ][A-ZĐƯa-zđư0-9-]*"
    r"|(?:VBHN|QĐ|CT|NQ|TT|TTLT|NĐ|PL|L|TB|KH|HD)-[A-ZĐƯ][A-ZĐƯa-zđư0-9-]*"
    r")(?![^\W_])"
)
_SAFE_DOC_ID_RE = re.compile(r"[^0-9A-Za-z_.-]+")


class VLSP2025QASample(BaseModel):
    """Một mẫu hỏi đáp pháp luật tiếng Việt chuẩn hóa NFC (hỗ trợ thangvip & VLSP 2025)."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    system_prompt: str = ""
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    cited_law_refs: list[str] = Field(default_factory=list)
    messages: list[dict[str, str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_nfc(self) -> VLSP2025QASample:
        self.sample_id = normalize_nfc(self.sample_id)
        self.system_prompt = normalize_nfc(self.system_prompt)
        self.question = normalize_nfc(self.question)
        self.answer = normalize_nfc(self.answer)
        self.cited_law_refs = [normalize_nfc(r) for r in self.cited_law_refs]
        self.messages = [
            {"role": str(m["role"]), "content": normalize_nfc(str(m["content"]))}
            for m in self.messages
        ]
        return self


class LegalRAGBenchmarkSample(BaseModel):
    """Mẫu benchmark RAG pháp luật 3 nhánh (`factoid` / `multi-hop` / `unanswerable`)."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    ground_truth_contexts: list[str] = Field(default_factory=list)
    ground_truth_answer: str = ""
    question_type: Literal["factoid", "multi-hop", "unanswerable"] = "factoid"
    is_unanswerable: bool = False

    @model_validator(mode="after")
    def enforce_nfc(self) -> LegalRAGBenchmarkSample:
        self.sample_id = normalize_nfc(self.sample_id)
        self.question = normalize_nfc(self.question)
        self.ground_truth_contexts = [
            normalize_nfc(c) for c in self.ground_truth_contexts if normalize_nfc(c).strip()
        ]
        self.ground_truth_answer = normalize_nfc(self.ground_truth_answer)
        return self


def _resolve_hf_token(cfg: AppConfig) -> str | None:
    if cfg.env.hf_token is not None:
        secret = cfg.env.hf_token.get_secret_value().strip()
        if secret:
            return secret
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    return env_tok or None


def _load_hf_dataset_lazy(
    repo_id: str,
    *,
    split: str,
    cfg: AppConfig,
    gated: bool = False,
    streaming: bool = False,
) -> Iterable[Mapping[str, Any]]:
    """Lazy-import `datasets.load_dataset` với kiểm tra rõ quyền truy cập cho repo gated."""
    token = _resolve_hf_token(cfg)
    if gated and not token:
        raise RuntimeError(
            f"Bộ dữ liệu `{repo_id}` là kho gated (auto-approved) trên Hugging Face. "
            f"Vui lòng truy cập https://huggingface.co/datasets/{repo_id} để chấp thuận điều khoản "
            "và khai báo `HF_TOKEN` trong `.env` hoặc Colab Secrets trước khi tải."
        )
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Thư viện `datasets` chưa được cài đặt trong môi trường cục bộ. "
            "Hãy chạy trên Google Colab hoặc xác nhận trước khi cài nhóm gói `[ml]`."
        ) from exc

    return load_dataset(repo_id, split=split, token=token, streaming=streaming)


# ---------------------------------------------------------------------------
# 1. Milestone 2: Adapter cho `taidng/UIT-ViQuAD2.0`
# ---------------------------------------------------------------------------


def _extract_span_pairs(raw_answers: Any) -> list[tuple[str, int]]:
    """Hỗ trợ cả HF Sequence columnar (`{text: [...], answer_start: [...]}`) và list[dict]."""
    if not raw_answers:
        return []
    if isinstance(raw_answers, Mapping):
        texts = raw_answers.get("text") or []
        starts = raw_answers.get("answer_start") or []
        return [
            (str(t), int(s))
            for t, s in zip(texts, starts, strict=False)
            if isinstance(t, str) and t.strip()
        ]
    if isinstance(raw_answers, Sequence) and not isinstance(raw_answers, (str, bytes)):
        pairs: list[tuple[str, int]] = []
        for item in raw_answers:
            if isinstance(item, Mapping) and str(item.get("text", "")).strip():
                pairs.append((str(item["text"]), int(item.get("answer_start", 0))))
        return pairs
    return []


def _align_answer_span_in_nfc(
    raw_context: str,
    nfc_context: str,
    raw_text: str,
    raw_start: int,
    *,
    strict_offset: bool = False,
    repair_window: int = 24,
) -> AnswerSpan | None:
    """Chuẩn hóa đáp án về NFC và sửa sai lệch offset nhỏ do nhiễu dữ liệu gốc (nếu cho phép)."""
    nfc_text = normalize_nfc(raw_text)
    if not nfc_text:
        return None

    if strict_offset and (raw_start < 0 or raw_start > len(raw_context)):
        raise ValueError(
            f"Chỉ số answer_start={raw_start} nằm ngoài phạm vi context (len={len(raw_context)})."
        )
    clamped_start = min(max(0, raw_start), len(raw_context))
    remapped = remap_char_offset_to_nfc(raw_context, clamped_start)
    if nfc_context[remapped : remapped + len(nfc_text)] == nfc_text:
        return AnswerSpan(text=nfc_text, answer_start=remapped)

    # Thử bỏ khoảng trắng dư ở đầu/cuối đáp án nếu có
    stripped = nfc_text.strip()
    if not stripped:
        return None
    if not strict_offset:
        win_lo = max(0, remapped - repair_window)
        win_hi = min(len(nfc_context), remapped + len(nfc_text) + repair_window)
        local_pos = nfc_context.find(stripped, win_lo, win_hi)
        if local_pos != -1:
            return AnswerSpan(text=stripped, answer_start=local_pos)
        global_pos = nfc_context.find(stripped)
        if global_pos != -1:
            return AnswerSpan(text=stripped, answer_start=global_pos)
        return None

    actual = nfc_context[remapped : remapped + len(nfc_text)]
    raise ValueError(
        f"Lệch offset UIT-ViQuAD2.0: mong đợi {nfc_text!r} tại {remapped}, thực tế là {actual!r}."
    )


def parse_hf_viquad2_row(
    row: Mapping[str, Any],
    *,
    strict_offset: bool = False,
    repair_window: int = 24,
) -> ExtractiveExample | None:
    """Chuyển một dòng từ `taidng/UIT-ViQuAD2.0` thành `ExtractiveExample` chuẩn NFC."""
    raw_context = str(row.get("context", ""))
    question = normalize_nfc(str(row.get("question", "")).strip())
    if not raw_context.strip() or not question:
        return None

    nfc_context = normalize_nfc(raw_context)
    qa_id = normalize_nfc(str(row.get("id") or row.get("uit_id") or "")).strip()
    if not qa_id:
        return None
    title = normalize_nfc(str(row.get("title", "")))

    raw_is_impossible = bool(row.get("is_impossible", False))
    answer_pairs = _extract_span_pairs(row.get("answers"))
    plausible_pairs = _extract_span_pairs(row.get("plausible_answers"))

    is_impossible = raw_is_impossible or (len(answer_pairs) == 0)

    answers: list[AnswerSpan] = []
    if not is_impossible:
        for text_val, start_val in answer_pairs:
            aligned = _align_answer_span_in_nfc(
                raw_context,
                nfc_context,
                text_val,
                start_val,
                strict_offset=strict_offset,
                repair_window=repair_window,
            )
            if aligned is not None:
                answers.append(aligned)
        if not answers:
            return None

    plausible_answers: list[AnswerSpan] = []
    for text_val, start_val in plausible_pairs:
        aligned = _align_answer_span_in_nfc(
            raw_context,
            nfc_context,
            text_val,
            start_val,
            strict_offset=False,
            repair_window=repair_window,
        )
        if aligned is not None:
            plausible_answers.append(aligned)

    return ExtractiveExample(
        id=qa_id,
        title=title,
        context=nfc_context,
        question=question,
        answers=answers,
        is_impossible=is_impossible,
        plausible_answers=plausible_answers,
    )


def load_hf_viquad2_split(
    cfg: AppConfig,
    *,
    split: str | None = None,
    max_samples: int | None = None,
    repo_id: str | None = None,
    strict_offset: bool = False,
) -> list[ExtractiveExample]:
    """Tải và chuẩn hóa một split từ `taidng/UIT-ViQuAD2.0` theo cấu hình `configs/base.yaml`."""
    ds_cfg = cfg.base.datasets.extractive
    resolved_repo = repo_id or ds_cfg.hf_repo_id
    resolved_split = split or ds_cfg.train_split
    limit = max_samples
    if limit is None:
        limit = (
            ds_cfg.max_train_samples
            if resolved_split == ds_cfg.train_split
            else ds_cfg.max_eval_samples
        )

    rows = _load_hf_dataset_lazy(
        resolved_repo,
        split=resolved_split,
        cfg=cfg,
        gated=ds_cfg.gated,
        streaming=False,
    )
    examples: list[ExtractiveExample] = []
    seen_ids: set[str] = set()
    for row in rows:
        ex = parse_hf_viquad2_row(
            row,
            strict_offset=strict_offset,
            repair_window=ds_cfg.offset_repair_window,
        )
        if ex is None or ex.id in seen_ids:
            continue
        seen_ids.add(ex.id)
        examples.append(ex)
        if limit is not None and len(examples) >= limit:
            break
    return examples


def export_viquad2_to_squad_json(
    examples: Sequence[ExtractiveExample],
    output_path: Path,
    *,
    version: str = "UIT-ViQuAD2.0-NFC",
) -> Path:
    """Xuất danh sách `ExtractiveExample` chuẩn NFC sang tệp JSON chuẩn SQuAD v2.0."""
    by_article: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for ex in examples:
        title = ex.title or "UIT-ViQuAD2.0"
        by_article.setdefault(title, {}).setdefault(ex.context, []).append(
            {
                "id": ex.id,
                "question": ex.question,
                "answers": [{"text": a.text, "answer_start": a.answer_start} for a in ex.answers],
                "is_impossible": ex.is_impossible,
                "plausible_answers": [
                    {"text": p.text, "answer_start": p.answer_start} for p in ex.plausible_answers
                ],
            }
        )

    data_articles = [
        {
            "title": title,
            "paragraphs": [{"context": ctx, "qas": qas} for ctx, qas in ctx_map.items()],
        }
        for title, ctx_map in by_article.items()
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"version": version, "data": data_articles}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


# ---------------------------------------------------------------------------
# 2. Milestone 3 & 5: Adapter cho `longstnguyen/vlsp2025-legal-corpus`
# ---------------------------------------------------------------------------


def _sanitize_doc_id(doc_identity: str, raw_id: Any) -> str:
    candidate = normalize_nfc(doc_identity).strip()
    if candidate:
        # Chuyển Đ/đ và dấu tiếng Việt về slug ASCII an toàn (vd: 15/2024/NĐ-CP -> ND-CP)
        folded = candidate.replace("Đ", "D").replace("đ", "d")
        folded = "".join(
            ch for ch in unicodedata.normalize("NFD", folded) if unicodedata.category(ch) != "Mn"
        )
        cleaned = _SAFE_DOC_ID_RE.sub("_", folded).strip("_")
        if cleaned:
            return f"vlsp_{cleaned}"
    return f"vlsp_doc_{raw_id}"


def _format_heading_line(prefix: str, label: str, *, fallback_prefix: str) -> str:
    clean = normalize_nfc(label).strip()
    if not clean:
        return ""
    if clean.startswith("#"):
        return clean
    if clean.lower().startswith(fallback_prefix.lower()):
        return f"{prefix} {clean}"
    return f"{prefix} {fallback_prefix} {clean}"


def _extract_article_heading_and_body(article_content: str) -> tuple[str, str]:
    nfc = normalize_nfc(article_content).strip()
    if not nfc:
        return "", ""
    lines = [ln.strip() for ln in nfc.splitlines() if ln.strip()]
    if not lines:
        return "", ""
    first = lines[0]
    if re.match(r"^(?:#+\s*)?Điều\s+\d+[a-zđ]?\b", first, re.IGNORECASE):
        body = "\n".join(lines[1:]).strip()
        return first, body
    return "", nfc


def group_thangvip_articles_to_documents(
    rows: Iterable[Mapping[str, Any]],
    *,
    parser: DoclingDocumentParser | None = None,
    repo_id: str | None = None,
    max_documents: int | None = None,
) -> list[ParsedDoclingDocument]:
    """Gom các điều luật cùng `doc_name` từ `thangvip/vietnamese-legal-qa` thành văn bản luật."""
    grouped_articles: dict[str, list[tuple[str, str]]] = {}
    doc_types: dict[str, str] = {}

    for row in rows:
        doc_name = normalize_nfc(str(row.get("doc_name") or "")).strip()
        article_content = normalize_nfc(str(row.get("article_content") or "")).strip()
        if not doc_name or not article_content:
            continue
        if (
            max_documents is not None
            and doc_name not in grouped_articles
            and len(grouped_articles) >= max_documents
        ):
            continue
        grouped_articles.setdefault(doc_name, []).append(
            _extract_article_heading_and_body(article_content)
        )
        if doc_name not in doc_types:
            doc_types[doc_name] = normalize_nfc(str(row.get("doc_type_name") or "")).strip()

    documents: list[ParsedDoclingDocument] = []
    seen_ids: set[str] = set()
    for idx, (doc_name, articles) in enumerate(grouped_articles.items(), start=1):
        id_match = _DOC_IDENTITY_RE.search(doc_name)
        doc_identity = id_match.group(0) if id_match else ""
        doc_type = doc_types.get(doc_name, "")

        lines: list[str] = [f"# {doc_name}"]
        meta_parts: list[str] = []
        if doc_type:
            meta_parts.append(f"Loại văn bản: {doc_type}")
        if doc_identity:
            meta_parts.append(f"Số hiệu: {doc_identity}")
        if meta_parts:
            lines.append(" | ".join(meta_parts))

        for heading, body in articles:
            if heading:
                lines.append(_format_heading_line("###", heading, fallback_prefix="Điều"))
            if body:
                lines.append(body)

        markdown_text = normalize_nfc("\n\n".join(lines))
        base_id = _sanitize_doc_id(doc_identity, f"doc_{idx:04d}").replace("vlsp_", "law_", 1)
        doc_id = base_id if base_id not in seen_ids else f"{base_id}_{idx}"
        seen_ids.add(doc_id)
        source_uri = f"hf://{repo_id}/{doc_id}" if repo_id else f"law://{doc_id}"

        if parser is not None:
            parsed = parser.parse_markdown_text(
                markdown_text,
                doc_id=doc_id,
                title=doc_name,
                source_path=source_uri,
            )
        else:
            parsed = DoclingDocumentParser._assemble_document(
                doc_id=doc_id,
                raw_pages=[(1, markdown_text)],
                source_path=source_uri,
                parser_backend="markdown_native",
                title_override=doc_name,
            )
        documents.append(parsed)

    return documents


def parse_vlsp_legal_corpus_row(
    row: Mapping[str, Any],
    *,
    parser: DoclingDocumentParser | None = None,
    skip_deprecated: bool = False,
    deprecated_doc_ids: set[str] | None = None,
    repo_id: str | None = None,
) -> ParsedDoclingDocument | None:
    """Chuyển một văn bản luật (`thangvip/vietnamese-legal-qa` hoặc `vlsp2025-legal-corpus`).

    Bảo toàn phân cấp `Chương > Điều > Khoản` theo schema thực tế của HF.
    """
    if "article_content" in row and "doc_name" in row:
        docs = group_thangvip_articles_to_documents(
            [row], parser=parser, repo_id=repo_id, max_documents=1
        )
        return docs[0] if docs else None
    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    raw_id = meta.get("Id", row.get("id", "unknown"))
    doc_identity = normalize_nfc(str(meta.get("DocIdentity") or "")).strip()
    doc_name = normalize_nfc(str(meta.get("DocName") or "")).strip()
    issue_date = normalize_nfc(str(meta.get("IssueDate") or "")).strip()
    organ_name = normalize_nfc(str(meta.get("OrganName") or "")).strip()
    deprecated_list = meta.get("Deprecated") or []

    if skip_deprecated:
        if deprecated_doc_ids is not None:
            if doc_identity and doc_identity in deprecated_doc_ids:
                return None
        elif isinstance(deprecated_list, Sequence) and len(deprecated_list) > 0:
            return None

    chunks = row.get("chunks") or []
    lines: list[str] = []
    title_display = doc_name or doc_identity or f"Văn bản pháp luật {raw_id}"
    header_line = (
        f"# {doc_name} ({doc_identity})"
        if doc_name and doc_identity and doc_identity not in doc_name
        else f"# {title_display}"
    )
    lines.append(header_line)

    meta_parts: list[str] = []
    if doc_identity:
        meta_parts.append(f"Số hiệu: {doc_identity}")
    if organ_name:
        meta_parts.append(f"Cơ quan ban hành: {organ_name}")
    if issue_date:
        meta_parts.append(f"Ngày ban hành: {issue_date}")
    if meta_parts:
        lines.append(" | ".join(meta_parts))

    body_count = 0
    last_phan = ""
    last_chuong = ""
    last_muc = ""
    last_tieu_muc = ""

    if isinstance(chunks, Sequence) and not isinstance(chunks, (str, bytes)):
        for ch in chunks:
            if not isinstance(ch, Mapping):
                continue
            phan = normalize_nfc(str(ch.get("phần") or ch.get("phan") or "")).strip()
            chuong = normalize_nfc(
                str(ch.get("chương") or ch.get("chuong") or ch.get("phụ lục") or "")
            ).strip()
            muc = normalize_nfc(str(ch.get("mục") or ch.get("muc") or "")).strip()
            tieu_muc = normalize_nfc(str(ch.get("tiểu mục") or ch.get("tieu_muc") or "")).strip()
            dieu = normalize_nfc(str(ch.get("điều") or ch.get("dieu") or "")).strip()
            noi_dung = normalize_nfc(
                str(ch.get("nội dung") or ch.get("noi_dung") or ch.get("content") or "")
            ).strip()

            if not noi_dung and not dieu:
                continue

            if phan and phan != last_phan:
                lines.append(_format_heading_line("##", phan, fallback_prefix="Phần"))
                last_phan = phan
                last_chuong = ""
                last_muc = ""
                last_tieu_muc = ""
            if chuong and chuong != last_chuong:
                fb_ch = "Phụ lục" if chuong.lower().startswith("phụ lục") else "Chương"
                lines.append(_format_heading_line("##", chuong, fallback_prefix=fb_ch))
                last_chuong = chuong
                last_muc = ""
                last_tieu_muc = ""
            if muc and muc != last_muc:
                lines.append(_format_heading_line("###", muc, fallback_prefix="Mục"))
                last_muc = muc
                last_tieu_muc = ""
            if tieu_muc and tieu_muc != last_tieu_muc:
                lines.append(_format_heading_line("####", tieu_muc, fallback_prefix="Tiểu mục"))
                last_tieu_muc = tieu_muc
            if dieu:
                lines.append(_format_heading_line("###", dieu, fallback_prefix="Điều"))
            if noi_dung:
                lines.append(noi_dung)
                body_count += 1
    else:
        fallback_text = normalize_nfc(str(row.get("doc_content") or row.get("text") or "")).strip()
        if fallback_text:
            lines.append(fallback_text)
            body_count += 1

    if body_count == 0:
        return None

    markdown_text = normalize_nfc("\n\n".join(lines))
    doc_id = _sanitize_doc_id(doc_identity, raw_id)
    source_uri = f"hf://{repo_id}/{doc_id}" if repo_id else f"vlsp://{doc_id}"
    if parser is not None:
        return parser.parse_markdown_text(
            markdown_text,
            doc_id=doc_id,
            title=title_display,
            source_path=source_uri,
        )

    return DoclingDocumentParser._assemble_document(
        doc_id=doc_id,
        raw_pages=[(1, markdown_text)],
        source_path=source_uri,
        parser_backend="markdown_native",
        title_override=title_display,
    )


def iter_vlsp_legal_corpus(
    cfg: AppConfig,
    *,
    max_documents: int | None = None,
    streaming: bool | None = None,
    repo_id: str | None = None,
) -> Iterator[ParsedDoclingDocument]:
    """Duyệt streaming từng văn bản từ `longstnguyen/vlsp2025-legal-corpus` (tránh tràn RAM)."""
    ds_cfg = cfg.base.datasets.legal_corpus
    resolved_repo = repo_id or ds_cfg.hf_repo_id
    limit = ds_cfg.max_documents if max_documents is None else max_documents
    use_streaming = True if streaming is None else streaming

    rows = _load_hf_dataset_lazy(
        resolved_repo,
        split=ds_cfg.split,
        cfg=cfg,
        gated=ds_cfg.gated,
        streaming=use_streaming,
    )
    parser = DoclingDocumentParser(cfg.rag.docling)
    row_iter = iter(rows)
    first_row = next(row_iter, None)
    if first_row is None:
        return

    # Tự nhận diện định dạng `thangvip/vietnamese-legal-qa` (gom các điều luật cùng văn bản)
    if "article_content" in first_row and "doc_name" in first_row:

        def _chain_rows() -> Iterator[Mapping[str, Any]]:
            yield first_row
            yield from row_iter

        yield from group_thangvip_articles_to_documents(
            _chain_rows(),
            parser=parser,
            repo_id=resolved_repo,
            max_documents=limit,
        )
        return

    seen_ids: set[str] = set()
    emitted = 0

    def _vlsp_rows() -> Iterator[Mapping[str, Any]]:
        yield first_row
        yield from row_iter

    for idx, row in enumerate(_vlsp_rows()):
        parsed = parse_vlsp_legal_corpus_row(
            row,
            parser=parser,
            skip_deprecated=ds_cfg.skip_deprecated,
            repo_id=resolved_repo,
        )
        if parsed is None:
            continue
        if parsed.doc_id in seen_ids:
            parsed = parsed.model_copy(update={"doc_id": f"{parsed.doc_id}_{idx}"})
        seen_ids.add(parsed.doc_id)
        yield parsed
        emitted += 1
        if limit is not None and emitted >= limit:
            break


def load_vlsp_legal_corpus(
    cfg: AppConfig,
    *,
    max_documents: int | None = None,
    streaming: bool | None = None,
    repo_id: str | None = None,
) -> list[ParsedDoclingDocument]:
    """Tải danh sách văn bản từ `longstnguyen/vlsp2025-legal-corpus` (mặc định streaming)."""
    return list(
        iter_vlsp_legal_corpus(
            cfg,
            max_documents=max_documents,
            streaming=streaming,
            repo_id=repo_id,
        )
    )


def save_parsed_documents_jsonl(
    docs: Sequence[ParsedDoclingDocument],
    output_path: Path,
) -> Path:
    """Lưu danh sách `ParsedDoclingDocument` ra JSONL UTF-8 để tái nạp nhanh cho Demo/Eval."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc.model_dump(mode="json"), ensure_ascii=False) + "\n")
    return output_path


def load_parsed_documents_jsonl(
    jsonl_path: Path,
    *,
    max_documents: int | None = None,
) -> list[ParsedDoclingDocument]:
    """Nạp lại `ParsedDoclingDocument` từ tệp JSONL đã tiền xử lý từ VLSP 2025 Legal Corpus."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp corpus JSONL: {jsonl_path}")
    docs: list[ParsedDoclingDocument] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            docs.append(ParsedDoclingDocument.model_validate(json.loads(stripped)))
            if max_documents is not None and len(docs) >= max_documents:
                break
    return docs


# ---------------------------------------------------------------------------
# 3. Milestone 3–5: Adapter cho `longstnguyen/vlsp2025-qa-non-reasoning`
# ---------------------------------------------------------------------------


def parse_chatml_text(raw_text: str) -> list[dict[str, str]]:
    """Tách chuỗi ChatML (`<|im_start|>role ... <|im_end|>`) thành danh sách lượt hội thoại NFC."""
    nfc = normalize_nfc(raw_text)
    turns: list[dict[str, str]] = []
    for match in _CHATML_TURN_RE.finditer(nfc):
        role = match.group(1).strip().lower()
        content = normalize_nfc(match.group(2).strip())
        if content:
            turns.append({"role": role, "content": content})
    return turns


def extract_vietnamese_legal_refs(text: str) -> list[str]:
    """Trích xuất tự động các tham chiếu văn bản luật (`Điều X`, `Chương Y`, `61/2024/QH15`)."""
    nfc = normalize_nfc(text)
    found: list[str] = []
    for pattern in (_DOC_IDENTITY_RE, _DIEU_REF_RE, _CHUONG_REF_RE):
        for match in pattern.finditer(nfc):
            val = normalize_nfc(match.group(0).strip())
            if val not in found:
                found.append(val)
    return found


def parse_vlsp_qa_row(
    row: Mapping[str, Any],
    *,
    index: int = 0,
) -> VLSP2025QASample | None:
    """Chuyển một dòng từ `longstnguyen/vlsp2025-qa-non-reasoning` thành `VLSP2025QASample`."""
    turns: list[dict[str, str]] = []
    if isinstance(row.get("messages"), Sequence) and not isinstance(row.get("messages"), str):
        for m in row["messages"]:
            if isinstance(m, Mapping) and m.get("role") and m.get("content"):
                turns.append(
                    {
                        "role": str(m["role"]).strip().lower(),
                        "content": normalize_nfc(str(m["content"]).strip()),
                    }
                )
    elif isinstance(row.get("text"), str) and row["text"].strip():
        turns = parse_chatml_text(row["text"])
    elif row.get("question") and row.get("answer"):
        turns = [
            {"role": "user", "content": normalize_nfc(str(row["question"]).strip())},
            {"role": "assistant", "content": normalize_nfc(str(row["answer"]).strip())},
        ]

    system_prompt = next((t["content"] for t in turns if t["role"] == "system"), "")
    question = next((t["content"] for t in turns if t["role"] == "user"), "")
    answer = next((t["content"] for t in reversed(turns) if t["role"] == "assistant"), "")
    if not question or not answer:
        return None

    refs = extract_vietnamese_legal_refs(f"{question}\n{answer}")
    raw_id = row.get("id") or f"vlsp_qa_{index:06d}"
    return VLSP2025QASample(
        sample_id=str(raw_id),
        system_prompt=system_prompt,
        question=question,
        answer=answer,
        cited_law_refs=refs,
        messages=turns,
    )


def parse_thangvip_qa_row(
    row: Mapping[str, Any],
    *,
    row_index: int = 0,
) -> list[VLSP2025QASample]:
    """Tách danh sách `generated_qa_pairs` từ một điều luật của `thangvip/vietnamese-legal-qa`."""
    raw_pairs = row.get("generated_qa_pairs")
    if not isinstance(raw_pairs, Sequence) or isinstance(raw_pairs, (str, bytes)):
        return []

    doc_name = normalize_nfc(str(row.get("doc_name") or "")).strip()
    article_content = normalize_nfc(str(row.get("article_content") or "")).strip()
    heading, _ = _extract_article_heading_and_body(article_content)
    base_refs = extract_vietnamese_legal_refs(f"{doc_name}\n{heading}")

    out: list[VLSP2025QASample] = []
    for p_idx, pair in enumerate(raw_pairs):
        if not isinstance(pair, Mapping):
            continue
        question = normalize_nfc(str(pair.get("question") or "")).strip()
        answer = normalize_nfc(str(pair.get("answer") or "")).strip()
        if not question or not answer:
            continue
        refs = list(base_refs)
        for ref in extract_vietnamese_legal_refs(f"{question}\n{answer}"):
            if ref not in refs:
                refs.append(ref)
        out.append(
            VLSP2025QASample(
                sample_id=f"law_qa_{row_index:05d}_{p_idx:02d}",
                system_prompt="",
                question=question,
                answer=answer,
                cited_law_refs=refs,
                messages=[
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
            )
        )
    return out


def load_vlsp_qa_non_reasoning(
    cfg: AppConfig,
    *,
    max_samples: int | None = None,
    streaming: bool = False,
    repo_id: str | None = None,
) -> list[VLSP2025QASample]:
    """Tải tập QA pháp luật (`thangvip/vietnamese-legal-qa` hoặc `vlsp2025-qa-non-reasoning`)."""
    ds_cfg = cfg.base.datasets.legal_qa
    resolved_repo = repo_id or ds_cfg.hf_repo_id
    rows = _load_hf_dataset_lazy(
        resolved_repo,
        split=ds_cfg.split,
        cfg=cfg,
        gated=ds_cfg.gated,
        streaming=streaming,
    )
    samples: list[VLSP2025QASample] = []
    for idx, row in enumerate(rows):
        if isinstance(row.get("generated_qa_pairs"), Sequence) and not isinstance(
            row.get("generated_qa_pairs"), (str, bytes)
        ):
            for item in parse_thangvip_qa_row(row, row_index=idx):
                samples.append(item)
                if max_samples is not None and len(samples) >= max_samples:
                    return samples
            continue

        parsed = parse_vlsp_qa_row(row, index=idx)
        if parsed is None:
            continue
        samples.append(parsed)
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples


def split_vlsp_qa_deterministic(
    samples: Sequence[VLSP2025QASample],
    *,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[VLSP2025QASample], list[VLSP2025QASample], list[VLSP2025QASample]]:
    """Chia xác định `train / val / test` theo `seed` để tránh rò rỉ dữ liệu giữa QLoRA và Eval."""
    items = list(samples)
    rng = random.Random(seed)
    rng.shuffle(items)

    n = len(items)
    if n < 3:
        return items, [], []

    n_test = max(1, round(n * test_ratio))
    n_val = max(1, round(n * val_ratio))
    if n_test + n_val >= n:
        n_test = 1
        n_val = 1 if n >= 3 else 0

    test_split = items[:n_test]
    val_split = items[n_test : n_test + n_val]
    train_split = items[n_test + n_val :]
    return train_split, val_split, test_split


def _build_vlsp_composite_targets(cited_law_refs: Sequence[str]) -> list[str]:
    """Tạo nhãn đích chính xác cho VLSP 2025: ghép `Số_hiệu::Điều X` khi mẫu trích đúng 1 luật."""
    doc_refs = [r for r in cited_law_refs if _DOC_IDENTITY_RE.fullmatch(r)]
    dieu_refs = [r for r in cited_law_refs if _DIEU_REF_RE.fullmatch(r)]
    chuong_refs = [r for r in cited_law_refs if _CHUONG_REF_RE.fullmatch(r)]

    if len(doc_refs) == 1 and dieu_refs:
        return [f"{doc_refs[0]}::{d}" for d in dieu_refs]
    if len(doc_refs) > 1:
        return list(doc_refs)
    if dieu_refs:
        return dieu_refs
    if len(doc_refs) == 1 and chuong_refs:
        return [f"{doc_refs[0]}::{c}" for c in chuong_refs]
    return chuong_refs or doc_refs or list(cited_law_refs)


def vlsp_samples_to_retrieval_cases(
    samples: Sequence[VLSP2025QASample],
    *,
    max_cases: int | None = None,
) -> list[Combo1RetrievalBenchmarkCase]:
    """Chuyển mẫu VLSP QA có tham chiếu pháp lý thành ca đánh giá Retrieval M3.

    Khi mẫu vừa nêu số hiệu văn bản vừa nêu `Điều`, ghép thành nhãn tổ hợp `DocIdentity::Điều X`
    để bắt buộc truy hồi đúng cả văn bản luật lẫn điều khoản (tránh false positive chéo luật).
    """
    cases: list[Combo1RetrievalBenchmarkCase] = []
    for s in samples:
        if not s.cited_law_refs:
            continue
        targets = _build_vlsp_composite_targets(s.cited_law_refs)
        cases.append(
            Combo1RetrievalBenchmarkCase(
                query_id=s.sample_id,
                question=s.question,
                relevant_targets=targets,
            )
        )
        if max_cases is not None and len(cases) >= max_cases:
            break
    return cases


def vlsp_samples_to_rag_eval_cases(
    samples: Sequence[VLSP2025QASample],
    *,
    max_cases: int | None = None,
) -> list[Combo1RAGEvalCase]:
    """Chuyển mẫu VLSP QA held-out thành ca đánh giá RAGAS & Error Analysis (Milestone 4)."""
    cases: list[Combo1RAGEvalCase] = []
    for s in samples:
        cases.append(
            Combo1RAGEvalCase(
                sample_id=s.sample_id,
                question=s.question,
                reference_answer=s.answer,
                expected_targets=_build_vlsp_composite_targets(s.cited_law_refs),
                is_unanswerable=False,
            )
        )
        if max_cases is not None and len(cases) >= max_cases:
            break
    return cases


# ---------------------------------------------------------------------------
# 4. Milestone 3–5: Adapter công khai `NamSyntax/Vietnamese-Legal-QA-RAG`
# ---------------------------------------------------------------------------


def parse_namsyntax_rag_row(
    row: Mapping[str, Any],
    *,
    index: int = 0,
) -> LegalRAGBenchmarkSample | None:
    """Chuyển 1 dòng `NamSyntax/Vietnamese-Legal-QA-RAG` thành `LegalRAGBenchmarkSample` NFC."""
    question = normalize_nfc(str(row.get("question") or "")).strip()
    if not question:
        return None

    raw_ctx = row.get("ground_truth_context") or row.get("ground_truth_contexts") or []
    if isinstance(raw_ctx, str):
        contexts = [normalize_nfc(raw_ctx).strip()] if raw_ctx.strip() else []
    elif isinstance(raw_ctx, Sequence):
        contexts = [normalize_nfc(str(c)).strip() for c in raw_ctx if str(c).strip()]
    else:
        contexts = []

    answer = normalize_nfc(str(row.get("ground_truth_answer") or "")).strip()
    raw_type = normalize_nfc(str(row.get("question_type") or "factoid")).strip().lower()
    if raw_type not in {"factoid", "multi-hop", "unanswerable"}:
        raw_type = "unanswerable" if "không đề cập" in answer.lower() else "factoid"

    is_unanswerable = raw_type == "unanswerable" or answer.lower() in {
        "tài liệu không đề cập",
        "không đề cập",
        "không có thông tin",
    }
    raw_id = str(row.get("sample_id") or row.get("id") or f"legal_rag_{index:04d}")
    return LegalRAGBenchmarkSample(
        sample_id=raw_id,
        question=question,
        ground_truth_contexts=contexts,
        ground_truth_answer="" if is_unanswerable else answer,
        question_type=raw_type,  # type: ignore[arg-type]
        is_unanswerable=is_unanswerable,
    )


def load_legal_rag_benchmark(
    cfg: AppConfig,
    *,
    max_samples: int | None = None,
    repo_id: str | None = None,
) -> list[LegalRAGBenchmarkSample]:
    """Tải bộ benchmark RAG 3 nhánh (`factoid` / `multi-hop` / `unanswerable`) công khai."""
    bench_cfg = cfg.base.datasets.rag_benchmark
    resolved_repo = repo_id or bench_cfg.hf_repo_id
    limit = bench_cfg.max_samples if max_samples is None else max_samples
    rows = _load_hf_dataset_lazy(
        resolved_repo,
        split=bench_cfg.split,
        cfg=cfg,
        gated=bench_cfg.gated,
        streaming=False,
    )
    samples: list[LegalRAGBenchmarkSample] = []
    for idx, row in enumerate(rows):
        parsed = parse_namsyntax_rag_row(row, index=idx)
        if parsed is None:
            continue
        samples.append(parsed)
        if limit is not None and len(samples) >= limit:
            break
    return samples


def save_legal_rag_benchmark_jsonl(
    samples: Sequence[LegalRAGBenchmarkSample],
    output_path: Path,
) -> Path:
    """Lưu bộ benchmark RAG pháp luật ra JSONL UTF-8 NFC."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.model_dump(mode="json"), ensure_ascii=False) + "\n")
    return output_path


def load_legal_rag_benchmark_jsonl(
    jsonl_path: Path,
    *,
    max_samples: int | None = None,
) -> list[LegalRAGBenchmarkSample]:
    """Đọc lại bộ benchmark RAG pháp luật từ tệp JSONL cục bộ."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp benchmark RAG JSONL: {jsonl_path}")
    samples: list[LegalRAGBenchmarkSample] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            samples.append(LegalRAGBenchmarkSample.model_validate(json.loads(stripped)))
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


def build_namsyntax_corpus_and_cases(
    samples: Sequence[LegalRAGBenchmarkSample],
    *,
    parser: DoclingDocumentParser | None = None,
    repo_id: str | None = None,
) -> tuple[
    list[ParsedDoclingDocument],
    list[Combo1RetrievalBenchmarkCase],
    list[Combo1RAGEvalCase],
]:
    """Khử trùng lặp ngữ cảnh pháp luật thành kho tài liệu và tạo cặp ca đánh giá M3 & M4."""
    ctx_to_doc_id: dict[str, str] = {}
    documents: list[ParsedDoclingDocument] = []

    for sample in samples:
        for ctx_text in sample.ground_truth_contexts:
            clean = normalize_nfc(ctx_text).strip()
            if not clean or clean in ctx_to_doc_id:
                continue
            doc_id = f"legal_rag_ctx_{len(documents) + 1:04d}"
            ctx_to_doc_id[clean] = doc_id
            title = f"Ngữ cảnh pháp luật #{len(documents) + 1:04d}"
            md_text = normalize_nfc(f"# {title}\n\n{clean}")
            source_uri = f"hf://{repo_id}/{doc_id}" if repo_id else f"rag_bench://{doc_id}"
            if parser is not None:
                parsed = parser.parse_markdown_text(
                    md_text, doc_id=doc_id, title=title, source_path=source_uri
                )
            else:
                parsed = DoclingDocumentParser._assemble_document(
                    doc_id=doc_id,
                    raw_pages=[(1, md_text)],
                    source_path=source_uri,
                    parser_backend="markdown_native",
                    title_override=title,
                )
            documents.append(parsed)

    retrieval_cases: list[Combo1RetrievalBenchmarkCase] = []
    rag_cases: list[Combo1RAGEvalCase] = []
    for sample in samples:
        target_ids = [ctx_to_doc_id[c] for c in sample.ground_truth_contexts if c in ctx_to_doc_id]
        if not sample.is_unanswerable and target_ids:
            retrieval_cases.append(
                Combo1RetrievalBenchmarkCase(
                    query_id=sample.sample_id,
                    question=sample.question,
                    relevant_targets=target_ids,
                )
            )
        rag_cases.append(
            Combo1RAGEvalCase(
                sample_id=sample.sample_id,
                question=sample.question,
                reference_answer=sample.ground_truth_answer,
                expected_targets=[] if sample.is_unanswerable else target_ids,
                is_unanswerable=sample.is_unanswerable,
                question_type=sample.question_type,
            )
        )

    return documents, retrieval_cases, rag_cases

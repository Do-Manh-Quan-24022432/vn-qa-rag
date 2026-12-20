"""Prompt Builder Combo 1: ép bám ngữ cảnh, gắn trích dẫn [1][2] và từ chối khi thiếu dữ liệu."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from src.config import GeneratorConfig
from src.generation.llm_client import ChatMessage
from src.ingestion.text_norm import normalize_nfc
from src.retrieval.hybrid_retriever import ExpandedParentResult


class NumberedSourceContext(BaseModel):
    """Ngữ cảnh Parent Chunk đã đánh số `[1]`, `[2]` kèm đủ metadata Combo 1."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=1)
    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    hierarchy_path: str = ""
    page_no: int = Field(default=1, ge=1)
    has_table: bool = False
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    text: str = Field(min_length=1)


class BuiltPrompt(BaseModel):
    """Bộ prompt hoàn chỉnh sẵn sàng gửi cho `AsyncLLMClientProtocol` và lưu log hồi quy."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)
    full_prompt: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=2)
    sources: list[NumberedSourceContext] = Field(default_factory=list)


def render_system_prompt(generator_cfg: GeneratorConfig) -> str:
    """Dựng system prompt hoàn toàn từ template trong `configs/generation.yaml` (không hardcode)."""
    citation_clause = (
        generator_cfg.citation_instruction
        if generator_cfg.require_inline_citations
        else generator_cfg.no_citation_instruction
    )
    rendered = generator_cfg.system_prompt_template.format(
        citation_clause=normalize_nfc(citation_clause),
        abstention_message=normalize_nfc(generator_cfg.abstention_message),
    )
    return normalize_nfc(rendered)


def build_combo1_prompt(
    question: str,
    parents: Sequence[ExpandedParentResult],
    generator_cfg: GeneratorConfig,
) -> BuiltPrompt:
    """Lắp ráp prompt RAG Combo 1 đánh số `[1]`, `[2]` kèm `page_no`, `hierarchy_path`, bảng."""
    q_nfc = normalize_nfc(question)
    system_prompt = render_system_prompt(generator_cfg)

    sources: list[NumberedSourceContext] = []
    blocks: list[str] = []

    for idx, parent in enumerate(parents, start=1):
        src = NumberedSourceContext(
            index=idx,
            parent_id=parent.parent_id,
            doc_id=parent.doc_id,
            hierarchy_path=normalize_nfc(parent.hierarchy_path),
            page_no=parent.page_no,
            has_table=parent.has_table,
            start_char=parent.start_char,
            end_char=parent.end_char,
            text=normalize_nfc(parent.text),
        )
        sources.append(src)

        meta_parts = [f"[{idx}] Nguồn: {src.doc_id}", f"Trang: {src.page_no}"]
        if src.hierarchy_path:
            meta_parts.append(f"Mục: {src.hierarchy_path}")
        if src.has_table:
            meta_parts.append("Loại: Bảng biểu")
        header = " | ".join(meta_parts)
        blocks.append(f"{header}\n{src.text}")

    context_section = "\n\n".join(blocks) if blocks else "(Không có ngữ cảnh nào được tìm thấy)"
    user_prompt = normalize_nfc(
        generator_cfg.user_prompt_template.format(
            context_section=context_section,
            question=q_nfc,
        )
    )
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_prompt),
    ]
    full_prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}"

    return BuiltPrompt(
        question=q_nfc,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        full_prompt=full_prompt,
        messages=messages,
        sources=sources,
    )

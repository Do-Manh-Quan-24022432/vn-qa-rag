"""Xây dựng prompt RAG có kiểm chứng gắn trích dẫn [1][2] dùng chung cho suy luận và QLoRA SFT."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.config import GeneratorConfig
from src.ingestion.text_utils import normalize_nfc
from src.retrieval.hybrid import RetrievedParent


class ContextItem(BaseModel):
    """Một đoạn ngữ cảnh nguồn đã đánh số [1], [2], ... đưa vào prompt."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=1)
    parent_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    section_path: str = ""
    is_table: bool = False
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str = Field(min_length=1)


class PromptBundle(BaseModel):
    """Bộ prompt đầy đủ gồm system/user prompt và danh sách ngữ cảnh có tọa độ nguồn."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)
    full_prompt: str = Field(min_length=1)
    contexts: list[ContextItem] = Field(default_factory=list)

    def to_chat_messages(self) -> list[dict[str, str]]:
        """Chuyển sang định dạng chat messages chuẩn OpenAI / HuggingFace."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_prompt},
        ]


def build_system_prompt(generator_cfg: GeneratorConfig) -> str:
    """Tạo system prompt hoàn toàn từ template trong `configs/generation.yaml`."""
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


def build_verifiable_rag_prompt(
    question: str,
    parents: Sequence[RetrievedParent],
    generator_cfg: GeneratorConfig,
) -> PromptBundle:
    """Lắp ráp prompt RAG từ `configs/generation.yaml` kèm ngữ cảnh đánh số [1], [2], ..."""
    q_nfc = normalize_nfc(question)
    system_prompt = build_system_prompt(generator_cfg)

    contexts: list[ContextItem] = []
    formatted_blocks: list[str] = []
    for idx, parent in enumerate(parents, start=1):
        item = ContextItem(
            index=idx,
            parent_id=parent.parent_id,
            doc_id=parent.doc_id,
            section_path=normalize_nfc(parent.metadata.section_path),
            is_table=parent.metadata.is_table,
            char_start=parent.char_start,
            char_end=parent.char_end,
            text=normalize_nfc(parent.text),
        )
        contexts.append(item)
        header_parts = [f"[{idx}] Nguồn: {item.doc_id}"]
        if item.section_path:
            header_parts.append(f"Mục: {item.section_path}")
        if item.is_table:
            header_parts.append("Loại: Bảng biểu")
        header = " | ".join(header_parts)
        formatted_blocks.append(f"{header}\n{item.text}")

    context_section = (
        "\n\n".join(formatted_blocks)
        if formatted_blocks
        else "(Không có ngữ cảnh nào được tìm thấy)"
    )
    user_prompt = normalize_nfc(
        generator_cfg.user_prompt_template.format(
            context_section=context_section,
            question=q_nfc,
        )
    )
    full_prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}"

    return PromptBundle(
        question=q_nfc,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        full_prompt=full_prompt,
        contexts=contexts,
    )


def format_qlora_sft_example(
    question: str,
    parents: Sequence[RetrievedParent],
    target_answer: str,
    generator_cfg: GeneratorConfig,
) -> dict[str, Any]:
    """Định dạng mẫu huấn luyện QLoRA SFT đồng nhất 100% với prompt suy luận."""
    bundle = build_verifiable_rag_prompt(question, parents, generator_cfg)
    messages = [
        *bundle.to_chat_messages(),
        {"role": "assistant", "content": normalize_nfc(target_answer)},
    ]
    return {
        "messages": messages,
        "question": bundle.question,
        "num_contexts": len(bundle.contexts),
    }

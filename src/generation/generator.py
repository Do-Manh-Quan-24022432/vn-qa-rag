"""Verifiable RAG Generator gắn trích dẫn [1][2], hỗ trợ streaming và nhiều backend LLM."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator, Sequence
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.config import AppConfig, GeneratorConfig, QLoRAConfig
from src.generation.citation_verifier import (
    CitationVerificationResult,
    has_money_context,
    has_numeric_fact,
    is_money_query,
    is_strict_quantity_query,
    verify_citations,
)
from src.generation.prompting import PromptBundle, build_verifiable_rag_prompt
from src.ingestion.text_utils import (
    WhitespaceWordSegmenter,
    WordSegmenter,
    create_word_segmenter,
    normalize_nfc,
    tokenize_for_bm25,
)
from src.retrieval.hybrid import RetrievedParent

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_VI_STOPWORDS = frozenset(
    {
        "là",
        "bao",
        "nhiêu",
        "bao_nhiêu",
        "gì",
        "nào",
        "có",
        "được",
        "không",
        "và",
        "của",
        "cho",
        "theo",
        "với",
        "khi",
        "tại",
        "trong",
        "ở",
        "để",
        "những",
        "các",
        "một",
        "hay",
        "hoặc",
        "về",
        "từ",
        "đến",
        "như",
        "thế_nào",
        "lâu",
        "bao_lâu",
        "giữa",
        "so_sánh",
        "tổng_hợp",
        "tóm_tắt",
        "liệt_kê",
        "phân_biệt",
    }
)


class GenerationOutput(BaseModel):
    """Đầu ra đầy đủ của tầng Verifiable RAG Generation."""

    model_config = ConfigDict(extra="forbid")

    raw_answer: str
    answer: str
    prompt: PromptBundle
    verification: CitationVerificationResult
    inference_ms: float = Field(default=0.0, ge=0.0)


@runtime_checkable
class LLMBackendProtocol(Protocol):
    """Giao diện chuẩn cho backend LLM (OpenAI-compatible, Ollama, HF local hoặc offline)."""

    def generate(self, prompt: PromptBundle, generator_cfg: GeneratorConfig) -> str:
        """Sinh toàn bộ câu trả lời cho một PromptBundle."""
        ...

    def stream_generate(
        self,
        prompt: PromptBundle,
        generator_cfg: GeneratorConfig,
    ) -> Iterator[str]:
        """Sinh câu trả lời theo luồng từng đoạn chữ (phục vụ SSE Streaming ở Milestone 5)."""
        ...


class OpenAICompatibleLLMBackend:
    """Backend gọi API chuẩn OpenAI `/chat/completions` (Ollama, vLLM Colab, Gemini, OpenAI)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self._client = http_client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(
        self,
        prompt: PromptBundle,
        generator_cfg: GeneratorConfig,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": generator_cfg.model_name,
            "messages": prompt.to_chat_messages(),
            "temperature": generator_cfg.temperature,
            "top_p": generator_cfg.top_p,
            "max_tokens": generator_cfg.max_new_tokens,
            "stream": stream,
        }

    def generate(self, prompt: PromptBundle, generator_cfg: GeneratorConfig) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = self._payload(prompt, generator_cfg, stream=False)

        if self._client is not None:
            resp = self._client.post(
                url,
                headers=self._headers(),
                json=payload,
                timeout=generator_cfg.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
        else:
            with httpx.Client(timeout=generator_cfg.timeout_seconds) as client:
                resp = client.post(url, headers=self._headers(), json=payload)
                resp.raise_for_status()
                data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("Phản hồi LLM không chứa trường 'choices'.")
        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        msg = first_choice.get("message")
        content = msg.get("content") if isinstance(msg, dict) else ""
        return normalize_nfc(str(content or "").strip())

    def stream_generate(
        self,
        prompt: PromptBundle,
        generator_cfg: GeneratorConfig,
    ) -> Iterator[str]:
        url = f"{self.base_url}/chat/completions"
        payload = self._payload(prompt, generator_cfg, stream=True)

        def _parse_stream(client: httpx.Client) -> Iterator[str]:
            with client.stream(
                "POST",
                url,
                headers=self._headers(),
                json=payload,
                timeout=generator_cfg.timeout_seconds,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    stripped = line.strip()
                    if not stripped.startswith("data:"):
                        continue
                    raw_data = stripped[5:].strip()
                    if not raw_data or raw_data == "[DONE]":
                        if raw_data == "[DONE]":
                            break
                        continue
                    try:
                        chunk = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    choices = chunk.get("choices") or []
                    if not choices or not isinstance(choices[0], dict):
                        continue
                    delta = choices[0].get("delta")
                    piece = delta.get("content") if isinstance(delta, dict) else None
                    if piece:
                        yield normalize_nfc(str(piece))

        if self._client is not None:
            yield from _parse_stream(self._client)
        else:
            with httpx.Client(timeout=generator_cfg.timeout_seconds) as client:
                yield from _parse_stream(client)


class HFLocalLLMBackend:
    """Backend chạy LLM cục bộ hoặc Google Colab GPU (hỗ trợ nạp kèm LoRA adapter từ QLoRA)."""

    def __init__(
        self,
        *,
        qlora_cfg: QLoRAConfig,
        model_name: str | None = None,
        adapter_path: str | None = None,
    ) -> None:
        self.qlora_cfg = qlora_cfg
        self.model_name = model_name or qlora_cfg.base_model
        self.adapter_path = adapter_path
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    def _load(self) -> tuple[Any, Any]:
        if self._model is None or self._tokenizer is None:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "Gói ML nặng (`torch`, `transformers`) chưa được cài đặt cho HFLocalLLMBackend."
                    " Hãy chạy trên Google Colab hoặc dùng OpenAICompatibleLLMBackend."
                ) from exc

            tok = AutoTokenizer.from_pretrained(self.model_name)
            kwargs: dict[str, Any] = {"device_map": "auto"}
            if self.qlora_cfg.load_in_4bit and torch.cuda.is_available():
                from transformers import BitsAndBytesConfig

                compute_dtype = (
                    torch.bfloat16
                    if self.qlora_cfg.bnb_4bit_compute_dtype == "bfloat16"
                    else torch.float16
                )
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=self.qlora_cfg.load_in_4bit,
                    bnb_4bit_quant_type=self.qlora_cfg.bnb_4bit_quant_type,
                    bnb_4bit_use_double_quant=self.qlora_cfg.bnb_4bit_use_double_quant,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
            if self.adapter_path:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, self.adapter_path)
            model.eval()
            self._model = model
            self._tokenizer = tok
        return self._model, self._tokenizer

    def generate(self, prompt: PromptBundle, generator_cfg: GeneratorConfig) -> str:
        import torch

        model, tok = self._load()
        messages = prompt.to_chat_messages()
        if hasattr(tok, "apply_chat_template"):
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            rendered = prompt.full_prompt
        inputs = tok(rendered, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=generator_cfg.max_new_tokens,
                do_sample=generator_cfg.temperature > 0.0,
                temperature=max(generator_cfg.temperature, 1e-5),
                top_p=generator_cfg.top_p,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
        return normalize_nfc(tok.decode(new_tokens, skip_special_tokens=True).strip())

    def stream_generate(
        self,
        prompt: PromptBundle,
        generator_cfg: GeneratorConfig,
    ) -> Iterator[str]:
        yield self.generate(prompt, generator_cfg)


class GroundedExtractiveSynthesisBackend:
    """Backend tổng hợp có căn cứ chạy offline trên CPU cho End-to-End Smoke Test `data/tiny/`."""

    def __init__(
        self,
        segmenter: WordSegmenter | None = None,
        *,
        min_query_coverage: float = 0.45,
        max_sentences: int = 3,
    ) -> None:
        self.segmenter = segmenter or WhitespaceWordSegmenter()
        self.min_query_coverage = min_query_coverage
        self.max_sentences = max_sentences

    def _content_tokens(self, text: str) -> list[str]:
        tokens = tokenize_for_bm25(text, self.segmenter, lowercase=True, strip_punctuation=True)
        return [t for t in tokens if t not in _VI_STOPWORDS and (len(t) >= 2 or t.isdigit())]

    def _extract_candidate_units(self, text: str) -> list[str]:
        lines = text.splitlines()
        units: list[str] = []
        idx = 0
        while idx < len(lines):
            line = lines[idx].strip()
            if not line or line.startswith("#"):
                idx += 1
                continue
            # Bỏ qua dòng phân cách bảng Markdown thuần túy
            if line.startswith("|") and set(line.replace(" ", "")) <= {"|", ":", "-"}:
                idx += 1
                continue
            # Bỏ qua dòng tiêu đề cột bảng (dòng liền trước dòng phân cách |---|)
            if (
                line.startswith("|")
                and idx + 1 < len(lines)
                and lines[idx + 1].strip().startswith("|")
                and set(lines[idx + 1].strip().replace(" ", "")) <= {"|", ":", "-"}
            ):
                idx += 2
                continue
            # Dòng dữ liệu bảng giữ nguyên làm 1 đơn vị ngữ nghĩa hoàn chỉnh (bỏ hàng ô trống)
            if line.startswith("|") and line.endswith("|"):
                if any(ch.isalnum() for ch in line):
                    units.append(line)
                idx += 1
                continue
            # Bỏ qua dòng chú thích bảng đơn lẻ (**Bảng 1: ...**)
            if line.startswith("**Bảng") and line.endswith("**"):
                idx += 1
                continue
            for raw_part in _SENTENCE_SPLIT_RE.split(line):
                cleaned = raw_part.strip()
                if cleaned:
                    units.append(cleaned)
            idx += 1
        return units

    def generate(self, prompt: PromptBundle, generator_cfg: GeneratorConfig) -> str:
        if not prompt.contexts:
            return normalize_nfc(generator_cfg.abstention_message)

        q_tokens = set(self._content_tokens(prompt.question))
        if not q_tokens:
            return normalize_nfc(generator_cfg.abstention_message)

        asks_money = is_money_query(prompt.question)
        asks_strict_qty = is_strict_quantity_query(prompt.question)

        scored_units: list[tuple[float, int, str, set[str]]] = []
        for ctx in prompt.contexts:
            for unit in self._extract_candidate_units(ctx.text):
                if asks_money and not has_money_context(unit):
                    continue
                if (
                    asks_strict_qty
                    and not has_numeric_fact(unit)
                    and not (asks_money and "miễn phí" in unit.lower())
                ):
                    continue
                u_tokens = set(self._content_tokens(unit))
                if not u_tokens:
                    continue
                overlap = q_tokens & u_tokens
                if not overlap:
                    continue
                coverage = len(overlap) / len(q_tokens)
                scored_units.append((coverage, ctx.index, unit, overlap))

        if not scored_units:
            return normalize_nfc(generator_cfg.abstention_message)

        # Chọn tham lam theo mức tăng độ phủ từ khóa mới (tối ưu cho câu hỏi so sánh nhiều dòng)
        selected: list[tuple[int, str]] = []
        covered_tokens: set[str] = set()
        remaining = list(scored_units)

        while remaining and len(selected) < self.max_sentences:
            remaining.sort(
                key=lambda item: (
                    -len(item[3] - covered_tokens),
                    -item[0],
                    item[1],
                    len(item[2]),
                )
            )
            _cov, ctx_idx, unit, overlap = remaining.pop(0)
            new_hits = len(overlap - covered_tokens)
            if selected and new_hits == 0:
                break
            selected.append((ctx_idx, unit))
            covered_tokens |= overlap
            if len(covered_tokens) == len(q_tokens):
                break

        total_coverage = len(covered_tokens) / len(q_tokens)
        if total_coverage < self.min_query_coverage:
            return normalize_nfc(generator_cfg.abstention_message)

        rendered_parts: list[str] = []
        for ctx_idx, unit in selected:
            trimmed = unit.rstrip(". ")
            if generator_cfg.require_inline_citations:
                rendered_parts.append(f"{trimmed} [{ctx_idx}].")
            else:
                rendered_parts.append(f"{trimmed}.")
        return normalize_nfc(" ".join(rendered_parts))

    def stream_generate(
        self,
        prompt: PromptBundle,
        generator_cfg: GeneratorConfig,
    ) -> Iterator[str]:
        full = self.generate(prompt, generator_cfg)
        words = full.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")


class VerifiableRAGGenerator:
    """Bộ sinh câu trả lời RAG có kiểm chứng trích dẫn và tùy chọn từ chối khi thiếu căn cứ."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        backend: LLMBackendProtocol | None = None,
        segmenter: WordSegmenter | None = None,
        enforce_abstention_on_failure: bool = False,
    ) -> None:
        self.cfg = cfg
        self.generator_cfg = cfg.generation.generator
        self.segmenter = segmenter or create_word_segmenter(
            cfg.base.nlp, project_root=cfg.project_root
        )
        self.backend: LLMBackendProtocol = backend or GroundedExtractiveSynthesisBackend(
            segmenter=self.segmenter,
            min_query_coverage=self.generator_cfg.offline_min_query_coverage,
            max_sentences=self.generator_cfg.offline_max_sentences,
        )
        self.enforce_abstention_on_failure = enforce_abstention_on_failure

    def generate(
        self,
        question: str,
        parents: Sequence[RetrievedParent],
    ) -> GenerationOutput:
        """Lắp prompt -> sinh câu trả lời -> kiểm chứng trích dẫn `[1][2]` và trả kết quả."""
        prompt = build_verifiable_rag_prompt(question, parents, self.generator_cfg)
        t0 = time.perf_counter()
        raw_answer = self.backend.generate(prompt, self.generator_cfg)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        verification = verify_citations(
            raw_answer,
            parents,
            self.generator_cfg,
            segmenter=self.segmenter,
            enforce_abstention_on_failure=self.enforce_abstention_on_failure,
        )
        return GenerationOutput(
            raw_answer=raw_answer,
            answer=verification.final_answer,
            prompt=prompt,
            verification=verification,
            inference_ms=round(inference_ms, 3),
        )

    def stream_generate_with_verification(
        self,
        question: str,
        parents: Sequence[RetrievedParent],
    ) -> tuple[PromptBundle, Iterator[str]]:
        """Trả về PromptBundle và luồng token để FastAPI SSE truyền trực tiếp về giao diện."""
        prompt = build_verifiable_rag_prompt(question, parents, self.generator_cfg)
        return prompt, self.backend.stream_generate(prompt, self.generator_cfg)

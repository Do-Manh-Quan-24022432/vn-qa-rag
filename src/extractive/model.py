"""Bộ bọc mô hình Extractive QA (PhoBERT-v2 / XLM-R cho Colab và backend nhẹ cho test)."""

from __future__ import annotations

import random
import re
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from src.config import AppConfig
from src.extractive.dataset import (
    ExtractiveFeature,
    reconstruct_bpe_word_offsets,
)
from src.extractive.predictor import FeatureLogits
from src.ingestion.text_utils import normalize_nfc

_WORD_SPAN_RE = re.compile(r"\S+")


def set_global_seed(seed: int) -> None:
    """Cố định seed tái lập cho Python, NumPy và PyTorch (nếu có)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


@runtime_checkable
class TrainableExtractiveModelProtocol(Protocol):
    """Giao diện chung cho mô hình Extractive QA để tách biệt test offline với Colab GPU."""

    def train_step(self, batch: Sequence[ExtractiveFeature], learning_rate: float) -> float:
        """Chạy 1 bước tối ưu trên batch và trả về giá trị cross-entropy loss trung bình."""
        ...

    def predict_logits(self, features: Sequence[ExtractiveFeature]) -> list[FeatureLogits]:
        """Suy luận trả về `(start_logits, end_logits)` cho từng cửa sổ `ExtractiveFeature`."""
        ...

    def save(self, output_dir: Path) -> Path:
        """Lưu trọng số mô hình ra thư mục đích."""
        ...


class HFTokenizerAdapter:
    """Adapter thống nhất cho cả Fast Tokenizer (XLM-R) và Slow BPE Tokenizer (PhoBERT-v2)."""

    def __init__(self, hf_tokenizer: Any) -> None:
        self._tok = hf_tokenizer
        cls_id = getattr(hf_tokenizer, "cls_token_id", None)
        if cls_id is None:
            cls_id = getattr(hf_tokenizer, "bos_token_id", 0)
        sep_id = getattr(hf_tokenizer, "sep_token_id", None)
        if sep_id is None:
            sep_id = getattr(hf_tokenizer, "eos_token_id", 2)
        pad_id = getattr(hf_tokenizer, "pad_token_id", 1)

        self._cls_id = int(cls_id)
        self._sep_id = int(sep_id)
        self._pad_id = int(pad_id if pad_id is not None else 0)

        # Kiểm tra số token ngăn cách chuẩn của kiến trúc (RoBERTa/PhoBERT/XLM-R dùng 2 token sep)
        pair_ids = hf_tokenizer.build_inputs_with_special_tokens([10], [11])
        pos_q = pair_ids.index(10)
        pos_c = pair_ids.index(11)
        self._num_pair_sep = max(1, pos_c - pos_q - 1)

    @property
    def raw_tokenizer(self) -> Any:
        return self._tok

    @property
    def cls_token_id(self) -> int:
        return self._cls_id

    @property
    def sep_token_id(self) -> int:
        return self._sep_id

    @property
    def pad_token_id(self) -> int:
        return self._pad_id

    @property
    def num_pair_sep_tokens(self) -> int:
        return self._num_pair_sep

    def tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        normalized = normalize_nfc(text)
        if not normalized:
            return [], []

        if getattr(self._tok, "is_fast", False):
            encoded = self._tok(
                normalized,
                add_special_tokens=False,
                return_offsets_mapping=True,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            token_ids = [int(i) for i in encoded["input_ids"]]
            offsets = [(int(s), int(e)) for s, e in encoded["offset_mapping"]]
            return token_ids, offsets

        # Slow tokenizer (điển hình là PhobertTokenizer dùng BPE với hậu tố `@@`)
        token_ids = []
        offsets = []
        for match in _WORD_SPAN_RE.finditer(normalized):
            word = match.group(0)
            pieces: list[str] = self._tok.tokenize(word)
            if not pieces:
                continue
            ids: list[int] = self._tok.convert_tokens_to_ids(pieces)
            word_offsets = reconstruct_bpe_word_offsets(word, match.start(), pieces)
            token_ids.extend(int(i) for i in ids)
            offsets.extend(word_offsets)
        return token_ids, offsets


def _require_ml_stack() -> tuple[Any, Any]:
    """Lazy-import PyTorch và Transformers; báo lỗi rõ ràng nếu chạy trên máy chưa cài [ml]."""
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise RuntimeError(
            "Gói ML nặng (`torch`, `transformers`) chưa được cài đặt trong môi trường này. "
            "Hãy huấn luyện trên Google Colab qua `notebooks/01_train_extractive_colab.ipynb` "
            "hoặc hỏi xác nhận trước khi cài `uv sync --extra ml`."
        ) from exc
    return torch, transformers


class HFExtractiveModel:
    """Wrapper PyTorch + HuggingFace AutoModelForQuestionAnswering cho Google Colab GPU."""

    def __init__(
        self,
        model: Any,
        tokenizer_adapter: HFTokenizerAdapter,
        *,
        device: str | None = None,
        fp16: bool = True,
        bf16: bool = False,
        eval_batch_size: int = 32,
        max_grad_norm: float = 1.0,
    ) -> None:
        torch, _ = _require_ml_stack()
        self._torch = torch
        self.tokenizer_adapter = tokenizer_adapter
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.use_fp16 = bool(fp16 and self.device.type == "cuda" and not bf16)
        self.use_bf16 = bool(bf16 and self.device.type == "cuda")
        self.eval_batch_size = eval_batch_size
        self.max_grad_norm = max_grad_norm
        self._optimizer: Any | None = None
        self._optimizer_lr: float | None = None
        self._scaler: Any | None = torch.amp.GradScaler("cuda") if self.use_fp16 else None

    def _collate(
        self,
        batch: Sequence[ExtractiveFeature],
        *,
        include_labels: bool,
    ) -> dict[str, Any]:
        torch = self._torch
        pad_id = self.tokenizer_adapter.pad_token_id
        max_len = max(len(f.input_ids) for f in batch)

        input_ids = []
        attention_mask = []
        start_positions = []
        end_positions = []
        for feat in batch:
            pad_len = max_len - len(feat.input_ids)
            input_ids.append(feat.input_ids + [pad_id] * pad_len)
            attention_mask.append(feat.attention_mask + [0] * pad_len)
            if include_labels:
                if feat.start_position is None or feat.end_position is None:
                    raise ValueError(f"Thiếu nhãn huấn luyện cho mẫu '{feat.example_id}'.")
                start_positions.append(feat.start_position)
                end_positions.append(feat.end_position)

        tensors: dict[str, Any] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=self.device),
        }
        if include_labels:
            tensors["start_positions"] = torch.tensor(
                start_positions, dtype=torch.long, device=self.device
            )
            tensors["end_positions"] = torch.tensor(
                end_positions, dtype=torch.long, device=self.device
            )
        return tensors

    def _ensure_optimizer(self, learning_rate: float, weight_decay: float = 0.0) -> Any:
        if self._optimizer is None or self._optimizer_lr != learning_rate:
            self._optimizer = self._torch.optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
            self._optimizer_lr = learning_rate
        return self._optimizer

    def train_step(self, batch: Sequence[ExtractiveFeature], learning_rate: float) -> float:
        torch = self._torch
        self.model.train()
        optimizer = self._ensure_optimizer(learning_rate)
        optimizer.zero_grad(set_to_none=True)

        inputs = self._collate(batch, include_labels=True)
        amp_dtype = (
            torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else torch.float32)
        )
        use_amp = self.use_fp16 or self.use_bf16

        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = self.model(**inputs)
            loss = outputs.loss

        if self._scaler is not None:
            self._scaler.scale(loss).backward()
            self._scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            optimizer.step()

        return float(loss.detach().cpu().item())

    def train_epoch(
        self,
        features: Sequence[ExtractiveFeature],
        *,
        batch_size: int,
        learning_rate: float,
        weight_decay: float,
        gradient_accumulation_steps: int,
        warmup_ratio: float,
        total_epochs: int,
        current_epoch: int,
    ) -> float:
        """Huấn luyện 1 epoch với gradient accumulation, weight decay và linear warmup."""
        torch = self._torch
        self.model.train()
        optimizer = self._ensure_optimizer(learning_rate, weight_decay=weight_decay)

        num_batches = max(1, (len(features) + batch_size - 1) // batch_size)
        steps_per_epoch = max(
            1, (num_batches + gradient_accumulation_steps - 1) // gradient_accumulation_steps
        )
        total_steps = max(1, steps_per_epoch * total_epochs)
        warmup_steps = int(total_steps * warmup_ratio)
        completed_steps = (current_epoch - 1) * steps_per_epoch

        amp_dtype = (
            torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else torch.float32)
        )
        use_amp = self.use_fp16 or self.use_bf16

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step_idx, start in enumerate(range(0, len(features), batch_size), start=1):
            batch = features[start : start + batch_size]
            inputs = self._collate(batch, include_labels=True)

            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = self.model(**inputs)
                raw_loss = outputs.loss
                scaled_loss = raw_loss / gradient_accumulation_steps

            running_loss += float(raw_loss.detach().cpu().item())
            if self._scaler is not None:
                self._scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_boundary = (step_idx % gradient_accumulation_steps == 0) or (step_idx == num_batches)
            if is_boundary:
                completed_steps += 1
                if warmup_steps > 0 and completed_steps <= warmup_steps:
                    lr_scale = completed_steps / warmup_steps
                else:
                    remain = max(1, total_steps - warmup_steps)
                    lr_scale = max(0.0, (total_steps - completed_steps) / remain)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate * lr_scale

                if self._scaler is not None:
                    self._scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self._scaler.step(optimizer)
                    self._scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        return running_loss / num_batches

    def predict_logits(
        self,
        features: Sequence[ExtractiveFeature],
        *,
        batch_size: int | None = None,
    ) -> list[FeatureLogits]:
        torch = self._torch
        self.model.eval()
        effective_bs = batch_size if batch_size is not None else self.eval_batch_size
        results: list[FeatureLogits] = []

        amp_dtype = (
            torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else torch.float32)
        )
        use_amp = self.use_fp16 or self.use_bf16

        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp),
        ):
            for start in range(0, len(features), effective_bs):
                chunk = features[start : start + effective_bs]
                inputs = self._collate(chunk, include_labels=False)
                outputs = self.model(**inputs)
                starts = outputs.start_logits.detach().cpu().tolist()
                ends = outputs.end_logits.detach().cpu().tolist()
                for feat, s_log, e_log in zip(chunk, starts, ends, strict=True):
                    seq_len = len(feat.input_ids)
                    results.append(
                        FeatureLogits(
                            start_logits=s_log[:seq_len],
                            end_logits=e_log[:seq_len],
                        )
                    )
        return results

    def save(self, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer_adapter.raw_tokenizer.save_pretrained(output_dir)
        return output_dir


def load_hf_extractive_model_and_tokenizer(
    cfg: AppConfig,
    *,
    model_path_or_id: str | None = None,
    device: str | None = None,
) -> tuple[HFExtractiveModel, HFTokenizerAdapter]:
    """Nạp PhoBERT-v2 / XLM-R từ Hugging Face hoặc checkpoint cục bộ (chỉ gọi khi có [ml])."""
    _, transformers = _require_ml_stack()
    set_global_seed(cfg.base.project.seed)

    source = model_path_or_id or cfg.extractive.model.backbone
    token = cfg.env.hf_token.get_secret_value() if cfg.env.hf_token else None

    hf_tokenizer = transformers.AutoTokenizer.from_pretrained(source, token=token)
    hf_model = transformers.AutoModelForQuestionAnswering.from_pretrained(source, token=token)

    # Kiểm tra fail-fast giới hạn vị trí tối đa của kiến trúc (ví dụ PhoBERT-v2 tối đa 256 token)
    max_pos = getattr(hf_model.config, "max_position_embeddings", None)
    pad_id = getattr(hf_model.config, "pad_token_id", None)
    if isinstance(max_pos, int) and max_pos > 0:
        # RoBERTa/PhoBERT dịch chỉ số vị trí bắt đầu từ pad_token_id + 1 (thường giảm 2 vị trí)
        effective_limit = (
            max_pos - (pad_id + 1) if isinstance(pad_id, int) and pad_id > 0 else max_pos
        )
        if cfg.extractive.model.max_length > effective_limit:
            raise ValueError(
                f"configs/extractive.yaml đặt max_length={cfg.extractive.model.max_length}, "
                f"vượt quá giới hạn tối đa {effective_limit} token của mô hình '{source}'."
            )

    adapter = HFTokenizerAdapter(hf_tokenizer)
    wrapper = HFExtractiveModel(
        hf_model,
        adapter,
        device=device,
        fp16=cfg.extractive.training.fp16,
        bf16=cfg.extractive.training.bf16,
        eval_batch_size=cfg.extractive.training.per_device_eval_batch_size,
        max_grad_norm=cfg.extractive.training.max_grad_norm,
    )
    return wrapper, adapter


class NumpyLinearSpanModel:
    """Mô hình tuyến tính thuần NumPy siêu nhẹ dùng kiểm chứng Overfit-1-Batch offline trên CPU.

    Biểu diễn mỗi vị trí token bằng tổng vector đặc trưng ngữ cảnh cục bộ `(question_hash, token_id,
    position)` và tối ưu bằng cross-entropy gradient descent thực sự (không dùng torch).
    """

    def __init__(self, *, feature_buckets: int = 1024, seed: int = 42) -> None:
        self.feature_buckets = feature_buckets
        rng = np.random.default_rng(seed)
        self.w_start = rng.normal(0.0, 0.01, size=(feature_buckets,)).astype(np.float64)
        self.w_end = rng.normal(0.0, 0.01, size=(feature_buckets,)).astype(np.float64)

    def _featurize(self, feat: ExtractiveFeature) -> np.ndarray:
        seq_len = len(feat.input_ids)
        mat = np.zeros((seq_len, self.feature_buckets), dtype=np.float64)
        q_sig = zlib.crc32(feat.example_id.encode("utf-8")) % self.feature_buckets
        for pos, tok_id in enumerate(feat.input_ids):
            b1 = (q_sig * 31 + pos * 17 + tok_id * 13) % self.feature_buckets
            b2 = (q_sig * 7 + pos * 53 + tok_id * 3) % self.feature_buckets
            b3 = (pos * 97 + tok_id * 29 + feat.feature_index * 11) % self.feature_buckets
            mat[pos, b1] += 1.0
            mat[pos, b2] += 1.0
            mat[pos, b3] += 1.0
        return mat

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exps = np.exp(shifted)
        return exps / np.sum(exps)

    def train_step(self, batch: Sequence[ExtractiveFeature], learning_rate: float) -> float:
        if not batch:
            raise ValueError("Batch huấn luyện không được rỗng.")

        grad_start = np.zeros_like(self.w_start)
        grad_end = np.zeros_like(self.w_end)
        total_loss = 0.0

        for feat in batch:
            if feat.start_position is None or feat.end_position is None:
                raise ValueError(f"Thiếu nhãn cho mẫu '{feat.example_id}'.")
            x = self._featurize(feat)
            s_logits = x @ self.w_start
            e_logits = x @ self.w_end

            s_probs = self._softmax(s_logits)
            e_probs = self._softmax(e_logits)

            s_target = feat.start_position
            e_target = feat.end_position
            loss_s = -float(np.log(max(s_probs[s_target], 1e-12)))
            loss_e = -float(np.log(max(e_probs[e_target], 1e-12)))
            total_loss += 0.5 * (loss_s + loss_e)

            s_probs[s_target] -= 1.0
            e_probs[e_target] -= 1.0
            grad_start += 0.5 * (x.T @ s_probs)
            grad_end += 0.5 * (x.T @ e_probs)

        scale = 1.0 / len(batch)
        self.w_start -= learning_rate * grad_start * scale
        self.w_end -= learning_rate * grad_end * scale
        return total_loss * scale

    def predict_logits(self, features: Sequence[ExtractiveFeature]) -> list[FeatureLogits]:
        outputs: list[FeatureLogits] = []
        for feat in features:
            x = self._featurize(feat)
            outputs.append(
                FeatureLogits(
                    start_logits=(x @ self.w_start).tolist(),
                    end_logits=(x @ self.w_end).tolist(),
                )
            )
        return outputs

    def save(self, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "numpy_span_head.npz"
        np.savez(out_path, w_start=self.w_start, w_end=self.w_end)
        return out_path

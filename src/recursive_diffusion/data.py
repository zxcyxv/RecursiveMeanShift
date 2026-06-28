from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor

from recursive_diffusion.config import DataConfig, ModelConfig, TrainConfig


class ByteTokenizer:
    n_vocab = 257
    eot_token = 256

    def encode_ordinary(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


class HFTokenizer:
    def __init__(self, name: str) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_pretrained(name)
        self.n_vocab = self.tokenizer.get_vocab_size(with_added_tokens=True)
        end_token_id = self.tokenizer.token_to_id("<|endoftext|>")
        self.eot_token = self.n_vocab - 1 if end_token_id is None else end_token_id

    def encode_ordinary(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids


class TextTokenizer(Protocol):
    @property
    def n_vocab(self) -> int: ...

    @property
    def eot_token(self) -> int: ...

    def encode_ordinary(self, text: str) -> list[int]: ...


def random_lm_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> Tensor:
    return torch.randint(0, vocab_size, (batch_size, seq_len), device=device)


def copy_task_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> Tensor:
    if seq_len < 4:
        raise ValueError("copy task requires seq_len >= 4")
    half = seq_len // 2
    pattern = torch.randint(1, vocab_size, (batch_size, half), device=device)
    remainder = seq_len - 2 * half
    if remainder:
        tail = torch.randint(1, vocab_size, (batch_size, remainder), device=device)
        return torch.cat([pattern, pattern, tail], dim=1)
    return torch.cat([pattern, pattern], dim=1)


def associative_recall_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> Tensor:
    if vocab_size < 32:
        raise ValueError("associative recall requires vocab_size >= 32")
    if seq_len < 12:
        raise ValueError("associative recall requires seq_len >= 12")

    # Layout: k1 v1 k2 v2 ... query_key answer_value filler...
    n_pairs = max(2, min((seq_len - 2) // 2, 8))
    keys = torch.randint(1, vocab_size // 2, (batch_size, n_pairs), device=device)
    values = torch.randint(
        vocab_size // 2, vocab_size, (batch_size, n_pairs), device=device
    )
    query_idx = torch.randint(0, n_pairs, (batch_size,), device=device)

    sequence = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
    sequence[:, : 2 * n_pairs : 2] = keys
    sequence[:, 1 : 2 * n_pairs : 2] = values
    sequence[:, 2 * n_pairs] = keys[torch.arange(batch_size, device=device), query_idx]
    sequence[:, 2 * n_pairs + 1] = values[
        torch.arange(batch_size, device=device), query_idx
    ]
    if 2 * n_pairs + 2 < seq_len:
        sequence[:, 2 * n_pairs + 2 :] = torch.randint(
            1,
            vocab_size,
            (batch_size, seq_len - 2 * n_pairs - 2),
            device=device,
        )
    return sequence


def make_batch(
    task: str,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> Tensor:
    if task == "random_lm":
        return random_lm_batch(batch_size, seq_len, vocab_size, device)
    if task == "copy":
        return copy_task_batch(batch_size, seq_len, vocab_size, device)
    if task == "associative_recall":
        return associative_recall_batch(batch_size, seq_len, vocab_size, device)
    raise ValueError(f"unknown task: {task}")


class BatchProvider(Protocol):
    vocab_size: int

    def train_batch(self) -> Tensor: ...

    def val_batch(self) -> Tensor: ...

    def eval_metrics(self, logits: Tensor, batch: Tensor) -> dict[str, float]: ...


@dataclass(slots=True)
class SyntheticBatchProvider:
    data_config: DataConfig
    train_config: TrainConfig
    model_config: ModelConfig
    device: torch.device
    vocab_size: int = field(init=False)
    _train_batch: Tensor | None = field(init=False, default=None)
    _val_batch: Tensor | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.vocab_size = self.model_config.vocab_size
        if self.data_config.fixed_batch:
            self._train_batch = self._make()
            self._val_batch = self._make()

    def train_batch(self) -> Tensor:
        if self._train_batch is not None:
            return self._train_batch
        return self._make()

    def val_batch(self) -> Tensor:
        if self._val_batch is not None:
            return self._val_batch
        return self._make()

    def eval_metrics(self, logits: Tensor, batch: Tensor) -> dict[str, float]:
        return synthetic_eval_metrics(logits, batch, self.data_config.task)

    def _make(self) -> Tensor:
        return make_batch(
            self.data_config.task,
            self.train_config.batch_size,
            self.model_config.context_length,
            self.model_config.vocab_size,
            self.device,
        )


class HFTextBatchProvider:
    def __init__(
        self,
        data_config: DataConfig,
        train_config: TrainConfig,
        model_config: ModelConfig,
        device: torch.device,
    ) -> None:
        self.data_config = data_config
        self.train_config = train_config
        self.model_config = model_config
        self.device = device
        self.vocab_size = model_config.vocab_size
        self.tokenizer: TextTokenizer

        if data_config.tokenizer_name == "byte":
            self.tokenizer = ByteTokenizer()
        elif data_config.tokenizer_name.startswith("hf:"):
            self.tokenizer = HFTokenizer(data_config.tokenizer_name.removeprefix("hf:"))
        else:
            import tiktoken

            self.tokenizer = tiktoken.get_encoding(data_config.tokenizer_name)
        if model_config.vocab_size < self.tokenizer.n_vocab:
            raise ValueError(
                f"model vocab_size={model_config.vocab_size} is smaller than "
                f"tokenizer n_vocab={self.tokenizer.n_vocab}"
            )
        self.train_tokens = self._load_split(
            data_config.train_split,
            data_config.max_train_tokens,
            token_offset=0,
        )
        val_token_offset = data_config.val_token_offset
        if (
            val_token_offset is None
            and data_config.val_split == data_config.train_split
        ):
            val_token_offset = data_config.max_train_tokens
        self.val_tokens = self._load_split(
            data_config.val_split,
            data_config.max_val_tokens,
            token_offset=val_token_offset or 0,
        )
        min_needed = model_config.context_length + 1
        if self.train_tokens.numel() < min_needed:
            raise ValueError("train split does not have enough tokens")
        if self.val_tokens.numel() < min_needed:
            raise ValueError("validation split does not have enough tokens")

    def train_batch(self) -> Tensor:
        return self._sample(self.train_tokens)

    def val_batch(self) -> Tensor:
        return self._sample(self.val_tokens)

    def eval_metrics(self, logits: Tensor, batch: Tensor) -> dict[str, float]:
        return next_token_accuracy_metrics(logits, batch)

    def _load_split(self, split: str, max_tokens: int, *, token_offset: int) -> Tensor:
        cached = self._load_token_cache(split, max_tokens, token_offset)
        if cached is not None:
            return cached

        from datasets import load_dataset  # type: ignore[import-untyped]

        dataset_kwargs = {}
        if self.data_config.dataset_config_name is not None:
            dataset_kwargs["name"] = self.data_config.dataset_config_name
        dataset = load_dataset(
            self.data_config.dataset_name,
            split=split,
            streaming=self.data_config.streaming,
            **dataset_kwargs,
        )

        tokens: list[int] = []
        eot = self.tokenizer.eot_token
        seen_tokens = 0
        for row in dataset:
            text = row[self.data_config.text_column]
            if not isinstance(text, str) or len(text) < self.data_config.min_text_chars:
                continue
            encoded = self.tokenizer.encode_ordinary(text)
            encoded.append(eot)
            if token_offset > seen_tokens:
                remaining_skip = token_offset - seen_tokens
                if remaining_skip >= len(encoded):
                    seen_tokens += len(encoded)
                    continue
                encoded = encoded[remaining_skip:]
                seen_tokens = token_offset
            tokens.extend(encoded)
            seen_tokens += len(encoded)
            if len(tokens) >= max_tokens:
                tokens = tokens[:max_tokens]
                break
        tensor = torch.tensor(tokens, dtype=torch.long)
        self._save_token_cache(split, max_tokens, token_offset, tensor)
        return tensor

    def _token_cache_path(
        self, split: str, max_tokens: int, token_offset: int
    ) -> Path | None:
        if self.data_config.token_cache_dir is None:
            return None
        cache_dir = Path(self.data_config.token_cache_dir)
        cache_key = {
            "dataset_name": self.data_config.dataset_name,
            "dataset_config_name": self.data_config.dataset_config_name,
            "split": split,
            "text_column": self.data_config.text_column,
            "tokenizer_name": self.data_config.tokenizer_name,
            "max_tokens": max_tokens,
            "token_offset": token_offset,
            "min_text_chars": self.data_config.min_text_chars,
        }
        digest = hashlib.sha256(
            json.dumps(cache_key, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        return cache_dir / f"tokens_{digest}.pt"

    def _load_token_cache(
        self,
        split: str,
        max_tokens: int,
        token_offset: int,
    ) -> Tensor | None:
        cache_path = self._token_cache_path(split, max_tokens, token_offset)
        if cache_path is None or not cache_path.exists():
            return None
        return torch.load(cache_path, map_location="cpu")

    def _save_token_cache(
        self,
        split: str,
        max_tokens: int,
        token_offset: int,
        tokens: Tensor,
    ) -> None:
        cache_path = self._token_cache_path(split, max_tokens, token_offset)
        if cache_path is None:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tokens.cpu(), cache_path)

    def _sample(self, tokens: Tensor) -> Tensor:
        max_start = tokens.numel() - self.model_config.context_length
        starts = torch.randint(0, max_start, (self.train_config.batch_size,))
        batch = torch.stack(
            [
                tokens[start : start + self.model_config.context_length]
                for start in starts.tolist()
            ]
        )
        return batch.to(self.device, non_blocking=True)


def build_batch_provider(
    data_config: DataConfig,
    train_config: TrainConfig,
    model_config: ModelConfig,
    device: torch.device,
) -> BatchProvider:
    if data_config.source == "synthetic":
        return SyntheticBatchProvider(data_config, train_config, model_config, device)
    if data_config.source == "hf_text":
        return HFTextBatchProvider(data_config, train_config, model_config, device)
    raise ValueError(f"unknown data source: {data_config.source}")


def next_token_accuracy_metrics(logits: Tensor, batch: Tensor) -> dict[str, float]:
    predictions = logits[:, :-1].argmax(dim=-1)
    targets = batch[:, 1:]
    accuracy = (predictions == targets).float().mean()
    return {"next_token_accuracy": float(accuracy.detach().cpu())}


def synthetic_eval_metrics(
    logits: Tensor, batch: Tensor, task: str
) -> dict[str, float]:
    metrics = next_token_accuracy_metrics(logits, batch)
    predictions = logits[:, :-1].argmax(dim=-1)

    if task == "copy":
        seq_len = batch.size(1)
        half = seq_len // 2
        if half > 0:
            copy_predictions = predictions[:, half - 1 : 2 * half - 1]
            copy_targets = batch[:, half : 2 * half]
            metrics["copy_accuracy"] = float(
                (copy_predictions == copy_targets).float().mean().detach().cpu()
            )

    if task == "associative_recall":
        seq_len = batch.size(1)
        n_pairs = max(2, min((seq_len - 2) // 2, 8))
        answer_pos = 2 * n_pairs + 1
        if answer_pos < seq_len:
            answer_prediction = predictions[:, answer_pos - 1]
            answer_target = batch[:, answer_pos]
            metrics["associative_recall_accuracy"] = float(
                (answer_prediction == answer_target).float().mean().detach().cpu()
            )

    return metrics

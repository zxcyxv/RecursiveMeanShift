from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from recursive_diffusion.attention import build_attention
from recursive_diffusion.config import AttentionVariant, ModelConfig
from recursive_diffusion.utils import causal_mask


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = 4 * config.d_model
        self.net = nn.Sequential(
            nn.Linear(config.d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln_attn = nn.LayerNorm(config.d_model)
        self.attn = build_attention(config)
        self.ln_mlp = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        return_metrics: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor | float | int]]:
        attn_out, metrics = self.attn(
            self.ln_attn(x), attn_mask, return_metrics=return_metrics
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_mlp(x))
        return x, metrics


class TwoAttentionTransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        variant: AttentionVariant = (
            "qk_rms_norm"
            if config.attention_variant == "two_attn_qk_rms_norm"
            else "qk_norm"
        )
        attn_config = replace(config, attention_variant=variant)
        self.ln_attn_1 = nn.LayerNorm(config.d_model)
        self.attn_1 = build_attention(attn_config)
        self.ln_attn_2 = nn.LayerNorm(config.d_model)
        self.attn_2 = build_attention(attn_config)
        self.ln_mlp = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        return_metrics: bool = False,
    ) -> tuple[Tensor, dict[str, dict[str, Tensor | float | int]]]:
        attn_out_1, metrics_1 = self.attn_1(
            self.ln_attn_1(x), attn_mask, return_metrics=return_metrics
        )
        x = x + attn_out_1
        attn_out_2, metrics_2 = self.attn_2(
            self.ln_attn_2(x), attn_mask, return_metrics=return_metrics
        )
        x = x + attn_out_2
        x = x + self.mlp(self.ln_mlp(x))
        metrics: dict[str, dict[str, Tensor | float | int]] = {}
        if return_metrics:
            metrics = {"attn_1": metrics_1, "attn_2": metrics_2}
        return x, metrics


def build_block(config: ModelConfig) -> nn.Module:
    if config.attention_variant in {"two_attn_qk_norm", "two_attn_qk_rms_norm"}:
        return TwoAttentionTransformerBlock(config)
    return TransformerBlock(config)


class GPTLanguageModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [build_block(config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        return_metrics: bool = False,
    ) -> tuple[Tensor, Tensor | None, dict[str, dict[str, Tensor | float | int]]]:
        bsz, seq_len = idx.shape
        if seq_len > self.config.context_length:
            raise ValueError("sequence length exceeds context_length")

        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions).view(
            1, seq_len, -1
        )
        x = self.drop(x)

        mask = causal_mask(seq_len, idx.device, x.dtype)
        metrics: dict[str, dict[str, Tensor | float | int]] = {}
        for layer_idx, block in enumerate(self.blocks):
            x, block_metrics = block(x, mask, return_metrics=return_metrics)
            if return_metrics:
                metrics[f"layer_{layer_idx}"] = block_metrics

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_targets = targets[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_targets.view(-1),
            )
        return logits, loss, metrics

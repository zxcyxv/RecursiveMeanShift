from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from recursive_diffusion.config import ModelConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def l2_normalize(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask.view(1, 1, seq_len, seq_len)


def diagonal_mask(
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    keep_first_token: bool = True,
) -> Tensor:
    mask = torch.zeros((seq_len, seq_len), device=device, dtype=dtype)
    start = 1 if keep_first_token else 0
    if start < seq_len:
        idx = torch.arange(start, seq_len, device=device)
        mask[idx, idx] = float("-inf")
    return mask.view(1, 1, seq_len, seq_len)


def diagonal_penalty_mask(
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    penalty: float,
) -> Tensor:
    mask = torch.zeros((seq_len, seq_len), device=device, dtype=dtype)
    idx = torch.arange(seq_len, device=device)
    mask[idx, idx] = -float(penalty)
    return mask.view(1, 1, seq_len, seq_len)


def masked_softmax(logits: Tensor, dim: int = -1) -> Tensor:
    return torch.softmax(logits.float(), dim=dim).to(dtype=logits.dtype)


def attention_entropy(weights: Tensor, eps: float = 1e-12) -> Tensor:
    probs = weights.float().clamp_min(eps)
    return -(probs * probs.log()).sum(dim=-1)


def diagonal_mass(weights: Tensor) -> Tensor:
    return weights.diagonal(dim1=-2, dim2=-1).mean()


def inverse_sigmoid(value: float) -> float:
    if not 0.0 < value < 1.0:
        raise ValueError("value must be in (0, 1)")
    return math.log(value / (1.0 - value))


def inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("value must be positive")
    return math.log(math.expm1(value))


def detach_metrics(
    metrics: Mapping[str, Tensor | float | int],
) -> dict[str, Tensor | float | int]:
    detached: dict[str, Tensor | float | int] = {}
    for key, value in metrics.items():
        if isinstance(value, Tensor):
            detached[key] = value.detach()
        else:
            detached[key] = value
    return detached


def count_parameters(module: nn.Module) -> int:
    return sum(param.numel() for param in module.parameters() if param.requires_grad)


def gradient_norm_summary(module: nn.Module) -> dict[str, float]:
    groups = {
        "grad_norm.total": [],
        "grad_norm.W_G": ["geometry_proj"],
        "grad_norm.W_Q": ["query_proj", "qkv"],
        "grad_norm.W_K": ["key_proj", "qkv"],
        "grad_norm.W_C": ["content_proj", "qkv"],
        "grad_norm.W_O": ["out_proj"],
        "grad_norm.eta": ["eta.raw"],
        "grad_norm.beta_m": ["beta_m.raw"],
        "grad_norm.beta_r": ["beta_r.raw", "beta.raw"],
        "grad_norm.mlp": ["mlp"],
    }
    sums = {key: 0.0 for key in groups}

    for name, param in module.named_parameters():
        if param.grad is None:
            continue
        norm_sq = float(param.grad.detach().float().pow(2).sum().cpu())
        sums["grad_norm.total"] += norm_sq
        for group, patterns in groups.items():
            if group == "grad_norm.total":
                continue
            if any(pattern in name for pattern in patterns):
                sums[group] += norm_sq

    return {key: math.sqrt(value) for key, value in sums.items() if value > 0.0}


def attention_calls_per_block(config: ModelConfig) -> int:
    if config.attention_variant == "mean_shift":
        return config.ms_T + 1
    if config.attention_variant == "mean_shift_direct":
        return config.ms_T
    if config.attention_variant in {"two_attn_qk_norm", "two_attn_qk_rms_norm"}:
        return 2
    return 1


def estimate_flops_per_token(config: ModelConfig) -> int:
    d_model = config.d_model
    seq_len = config.context_length
    attn_calls = attention_calls_per_block(config)

    # Rough dense-transformer estimate for screening comparisons:
    # projections + output, attention score/value matmuls, and GPT-style MLP.
    qkv_projection_flops = 6 * d_model * d_model
    if config.attention_variant == "mean_shift_direct":
        if config.mean_shift_geometry == "strict":
            qkv_projection_flops = 2 * d_model * d_model
        else:
            qkv_projection_flops = 4 * d_model * d_model
    elif (
        config.attention_variant in {"shared_qk", "mean_shift"}
        and config.mean_shift_geometry == "strict"
    ):
        qkv_projection_flops = 4 * d_model * d_model
    elif config.attention_variant in {"two_attn_qk_norm", "two_attn_qk_rms_norm"}:
        qkv_projection_flops = 2 * 6 * d_model * d_model

    attention_flops = attn_calls * 4 * seq_len * d_model
    mlp_flops = 16 * d_model * d_model
    return config.n_layer * (qkv_projection_flops + attention_flops + mlp_flops)


def flatten_metrics(metrics: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}" if prefix else key
        if isinstance(value, Mapping):
            flat.update(flatten_metrics(value, prefix=f"{name}."))
        elif isinstance(value, Tensor):
            if value.numel() == 1:
                flat[name] = float(value.detach().cpu())
            else:
                flat[name] = float(value.detach().float().mean().cpu())
        elif isinstance(value, (float, int)):
            flat[name] = float(value)
    return flat

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from recursive_diffusion.config import ModelConfig, ScalarParamType
from recursive_diffusion.utils import (
    attention_entropy,
    detach_metrics,
    diagonal_mask,
    diagonal_mass,
    diagonal_penalty_mask,
    inverse_sigmoid,
    inverse_softplus,
    l2_normalize,
    masked_softmax,
)


class LearnablePositive(nn.Module):
    def __init__(
        self,
        n_head: int,
        init: float,
        param_type: ScalarParamType,
        *,
        minimum: float = 1e-4,
        cap: float | None = 32.0,
    ) -> None:
        super().__init__()
        self.param_type = param_type
        self.minimum = minimum
        self.cap = cap

        shape = self._shape(n_head, param_type)
        if param_type == "fixed":
            self.register_buffer("value", torch.full(shape, float(init)))
            self.raw: nn.Parameter | None = None
        else:
            if cap is not None:
                if not 0.0 < init < cap:
                    raise ValueError("capped positive init must be in (0, cap)")
                raw_init = inverse_sigmoid(init / cap)
            else:
                raw_init = inverse_softplus(init - minimum)
            self.raw = nn.Parameter(torch.full(shape, float(raw_init)))
            self.register_buffer("value", torch.empty(0), persistent=False)

    @staticmethod
    def _shape(n_head: int, param_type: ScalarParamType) -> tuple[int, int, int, int]:
        if param_type == "learnable_per_head":
            return (1, n_head, 1, 1)
        return (1, 1, 1, 1)

    def forward(self) -> Tensor:
        if self.raw is None:
            if not isinstance(self.value, Tensor):
                raise TypeError("fixed positive scalar buffer is not a Tensor")
            return self.value
        if self.cap is not None:
            return self.cap * torch.sigmoid(self.raw)
        return torch.nn.functional.softplus(self.raw) + self.minimum


class LearnableEta(nn.Module):
    def __init__(self, n_head: int, init: float, param_type: ScalarParamType) -> None:
        super().__init__()
        self.param_type = param_type

        if param_type == "learnable_per_head":
            shape = (1, n_head, 1, 1)
        else:
            shape = (1, 1, 1, 1)

        if param_type == "fixed":
            if not 0.0 <= init <= 1.0:
                raise ValueError("fixed eta init must be in [0, 1]")
            self.register_buffer("value", torch.full(shape, float(init)))
            self.raw: nn.Parameter | None = None
        else:
            clipped = min(max(init, 1e-6), 1.0 - 1e-6)
            self.raw = nn.Parameter(torch.full(shape, inverse_sigmoid(clipped)))
            self.register_buffer("value", torch.empty(0), persistent=False)

    def forward(self) -> Tensor:
        if self.raw is None:
            if not isinstance(self.value, Tensor):
                raise TypeError("fixed eta buffer is not a Tensor")
            return self.value
        return torch.sigmoid(self.raw)


class MultiHeadProjectionMixin:
    n_head: int
    d_head: int

    def split_heads(self, x: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)

    def merge_heads(self, x: Tensor) -> Tensor:
        bsz, _, seq_len, _ = x.shape
        return (
            x.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_head * self.d_head)
        )


class VanillaSelfAttention(nn.Module, MultiHeadProjectionMixin):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.d_head = config.d_head
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        return_metrics: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor | float | int]]:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        logits = q @ k.transpose(-1, -2)
        logits = logits / math.sqrt(self.d_head)
        logits = logits + attn_mask
        weights = masked_softmax(logits)
        weights = self.attn_dropout(weights)
        out = self.merge_heads(weights @ v)
        out = self.resid_dropout(self.out_proj(out))

        metrics: dict[str, Tensor | float | int] = {}
        if return_metrics:
            metrics = detach_metrics(
                {
                    "attention_entropy": attention_entropy(weights).mean(),
                    "diag_mass": diagonal_mass(weights),
                }
            )
        return out, metrics


class QKNormSelfAttention(nn.Module, MultiHeadProjectionMixin):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.d_head = config.d_head
        self.eps = config.eps
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.beta = LearnablePositive(
            config.n_head,
            config.beta_init,
            config.beta_type,
            minimum=config.beta_min,
            cap=config.beta_cap,
        )
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        return_metrics: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor | float | int]]:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = l2_normalize(self.split_heads(q), self.eps)
        k = l2_normalize(self.split_heads(k), self.eps)
        v = self.split_heads(v)

        beta = self.beta().to(dtype=q.dtype, device=q.device)
        logits = beta * (q @ k.transpose(-1, -2)) + attn_mask
        weights = masked_softmax(logits)
        weights = self.attn_dropout(weights)
        out = self.merge_heads(weights @ v)
        out = self.resid_dropout(self.out_proj(out))

        metrics: dict[str, Tensor | float | int] = {}
        if return_metrics:
            metrics = detach_metrics(
                {
                    "attention_entropy": attention_entropy(weights).mean(),
                    "diag_mass": diagonal_mass(weights),
                    "beta": beta.mean(),
                }
            )
        return out, metrics


class QKRMSNormSelfAttention(nn.Module, MultiHeadProjectionMixin):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.d_head = config.d_head
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
        self.q_norm = nn.RMSNorm(config.d_head, eps=config.eps)
        self.k_norm = nn.RMSNorm(config.d_head, eps=config.eps)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.scale = config.d_head**-0.5

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        return_metrics: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor | float | int]]:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(self.split_heads(q))
        k = self.k_norm(self.split_heads(k))
        v = self.split_heads(v)

        logits = self.scale * (q @ k.transpose(-1, -2)) + attn_mask
        weights = masked_softmax(logits)
        weights = self.attn_dropout(weights)
        out = self.merge_heads(weights @ v)
        out = self.resid_dropout(self.out_proj(out))

        metrics: dict[str, Tensor | float | int] = {}
        if return_metrics:
            metrics = detach_metrics(
                {
                    "attention_entropy": attention_entropy(weights).mean(),
                    "diag_mass": diagonal_mass(weights),
                    "scale": torch.tensor(self.scale, device=x.device),
                }
            )
        return out, metrics


class SharedQKSelfAttention(nn.Module, MultiHeadProjectionMixin):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.d_head = config.d_head
        self.eps = config.eps
        self.geometry_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.content_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.beta_r = LearnablePositive(
            config.n_head,
            config.beta_init,
            config.beta_type,
            minimum=config.beta_min,
            cap=config.beta_cap,
        )
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        return_metrics: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor | float | int]]:
        p = l2_normalize(self.split_heads(self.geometry_proj(x)), self.eps)
        c = self.split_heads(self.content_proj(x))
        beta_r = self.beta_r().to(dtype=p.dtype, device=p.device)

        logits = beta_r * (p @ p.transpose(-1, -2)) + attn_mask
        weights = masked_softmax(logits)
        weights = self.attn_dropout(weights)
        out = self.merge_heads(weights @ c)
        out = self.resid_dropout(self.out_proj(out))

        metrics: dict[str, Tensor | float | int] = {}
        if return_metrics:
            metrics = detach_metrics(
                {
                    "retrieval_entropy": attention_entropy(weights).mean(),
                    "diag_mass": diagonal_mass(weights),
                    "beta_r": beta_r.mean(),
                }
            )
        return out, metrics


class MeanShiftSelfAttention(nn.Module, MultiHeadProjectionMixin):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.d_head = config.d_head
        self.eps = config.eps
        self.ms_T = config.ms_T
        self.geometry = config.mean_shift_geometry
        self.norm_type = config.mean_shift_norm
        self.l2_scale_type = config.mean_shift_l2_scale
        self.l2_scale_init = config.mean_shift_l2_scale_init
        self.l2_temperature = config.mean_shift_l2_temperature
        self.diagonal_policy = config.diagonal_policy
        self.diagonal_penalty = config.diagonal_penalty
        self.retrieval_normalize_z = config.retrieval_normalize_z
        self.scale = config.d_head**-0.5

        if self.ms_T < 0:
            raise ValueError("ms_T must be non-negative")
        if self.geometry not in {"strict", "separate"}:
            raise ValueError("mean_shift_geometry must be strict or separate")
        if self.norm_type not in {"l2", "rms"}:
            raise ValueError("mean_shift_norm must be l2 or rms")
        if self.l2_scale_type not in {"none", "learnable_per_dim"}:
            raise ValueError("mean_shift_l2_scale must be none or learnable_per_dim")
        if self.l2_scale_init not in {"unit", "sqrt_d_head"}:
            raise ValueError("mean_shift_l2_scale_init must be unit or sqrt_d_head")
        if self.l2_temperature not in {"beta", "rms"}:
            raise ValueError("mean_shift_l2_temperature must be beta or rms")

        l2_scale_init = 1.0
        if self.l2_scale_init == "sqrt_d_head":
            l2_scale_init = math.sqrt(config.d_head)

        if self.geometry == "strict":
            self.geometry_proj = nn.Linear(config.d_model, config.d_model, bias=True)
            if self.norm_type == "rms":
                self.geometry_norm = nn.RMSNorm(
                    config.d_head,
                    eps=config.eps,
                    elementwise_affine=config.mean_shift_rms_affine,
                )
            elif self.l2_scale_type == "learnable_per_dim":
                self.geometry_l2_scale = nn.Parameter(
                    torch.full(
                        (1, config.n_head, 1, config.d_head),
                        float(l2_scale_init),
                    )
                )
        else:
            self.query_proj = nn.Linear(config.d_model, config.d_model, bias=True)
            self.key_proj = nn.Linear(config.d_model, config.d_model, bias=True)
            if self.norm_type == "rms":
                self.query_norm = nn.RMSNorm(
                    config.d_head,
                    eps=config.eps,
                    elementwise_affine=config.mean_shift_rms_affine,
                )
                self.key_norm = nn.RMSNorm(
                    config.d_head,
                    eps=config.eps,
                    elementwise_affine=config.mean_shift_rms_affine,
                )
            elif self.l2_scale_type == "learnable_per_dim":
                self.query_l2_scale = nn.Parameter(
                    torch.full(
                        (1, config.n_head, 1, config.d_head),
                        float(l2_scale_init),
                    )
                )
                self.key_l2_scale = nn.Parameter(
                    torch.full(
                        (1, config.n_head, 1, config.d_head),
                        float(l2_scale_init),
                    )
                )
        self.content_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=True)

        self.eta = LearnableEta(config.n_head, config.eta_init, config.eta_type)
        self.beta_m = LearnablePositive(
            config.n_head,
            config.beta_init,
            config.beta_type,
            minimum=config.beta_min,
            cap=config.beta_cap,
        )
        self.beta_r = LearnablePositive(
            config.n_head,
            config.beta_init,
            config.beta_type,
            minimum=config.beta_min,
            cap=config.beta_cap,
        )
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def _project_geometry(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if self.geometry == "strict":
            p = self.split_heads(self.geometry_proj(x))
            p = self._normalize_geometry(p, "geometry")
            z = p
        else:
            z = self.split_heads(self.query_proj(x))
            p = self.split_heads(self.key_proj(x))
            z = self._normalize_geometry(z, "query")
            p = self._normalize_geometry(p, "key")
        return z, p

    def _normalize_geometry(self, x: Tensor, role: str) -> Tensor:
        if self.norm_type == "l2":
            x = l2_normalize(x, self.eps)
            if self.l2_scale_type == "none":
                return x
            if self.geometry == "strict":
                return x * self.geometry_l2_scale
            if role == "query":
                return x * self.query_l2_scale
            if role == "key":
                return x * self.key_l2_scale
            raise ValueError(f"unknown geometry role: {role}")
        if self.geometry == "strict":
            return self.geometry_norm(x)
        if role == "query":
            return self.query_norm(x)
        if role == "key":
            return self.key_norm(x)
        raise ValueError(f"unknown geometry role: {role}")

    def _temperature(self, beta: Tensor) -> Tensor:
        if self.norm_type == "l2":
            if self.l2_temperature == "rms":
                return beta * self.scale
            return beta
        return beta * self.scale

    def _extra_mask(self, attn_mask: Tensor, for_retrieval: bool) -> Tensor:
        _, _, seq_len, _ = attn_mask.shape
        if self.diagonal_policy == "self_allowed":
            return attn_mask
        if self.diagonal_policy == "diagonal_penalty":
            return attn_mask + diagonal_penalty_mask(
                seq_len,
                attn_mask.device,
                attn_mask.dtype,
                self.diagonal_penalty,
            )
        if self.diagonal_policy == "recurrence_self_masked" and for_retrieval:
            return attn_mask
        if self.diagonal_policy in {"recurrence_self_masked", "all_self_masked"}:
            return attn_mask + diagonal_mask(seq_len, attn_mask.device, attn_mask.dtype)
        raise ValueError(f"unknown diagonal policy: {self.diagonal_policy}")

    def _energy(self, z: Tensor, p: Tensor, beta_m: Tensor, mask: Tensor) -> Tensor:
        temperature = self._temperature(beta_m)
        logits = temperature * (z @ p.transpose(-1, -2)) + mask
        log_partition = torch.logsumexp(logits.float(), dim=-1)
        beta_den = temperature.float().squeeze(-1)
        energy = 0.5 * z.float().pow(2).sum(dim=-1) - log_partition / beta_den
        return energy.sum(dim=-1).mean()

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        return_metrics: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor | float | int]]:
        z, p = self._project_geometry(x)
        c = self.split_heads(self.content_proj(x))
        z0 = z

        beta_m = self.beta_m().to(dtype=z.dtype, device=z.device)
        beta_r = self.beta_r().to(dtype=z.dtype, device=z.device)
        eta = self.eta().to(dtype=z.dtype, device=z.device)
        recurrence_mask = self._extra_mask(attn_mask, for_retrieval=False)

        energies: list[Tensor] = []
        recurrence_entropy: list[Tensor] = []
        recurrence_diag_mass: list[Tensor] = []

        if return_metrics:
            energies.append(self._energy(z, p, beta_m, recurrence_mask))

        for _ in range(self.ms_T):
            logits = (
                self._temperature(beta_m) * (z @ p.transpose(-1, -2)) + recurrence_mask
            )
            weights = masked_softmax(logits)
            recurrence_entropy.append(attention_entropy(weights).mean())
            recurrence_diag_mass.append(diagonal_mass(weights))
            z = (1.0 - eta) * z + eta * (weights @ p)
            if return_metrics:
                energies.append(self._energy(z, p, beta_m, recurrence_mask))

        z_retrieval = (
            self._normalize_geometry(z, "query") if self.retrieval_normalize_z else z
        )
        retrieval_mask = self._extra_mask(attn_mask, for_retrieval=True)
        retrieval_logits = (
            self._temperature(beta_r) * (z_retrieval @ p.transpose(-1, -2))
            + retrieval_mask
        )
        retrieval_weights = masked_softmax(retrieval_logits)
        retrieval_weights = self.attn_dropout(retrieval_weights)
        out = self.merge_heads(retrieval_weights @ c)
        out = self.resid_dropout(self.out_proj(out))

        metrics: dict[str, Tensor | float | int] = {}
        if return_metrics:
            displacement = (z - z0).float().norm(dim=-1).mean()
            relative_displacement = displacement / z0.float().norm(
                dim=-1
            ).mean().clamp_min(1e-12)
            metrics = {
                "retrieval_entropy": attention_entropy(retrieval_weights).mean(),
                "diag_mass_B": diagonal_mass(retrieval_weights),
                "displacement": displacement,
                "relative_displacement": relative_displacement,
                "eta": eta.mean(),
                "beta_m": beta_m.mean(),
                "beta_r": beta_r.mean(),
                "logit_scale_m": self._temperature(beta_m).mean(),
                "logit_scale_r": self._temperature(beta_r).mean(),
                "T": self.ms_T,
            }
            if recurrence_entropy:
                metrics["attention_entropy"] = torch.stack(recurrence_entropy).mean()
                metrics["diag_mass_A"] = torch.stack(recurrence_diag_mass).mean()
            if energies:
                energy_tensor = torch.stack(energies)
                metrics["energy_initial"] = energy_tensor[0]
                metrics["energy_final"] = energy_tensor[-1]
                metrics["delta_energy"] = energy_tensor[-1] - energy_tensor[0]
                metrics["relative_energy_decrease"] = (
                    energy_tensor[0] - energy_tensor[-1]
                ) / energy_tensor[0].abs().clamp_min(1e-12)
            metrics = detach_metrics(metrics)
        return out, metrics


class MeanShiftDirectSelfAttention(MeanShiftSelfAttention):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        del self.content_proj
        del self.beta_r

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        return_metrics: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor | float | int]]:
        z, p = self._project_geometry(x)
        z0 = z

        beta_m = self.beta_m().to(dtype=z.dtype, device=z.device)
        eta = self.eta().to(dtype=z.dtype, device=z.device)
        recurrence_mask = self._extra_mask(attn_mask, for_retrieval=False)

        energies: list[Tensor] = []
        recurrence_entropy: list[Tensor] = []
        recurrence_diag_mass: list[Tensor] = []

        if return_metrics:
            energies.append(self._energy(z, p, beta_m, recurrence_mask))

        for _ in range(self.ms_T):
            logits = (
                self._temperature(beta_m) * (z @ p.transpose(-1, -2)) + recurrence_mask
            )
            weights = masked_softmax(logits)
            recurrence_entropy.append(attention_entropy(weights).mean())
            recurrence_diag_mass.append(diagonal_mass(weights))
            z = (1.0 - eta) * z + eta * (weights @ p)
            if return_metrics:
                energies.append(self._energy(z, p, beta_m, recurrence_mask))

        out = self.merge_heads(z)
        out = self.resid_dropout(self.out_proj(out))

        metrics: dict[str, Tensor | float | int] = {}
        if return_metrics:
            displacement = (z - z0).float().norm(dim=-1).mean()
            relative_displacement = displacement / z0.float().norm(
                dim=-1
            ).mean().clamp_min(1e-12)
            metrics = {
                "direct_output_norm": out.float().norm(dim=-1).mean(),
                "displacement": displacement,
                "relative_displacement": relative_displacement,
                "eta": eta.mean(),
                "beta_m": beta_m.mean(),
                "logit_scale_m": self._temperature(beta_m).mean(),
                "T": self.ms_T,
            }
            if recurrence_entropy:
                metrics["attention_entropy"] = torch.stack(recurrence_entropy).mean()
                metrics["diag_mass_A"] = torch.stack(recurrence_diag_mass).mean()
            if energies:
                energy_tensor = torch.stack(energies)
                metrics["energy_initial"] = energy_tensor[0]
                metrics["energy_final"] = energy_tensor[-1]
                metrics["delta_energy"] = energy_tensor[-1] - energy_tensor[0]
                metrics["relative_energy_decrease"] = (
                    energy_tensor[0] - energy_tensor[-1]
                ) / energy_tensor[0].abs().clamp_min(1e-12)
            metrics = detach_metrics(metrics)
        return out, metrics


def build_attention(config: ModelConfig) -> nn.Module:
    if config.attention_variant == "vanilla":
        return VanillaSelfAttention(config)
    if config.attention_variant == "qk_norm":
        return QKNormSelfAttention(config)
    if config.attention_variant == "qk_rms_norm":
        return QKRMSNormSelfAttention(config)
    if config.attention_variant == "shared_qk":
        return SharedQKSelfAttention(config)
    if config.attention_variant == "mean_shift":
        return MeanShiftSelfAttention(config)
    if config.attention_variant == "mean_shift_direct":
        return MeanShiftDirectSelfAttention(config)
    raise ValueError(f"unknown attention variant: {config.attention_variant}")

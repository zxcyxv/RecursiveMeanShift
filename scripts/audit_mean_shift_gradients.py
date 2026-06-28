from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from recursive_diffusion.attention import MeanShiftSelfAttention
from recursive_diffusion.config import ExperimentConfig, load_experiment_config
from recursive_diffusion.data import build_batch_provider
from recursive_diffusion.model import GPTLanguageModel
from recursive_diffusion.utils import gradient_norm_summary, resolve_device, set_seed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit mean-shift gradient and logit geometry."
    )
    parser.add_argument(
        "--config", nargs="+", required=True, help="experiment YAML path(s)"
    )
    parser.add_argument(
        "--checkpoint",
        default="auto",
        help="checkpoint path for a single config, 'auto', or 'none'",
    )
    parser.add_argument(
        "--batches", type=int, default=1, help="number of train batches to average"
    )
    parser.add_argument("--device", default=None, help="optional device override")
    parser.add_argument(
        "--train-mode", action="store_true", help="leave dropout enabled"
    )
    parser.add_argument("--format", choices=["table", "csv", "jsonl"], default="table")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    rows: list[dict[str, float | int | str | bool | None]] = []
    config_paths = [Path(path) for path in args.config]
    if args.checkpoint not in {"auto", "none"} and len(config_paths) != 1:
        raise ValueError(
            "--checkpoint can be a concrete path only when one --config is passed"
        )

    for path in config_paths:
        experiment = load_experiment_config(path)
        if args.device is not None:
            experiment.train.device = args.device
        rows.append(
            audit_config(
                experiment, path, args.checkpoint, args.batches, args.train_mode
            )
        )

    print_rows(rows, args.format)


def audit_config(
    experiment: ExperimentConfig,
    config_path: Path,
    checkpoint_arg: str,
    batches: int,
    train_mode: bool,
) -> dict[str, float | int | str | bool | None]:
    if experiment.model.attention_variant != "mean_shift":
        raise ValueError(f"{config_path} is not a mean_shift config")
    if batches < 1:
        raise ValueError("--batches must be positive")

    set_seed(experiment.train.seed)
    device = resolve_device(experiment.train.device)
    model = GPTLanguageModel(experiment.model).to(device)
    checkpoint_path = resolve_checkpoint(experiment, checkpoint_arg)
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])

    if train_mode:
        model.train()
    else:
        model.eval()

    provider = build_batch_provider(
        experiment.data, experiment.train, experiment.model, device
    )
    rows = []
    for _ in range(batches):
        rows.append(audit_batch(model, provider.train_batch()))

    row = average_rows(rows)
    row.update(
        {
            "name": experiment.name,
            "config": str(config_path),
            "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
            "norm": experiment.model.mean_shift_norm,
            "rms_affine": experiment.model.mean_shift_rms_affine,
            "l2_scale": experiment.model.mean_shift_l2_scale,
            "l2_scale_init": experiment.model.mean_shift_l2_scale_init,
            "l2_temperature": experiment.model.mean_shift_l2_temperature,
            "diagonal_policy": experiment.model.diagonal_policy,
            "retrieval_normalize_z": experiment.model.retrieval_normalize_z,
            "T": experiment.model.ms_T,
        }
    )
    return row


def resolve_checkpoint(
    experiment: ExperimentConfig, checkpoint_arg: str
) -> Path | None:
    if checkpoint_arg == "none":
        return None
    if checkpoint_arg != "auto":
        return Path(checkpoint_arg)
    checkpoint_path = Path(experiment.train.output_dir) / "checkpoint.pt"
    return checkpoint_path if checkpoint_path.exists() else None


def audit_batch(model: GPTLanguageModel, batch: Tensor) -> dict[str, float]:
    captures: dict[str, tuple[Tensor, Tensor]] = {}
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, MeanShiftSelfAttention):
            handles.append(
                module.register_forward_hook(capture_attention_input(name, captures))
            )

    model.zero_grad(set_to_none=True)
    logits, loss, _ = model(batch, targets=batch, return_metrics=True)
    del logits
    if loss is None:
        raise RuntimeError("loss was not computed")
    loss.backward()
    for handle in handles:
        handle.remove()

    rows: list[dict[str, float]] = [{"loss": float(loss.detach().cpu())}]
    rows.append(gradient_norm_summary(model))
    for name, module in model.named_modules():
        if isinstance(module, MeanShiftSelfAttention):
            x, attn_mask = captures[name]
            rows.append(module_parameter_stats(module, f"{name}."))
            rows.append(module_geometry_stats(module, x, attn_mask, f"{name}."))
    return merge_rows(rows)


def capture_attention_input(
    name: str,
    captures: dict[str, tuple[Tensor, Tensor]],
):
    def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], _output: Any) -> None:
        captures[name] = (inputs[0].detach(), inputs[1].detach())

    return hook


def module_parameter_stats(
    module: MeanShiftSelfAttention, prefix: str
) -> dict[str, float]:
    rows = {}
    for label, child in (
        ("geometry_proj", getattr(module, "geometry_proj", None)),
        ("content_proj", getattr(module, "content_proj", None)),
        ("geometry_norm", getattr(module, "geometry_norm", None)),
        ("eta", module.eta),
        ("beta_m", module.beta_m),
        ("beta_r", getattr(module, "beta_r", None)),
    ):
        if child is None:
            continue
        param_norm, grad_norm = parameter_and_grad_norm(child.parameters())
        rows[f"{prefix}{label}.param_norm"] = param_norm
        rows[f"{prefix}{label}.grad_norm"] = grad_norm
        rows[f"{prefix}{label}.grad_to_param"] = grad_norm / max(param_norm, 1e-12)
    for label in ("geometry_l2_scale", "query_l2_scale", "key_l2_scale"):
        param = getattr(module, label, None)
        if param is None:
            continue
        param_norm, grad_norm = parameter_and_grad_norm([param])
        rows[f"{prefix}{label}.param_norm"] = param_norm
        rows[f"{prefix}{label}.grad_norm"] = grad_norm
        rows[f"{prefix}{label}.grad_to_param"] = grad_norm / max(param_norm, 1e-12)
    return rows


def module_geometry_stats(
    module: MeanShiftSelfAttention,
    x: Tensor,
    attn_mask: Tensor,
    prefix: str,
) -> dict[str, float]:
    with torch.no_grad():
        raw_z, raw_p = project_raw_geometry(module, x)
        z, p = module._project_geometry(x)
        z0 = z

        beta_m = module.beta_m().to(dtype=z.dtype, device=z.device)
        beta_r = module.beta_r().to(dtype=z.dtype, device=z.device)
        eta = module.eta().to(dtype=z.dtype, device=z.device)
        recurrence_mask = module._extra_mask(attn_mask, for_retrieval=False)

        rows = {}
        rows.update(tensor_stats(f"{prefix}raw_z_norm", raw_z.float().norm(dim=-1)))
        rows.update(tensor_stats(f"{prefix}raw_p_norm", raw_p.float().norm(dim=-1)))
        rows.update(tensor_stats(f"{prefix}z0_norm", z.float().norm(dim=-1)))
        rows.update(tensor_stats(f"{prefix}p_norm", p.float().norm(dim=-1)))
        rows[f"{prefix}eta"] = float(eta.mean().cpu())
        rows[f"{prefix}beta_m"] = float(beta_m.mean().cpu())
        rows[f"{prefix}beta_r"] = float(beta_r.mean().cpu())
        rows[f"{prefix}logit_scale_m"] = float(module._temperature(beta_m).mean().cpu())
        rows[f"{prefix}logit_scale_r"] = float(module._temperature(beta_r).mean().cpu())

        recurrence_scores = module._temperature(beta_m) * (z @ p.transpose(-1, -2))
        rows.update(
            attention_score_stats(
                f"{prefix}recurrence_initial", recurrence_scores, attn_mask
            )
        )

        for _ in range(module.ms_T):
            logits = (
                module._temperature(beta_m) * (z @ p.transpose(-1, -2))
                + recurrence_mask
            )
            weights = torch.softmax(logits.float(), dim=-1).to(dtype=logits.dtype)
            z = (1.0 - eta) * z + eta * (weights @ p)

        displacement = (z - z0).float().norm(dim=-1)
        rows.update(tensor_stats(f"{prefix}displacement", displacement))
        rows.update(tensor_stats(f"{prefix}z_final_norm", z.float().norm(dim=-1)))

        z_retrieval = (
            module._normalize_geometry(z, "query")
            if module.retrieval_normalize_z
            else z
        )
        retrieval_scores = module._temperature(beta_r) * (
            z_retrieval @ p.transpose(-1, -2)
        )
        rows.update(
            attention_score_stats(
                f"{prefix}retrieval_final", retrieval_scores, attn_mask
            )
        )
    return rows


def project_raw_geometry(
    module: MeanShiftSelfAttention, x: Tensor
) -> tuple[Tensor, Tensor]:
    if module.geometry == "strict":
        raw = module.split_heads(module.geometry_proj(x))
        return raw, raw
    return module.split_heads(module.query_proj(x)), module.split_heads(
        module.key_proj(x)
    )


def attention_score_stats(
    prefix: str, scores: Tensor, attn_mask: Tensor
) -> dict[str, float]:
    seq_len = scores.shape[-1]
    causal_allowed = torch.isfinite(attn_mask.expand_as(scores))
    diag = torch.eye(seq_len, device=scores.device, dtype=torch.bool).view(
        1, 1, seq_len, seq_len
    )
    offdiag_allowed = causal_allowed & ~diag
    return {
        f"{prefix}.diag_mean": finite_mean(scores.masked_select(causal_allowed & diag)),
        f"{prefix}.diag_max": finite_max(scores.masked_select(causal_allowed & diag)),
        f"{prefix}.offdiag_mean": finite_mean(scores.masked_select(offdiag_allowed)),
        f"{prefix}.offdiag_std": finite_std(scores.masked_select(offdiag_allowed)),
        f"{prefix}.offdiag_max": finite_max(scores.masked_select(offdiag_allowed)),
        f"{prefix}.diag_minus_offdiag_mean": finite_mean(
            scores.masked_select(causal_allowed & diag)
        )
        - finite_mean(scores.masked_select(offdiag_allowed)),
    }


def tensor_stats(prefix: str, tensor: Tensor) -> dict[str, float]:
    tensor = tensor.detach().float()
    return {
        f"{prefix}.mean": float(tensor.mean().cpu()),
        f"{prefix}.std": float(tensor.std(unbiased=False).cpu()),
        f"{prefix}.max": float(tensor.max().cpu()),
    }


def parameter_and_grad_norm(
    parameters: Iterable[torch.nn.Parameter],
) -> tuple[float, float]:
    param_sq = 0.0
    grad_sq = 0.0
    for param in parameters:
        param_sq += float(param.detach().float().pow(2).sum().cpu())
        if param.grad is not None:
            grad_sq += float(param.grad.detach().float().pow(2).sum().cpu())
    return math.sqrt(param_sq), math.sqrt(grad_sq)


def finite_mean(tensor: Tensor) -> float:
    if tensor.numel() == 0:
        return float("nan")
    return float(tensor.detach().float().mean().cpu())


def finite_std(tensor: Tensor) -> float:
    if tensor.numel() == 0:
        return float("nan")
    return float(tensor.detach().float().std(unbiased=False).cpu())


def finite_max(tensor: Tensor) -> float:
    if tensor.numel() == 0:
        return float("nan")
    return float(tensor.detach().float().max().cpu())


def merge_rows(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    merged: dict[str, float] = {}
    for row in rows:
        merged.update(row)
    return merged


def average_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    averaged = {}
    for key in keys:
        values = [row[key] for row in rows if key in row]
        if values and all(math.isfinite(value) for value in values):
            averaged[key] = sum(values) / len(values)
        elif values:
            averaged[key] = values[-1]
    return averaged


def print_rows(
    rows: list[dict[str, float | int | str | bool | None]], fmt: str
) -> None:
    if fmt == "jsonl":
        for row in rows:
            print(json.dumps(row, sort_keys=True))
        return

    keys = (
        compact_keys(rows)
        if fmt == "table"
        else sorted({key for row in rows for key in row})
    )
    if fmt == "csv":
        writer = csv.DictWriter(__import__("sys").stdout, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})
        return

    widths = {
        key: max(len(key), *(len(format_value(row.get(key))) for row in rows))
        for key in keys
    }
    print("  ".join(key.ljust(widths[key]) for key in keys))
    print("  ".join("-" * widths[key] for key in keys))
    for row in rows:
        print("  ".join(format_value(row.get(key)).ljust(widths[key]) for key in keys))


def compact_keys(rows: list[dict[str, float | int | str | bool | None]]) -> list[str]:
    keys = [
        "name",
        "norm",
        "rms_affine",
        "l2_scale",
        "l2_scale_init",
        "l2_temperature",
        "diagonal_policy",
        "retrieval_normalize_z",
        "T",
        "loss",
        "grad_norm.W_G",
        "grad_norm.W_C",
        "blocks.0.attn.geometry_proj.grad_to_param",
        "blocks.0.attn.geometry_norm.grad_to_param",
        "blocks.0.attn.geometry_l2_scale.grad_to_param",
        "blocks.0.attn.raw_p_norm.mean",
        "blocks.0.attn.p_norm.mean",
        "blocks.0.attn.z_final_norm.mean",
        "blocks.0.attn.displacement.mean",
        "blocks.0.attn.recurrence_initial.diag_mean",
        "blocks.0.attn.recurrence_initial.offdiag_mean",
        "blocks.0.attn.recurrence_initial.diag_minus_offdiag_mean",
        "blocks.0.attn.retrieval_final.diag_mean",
        "blocks.0.attn.retrieval_final.offdiag_mean",
        "blocks.0.attn.retrieval_final.diag_minus_offdiag_mean",
    ]
    return [key for key in keys if any(key in row for row in rows)]


def format_value(value: float | int | str | bool | None) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.6g}"
    return str(value)


if __name__ == "__main__":
    main()

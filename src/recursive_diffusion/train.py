from __future__ import annotations

import argparse
import time

import torch
from rich.console import Console

from recursive_diffusion.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
    config_to_dict,
    load_experiment_config,
)
from recursive_diffusion.data import build_batch_provider
from recursive_diffusion.logging_utils import ExperimentLogger
from recursive_diffusion.model import GPTLanguageModel
from recursive_diffusion.utils import (
    attention_calls_per_block,
    count_parameters,
    estimate_flops_per_token,
    flatten_metrics,
    gradient_norm_summary,
    resolve_device,
    set_seed,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mean-shift attention experiments")
    subparsers = parser.add_subparsers(dest="command")

    run = subparsers.add_parser("run", help="run an experiment from a YAML config")
    run.add_argument("--config", required=True, help="path to experiment YAML")
    run.add_argument("--device", default=None, help="optional device override")
    run.add_argument(
        "--output-dir", default=None, help="optional output directory override"
    )

    overfit = subparsers.add_parser(
        "overfit", help="run a small single-batch overfit sanity check"
    )
    overfit.add_argument(
        "--variant",
        choices=[
            "vanilla",
            "qk_norm",
            "qk_rms_norm",
            "shared_qk",
            "mean_shift",
            "mean_shift_direct",
            "two_attn_qk_norm",
            "two_attn_qk_rms_norm",
        ],
        default="mean_shift",
    )
    overfit.add_argument(
        "--mean-shift-geometry", choices=["strict", "separate"], default="strict"
    )
    overfit.add_argument(
        "--task",
        choices=["random_lm", "copy", "associative_recall"],
        default="random_lm",
    )
    overfit.add_argument("--vocab-size", type=int, default=512)
    overfit.add_argument("--context-length", type=int, default=64)
    overfit.add_argument("--d-model", type=int, default=128)
    overfit.add_argument("--n-layer", type=int, default=2)
    overfit.add_argument("--n-head", type=int, default=4)
    overfit.add_argument("--dropout", type=float, default=0.0)
    overfit.add_argument("--ms-T", type=int, default=1)
    overfit.add_argument("--eta-init", type=float, default=0.5)
    overfit.add_argument("--beta-init", type=float, default=1.0)
    overfit.add_argument("--beta-cap", type=float, default=32.0)
    overfit.add_argument(
        "--diagonal-policy",
        choices=[
            "self_allowed",
            "recurrence_self_masked",
            "all_self_masked",
            "diagonal_penalty",
        ],
        default="self_allowed",
    )
    overfit.add_argument("--retrieval-normalize-z", action="store_true")
    overfit.add_argument("--batch-size", type=int, default=16)
    overfit.add_argument("--steps", type=int, default=200)
    overfit.add_argument("--learning-rate", type=float, default=3e-4)
    overfit.add_argument("--weight-decay", type=float, default=0.1)
    overfit.add_argument("--grad-clip", type=float, default=1.0)
    overfit.add_argument("--seed", type=int, default=1337)
    overfit.add_argument("--device", default="auto")
    overfit.add_argument("--log-interval", type=int, default=10)
    return parser


def train_experiment(experiment: ExperimentConfig) -> None:
    console = Console()
    set_seed(experiment.train.seed)
    device = resolve_device(experiment.train.device)

    model = GPTLanguageModel(experiment.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=experiment.train.learning_rate,
        weight_decay=experiment.train.weight_decay,
    )

    output_dir = experiment.train.output_dir
    logger = ExperimentLogger(
        output_dir, enable_tensorboard=experiment.train.log_tensorboard
    )
    logger.write_config(config_to_dict(experiment))

    batch_provider = build_batch_provider(
        experiment.data, experiment.train, experiment.model, device
    )

    flops_per_token = estimate_flops_per_token(experiment.model)
    tokens_per_step = experiment.train.batch_size * experiment.model.context_length
    start_step = 0
    if experiment.train.resume_from is not None:
        checkpoint = torch.load(experiment.train.resume_from, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"]) + 1

    console.print(
        {
            "name": experiment.name,
            "device": str(device),
            "variant": experiment.model.attention_variant,
            "geometry": (
                experiment.model.mean_shift_geometry
                if experiment.model.attention_variant
                in {"mean_shift", "mean_shift_direct"}
                else None
            ),
            "parameters": count_parameters(model),
            "attention_calls_per_block": attention_calls_per_block(experiment.model),
            "estimated_flops_per_token": flops_per_token,
            "data_source": experiment.data.source,
            "task": experiment.data.task
            if experiment.data.source == "synthetic"
            else None,
            "dataset": experiment.data.dataset_name
            if experiment.data.source == "hf_text"
            else None,
            "train_split": experiment.data.train_split
            if experiment.data.source == "hf_text"
            else None,
            "val_split": experiment.data.val_split
            if experiment.data.source == "hf_text"
            else None,
            "start_step": start_step,
            "output_dir": output_dir,
        }
    )

    start = time.perf_counter()
    last_log = start
    last_log_step = start_step
    try:
        for step in range(start_step, experiment.train.steps + 1):
            return_metrics = (
                step % experiment.train.log_interval == 0
                or step == experiment.train.steps
            )
            batch = batch_provider.train_batch()
            logits, loss, metrics = model(
                batch, targets=batch, return_metrics=return_metrics
            )
            if loss is None:
                raise RuntimeError("loss was not computed")
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite training loss at step {step}: {loss.item()}"
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_metrics = (
                gradient_norm_summary(model)
                if return_metrics and experiment.train.log_grad_norms
                else {}
            )
            if experiment.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), experiment.train.grad_clip
                )
            optimizer.step()

            if return_metrics:
                now = time.perf_counter()
                elapsed = now - start
                interval = max(now - last_log, 1e-12)
                step_delta = max(step - last_log_step, 1)
                last_log = now
                last_log_step = step
                metric_summary = flatten_metrics(metrics)
                logged: dict[str, float | int | str] = {
                    "loss": float(loss.detach().cpu()),
                    "elapsed_sec": elapsed,
                    "tokens_per_sec": tokens_per_step * step_delta / interval,
                    "estimated_flops_per_sec": (
                        tokens_per_step * step_delta * flops_per_token / interval
                    ),
                    "parameters": count_parameters(model),
                    "attention_calls_per_block": attention_calls_per_block(
                        experiment.model
                    ),
                    "estimated_flops_per_token": flops_per_token,
                }
                logged.update(metric_summary)
                logged.update(grad_metrics)
                logged.update(batch_provider.eval_metrics(logits.detach(), batch))
                if (
                    step % experiment.train.val_interval == 0
                    or step == experiment.train.steps
                ):
                    logged.update(
                        evaluate(model, batch_provider, experiment.train.val_batches)
                    )
                logger.log(step, logged)

                printable = {
                    "step": step,
                    "loss": round(float(loss.detach().cpu()), 6),
                    "tokens_per_sec": round(float(logged["tokens_per_sec"]), 2),
                }
                for key in (
                    "layer_0.energy_initial",
                    "layer_0.energy_final",
                    "layer_0.delta_energy",
                    "layer_0.displacement",
                    "layer_0.diag_mass_A",
                    "layer_0.diag_mass_B",
                    "layer_0.attn_1.attention_entropy",
                    "layer_0.attn_2.attention_entropy",
                    "layer_0.direct_output_norm",
                    "layer_0.eta",
                    "layer_0.beta_m",
                    "layer_0.beta_r",
                    "layer_0.logit_scale_m",
                    "layer_0.logit_scale_r",
                    "grad_norm.total",
                    "grad_norm.W_G",
                    "grad_norm.W_C",
                    "val_loss",
                    "val_next_token_accuracy",
                ):
                    if key in logged and isinstance(logged[key], (float, int)):
                        printable[key] = round(float(logged[key]), 6)
                console.print(printable)
        if experiment.train.save_checkpoint:
            logger.save_checkpoint(model, optimizer, experiment.train.steps)
    finally:
        logger.close()


@torch.no_grad()
def evaluate(
    model: GPTLanguageModel,
    batch_provider,
    val_batches: int,
) -> dict[str, float]:
    model.eval()
    losses = []
    metric_sums: dict[str, float] = {}
    batches = max(val_batches, 1)
    try:
        for _ in range(batches):
            batch = batch_provider.val_batch()
            logits, loss, _ = model(batch, targets=batch, return_metrics=False)
            if loss is None:
                raise RuntimeError("validation loss was not computed")
            losses.append(float(loss.detach().cpu()))
            for key, value in batch_provider.eval_metrics(logits, batch).items():
                metric_sums[key] = metric_sums.get(key, 0.0) + value
    finally:
        model.train()

    metrics = {"val_loss": sum(losses) / len(losses)}
    for key, value in metric_sums.items():
        metrics[f"val_{key}"] = value / batches
    return metrics


def run_overfit(args: argparse.Namespace) -> None:
    model_config = ModelConfig(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        dropout=args.dropout,
        attention_variant=args.variant,
        ms_T=args.ms_T,
        mean_shift_geometry=args.mean_shift_geometry,
        eta_init=args.eta_init,
        beta_init=args.beta_init,
        beta_cap=args.beta_cap,
        diagonal_policy=args.diagonal_policy,
        retrieval_normalize_z=args.retrieval_normalize_z,
    )
    train_config = TrainConfig(
        batch_size=args.batch_size,
        steps=args.steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        device=args.device,
        log_interval=args.log_interval,
        output_dir=f"runs/overfit_{args.variant}",
        log_tensorboard=False,
        save_checkpoint=False,
    )
    data_config = DataConfig(task=args.task, fixed_batch=True)
    train_experiment(
        ExperimentConfig(
            name=f"overfit_{args.variant}",
            model=model_config,
            train=train_config,
            data=data_config,
        )
    )


def run_config(args: argparse.Namespace) -> None:
    experiment = load_experiment_config(args.config)
    if args.device is not None:
        experiment.train.device = args.device
    if args.output_dir is not None:
        experiment.train.output_dir = args.output_dir
    train_experiment(experiment)


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.command == "run":
        run_config(args)
    elif args.command == "overfit":
        run_overfit(args)
    else:
        parser.print_help()

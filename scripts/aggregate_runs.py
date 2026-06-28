from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate completed runs by experiment family."
    )
    parser.add_argument("run_root", help="directory containing run subdirectories")
    parser.add_argument(
        "--csv", action="store_true", help="print CSV instead of a table"
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    rows = [row for row in iter_run_rows(Path(args.run_root)) if row is not None]
    if not rows:
        raise SystemExit(f"no completed runs found under {args.run_root}")

    frame = pd.DataFrame(rows)
    grouped = (
        frame.groupby("family", dropna=False)
        .agg(
            n=("val_loss", "count"),
            val_loss_mean=("val_loss", "mean"),
            val_loss_std=("val_loss", "std"),
            val_loss_min=("val_loss", "min"),
            val_loss_max=("val_loss", "max"),
            train_loss_mean=("loss", "mean"),
            accuracy_mean=("val_next_token_accuracy", "mean"),
            tokens_per_sec_mean=("tokens_per_sec", "mean"),
            flops_per_token=("estimated_flops_per_token", "first"),
            parameters=("parameters", "first"),
        )
        .reset_index()
        .sort_values(["val_loss_mean", "family"])
    )
    grouped["val_loss_std"] = grouped["val_loss_std"].fillna(0.0)

    if args.csv:
        print(grouped.to_csv(index=False))
    else:
        with pd.option_context(
            "display.max_columns",
            None,
            "display.width",
            240,
            "display.float_format",
            "{:.6f}".format,
        ):
            print(grouped.to_string(index=False))


def iter_run_rows(run_root: Path):
    for run_dir in sorted(path for path in run_root.iterdir() if path.is_dir()):
        row = load_run(run_dir)
        if row is not None:
            yield row


def load_run(run_dir: Path) -> dict | None:
    config_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.csv"
    if not config_path.exists() or not metrics_path.exists():
        return None

    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    metrics = pd.read_csv(metrics_path)
    if metrics.empty or "val_loss" not in metrics.columns:
        return None

    last = metrics.iloc[-1].to_dict()
    model = config.get("model", {})
    train = config.get("train", {})
    return {
        "name": config.get("name", run_dir.name),
        "family": family_name(model),
        "seed": train.get("seed"),
        **last,
    }


def family_name(model: dict) -> str:
    variant = model.get("attention_variant")
    if variant not in {"mean_shift", "mean_shift_direct"}:
        return str(variant)

    parts = [
        str(variant),
        str(model.get("mean_shift_geometry")),
        str(model.get("mean_shift_norm")),
        f"T{model.get('ms_T')}",
        str(model.get("diagonal_policy")),
    ]
    if model.get("retrieval_normalize_z"):
        parts.append("retrieval_norm")
    l2_scale = model.get("mean_shift_l2_scale")
    if l2_scale and l2_scale != "none":
        parts.append(str(l2_scale))
        parts.append(str(model.get("mean_shift_l2_scale_init", "unit")))
        parts.append(str(model.get("mean_shift_l2_temperature", "beta")))
    if model.get("mean_shift_rms_affine") is False:
        parts.append("no_affine")
    return "_".join(parts)


if __name__ == "__main__":
    main()

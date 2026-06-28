from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


SUMMARY_COLUMNS = [
    "name",
    "variant",
    "geometry",
    "norm",
    "rms_affine",
    "l2_scale",
    "l2_scale_init",
    "l2_temperature",
    "diagonal_policy",
    "retrieval_normalize_z",
    "T",
    "parameters",
    "attention_calls_per_block",
    "estimated_flops_per_token",
    "step",
    "loss",
    "val_loss",
    "val_next_token_accuracy",
    "tokens_per_sec",
    "layer_0.delta_energy",
    "layer_0.displacement",
    "layer_0.diag_mass_A",
    "layer_0.diag_mass_B",
    "layer_0.direct_output_norm",
    "layer_0.eta",
    "layer_0.beta_m",
    "layer_0.beta_r",
    "layer_0.logit_scale_m",
    "layer_0.logit_scale_r",
    "grad_norm.total",
    "grad_norm.W_G",
    "grad_norm.W_C",
]


def load_config(run_dir: Path) -> dict:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def summarize_run(run_dir: Path) -> dict | None:
    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists():
        return None
    metrics = pd.read_csv(metrics_path)
    if metrics.empty:
        return None
    last = metrics.iloc[-1].to_dict()
    config = load_config(run_dir)
    model = config.get("model", {})

    row = {
        "name": config.get("name", run_dir.name),
        "variant": model.get("attention_variant"),
        "geometry": model.get("mean_shift_geometry")
        if model.get("attention_variant") in {"mean_shift", "mean_shift_direct"}
        else None,
        "norm": model.get("mean_shift_norm")
        if model.get("attention_variant") in {"mean_shift", "mean_shift_direct"}
        else None,
        "rms_affine": model.get("mean_shift_rms_affine")
        if model.get("attention_variant") in {"mean_shift", "mean_shift_direct"}
        else None,
        "l2_scale": model.get("mean_shift_l2_scale")
        if model.get("attention_variant") in {"mean_shift", "mean_shift_direct"}
        else None,
        "l2_scale_init": model.get("mean_shift_l2_scale_init")
        if model.get("attention_variant") in {"mean_shift", "mean_shift_direct"}
        else None,
        "l2_temperature": model.get("mean_shift_l2_temperature")
        if model.get("attention_variant") in {"mean_shift", "mean_shift_direct"}
        else None,
        "diagonal_policy": model.get("diagonal_policy")
        if model.get("attention_variant") in {"mean_shift", "mean_shift_direct"}
        else None,
        "retrieval_normalize_z": model.get("retrieval_normalize_z")
        if model.get("attention_variant") in {"mean_shift", "mean_shift_direct"}
        else None,
        "T": model.get("ms_T")
        if model.get("attention_variant") in {"mean_shift", "mean_shift_direct"}
        else None,
    }
    row.update(last)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize RecursiveDiffusion run metrics"
    )
    parser.add_argument(
        "run_dirs", nargs="+", help="run directories or a parent directory"
    )
    parser.add_argument("--out", default=None, help="optional CSV output path")
    args = parser.parse_args()

    run_dirs: set[Path] = set()
    for raw in args.run_dirs:
        path = Path(raw)
        if (path / "metrics.csv").exists():
            run_dirs.add(path)
        else:
            run_dirs.update(
                child.parent for child in path.glob("**/metrics.csv") if child.is_file()
            )

    rows = [
        row
        for run_dir in sorted(run_dirs)
        if (row := summarize_run(run_dir)) is not None
    ]
    if not rows:
        raise SystemExit("no metrics.csv files found")

    frame = pd.DataFrame(rows)
    columns = [column for column in SUMMARY_COLUMNS if column in frame.columns]
    frame = frame[columns].sort_values(["val_loss", "loss"], na_position="last")
    print(frame.to_string(index=False))
    if args.out is not None:
        frame.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()

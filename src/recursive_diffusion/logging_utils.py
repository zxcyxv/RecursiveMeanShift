from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch


class ExperimentLogger:
    def __init__(
        self, output_dir: str | Path, *, enable_tensorboard: bool = True
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.output_dir / "metrics.jsonl"
        self.csv_path = self.output_dir / "metrics.csv"
        self.rows: list[dict[str, float | int | str]] = []
        self.fieldnames: list[str] = []
        self.writer = None
        if enable_tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(self.output_dir / "tb"))

    def write_config(self, config: dict[str, Any]) -> None:
        with (self.output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)

    def log(self, step: int, metrics: dict[str, float | int | str]) -> None:
        row: dict[str, float | int | str] = {"step": step, **metrics}
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

        self.rows.append(row)
        self._write_csv(row)
        if self.writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(key, value, step)

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        step: int,
        *,
        filename: str = "checkpoint.pt",
    ) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
            },
            self.output_dir / filename,
        )

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()

    def _write_csv(self, row: dict[str, float | int | str]) -> None:
        new_keys = [key for key in row if key not in self.fieldnames]
        if new_keys:
            self.fieldnames.extend(new_keys)
            self._rewrite_csv()
            return
        with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            writer.writerow(row)

    def _rewrite_csv(self) -> None:
        with self.csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            writer.writeheader()
            for row in self.rows:
                writer.writerow(row)

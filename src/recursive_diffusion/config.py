from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]


AttentionVariant = Literal[
    "vanilla",
    "qk_norm",
    "qk_rms_norm",
    "shared_qk",
    "mean_shift",
    "mean_shift_direct",
    "two_attn_qk_norm",
    "two_attn_qk_rms_norm",
]
MeanShiftGeometry = Literal["strict", "separate"]
MeanShiftNorm = Literal["l2", "rms"]
MeanShiftL2Scale = Literal["none", "learnable_per_dim"]
MeanShiftL2ScaleInit = Literal["unit", "sqrt_d_head"]
MeanShiftL2Temperature = Literal["beta", "rms"]
ScalarParamType = Literal["fixed", "learnable_scalar", "learnable_per_head"]
DiagonalPolicy = Literal[
    "self_allowed",
    "recurrence_self_masked",
    "all_self_masked",
    "diagonal_penalty",
]
SyntheticTask = Literal["random_lm", "copy", "associative_recall"]


def dataclass_field(factory: type[Any]) -> Any:
    return field(default_factory=factory)


@dataclass(slots=True)
class ModelConfig:
    vocab_size: int = 50304
    context_length: int = 256
    d_model: int = 384
    n_layer: int = 6
    n_head: int = 6
    dropout: float = 0.1
    attention_variant: AttentionVariant = "vanilla"
    position_encoding: Literal["learned_absolute"] = "learned_absolute"
    tie_embeddings: bool = True

    # Mean-shift / QK-Norm controls.
    ms_T: int = 1
    mean_shift_geometry: MeanShiftGeometry = "strict"
    mean_shift_norm: MeanShiftNorm = "l2"
    mean_shift_rms_affine: bool = True
    mean_shift_l2_scale: MeanShiftL2Scale = "none"
    mean_shift_l2_scale_init: MeanShiftL2ScaleInit = "unit"
    mean_shift_l2_temperature: MeanShiftL2Temperature = "beta"
    eta_type: ScalarParamType = "learnable_per_head"
    eta_init: float = 0.5
    beta_type: ScalarParamType = "learnable_per_head"
    beta_init: float = 1.0
    beta_min: float = 1e-4
    beta_cap: float | None = 32.0
    diagonal_policy: DiagonalPolicy = "self_allowed"
    diagonal_penalty: float = 1.0
    retrieval_normalize_z: bool = False
    eps: float = 1e-6

    @property
    def d_head(self) -> int:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        return self.d_model // self.n_head


@dataclass(slots=True)
class TrainConfig:
    batch_size: int = 16
    steps: int = 200
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"
    log_interval: int = 10
    output_dir: str = "runs/dev"
    log_tensorboard: bool = True
    save_checkpoint: bool = True
    val_interval: int = 100
    val_batches: int = 8
    resume_from: str | None = None
    log_grad_norms: bool = True


@dataclass(slots=True)
class DataConfig:
    source: Literal["synthetic", "hf_text"] = "synthetic"
    task: SyntheticTask = "random_lm"
    fixed_batch: bool = True
    dataset_name: str = "Salesforce/wikitext"
    dataset_config_name: str | None = "wikitext-2-raw-v1"
    train_split: str = "train"
    val_split: str = "validation"
    text_column: str = "text"
    tokenizer_name: str = "gpt2"
    max_train_tokens: int = 2_000_000
    max_val_tokens: int = 200_000
    val_token_offset: int | None = None
    min_text_chars: int = 1
    streaming: bool = False
    token_cache_dir: str | None = None


@dataclass(slots=True)
class ExperimentConfig:
    name: str = "dev"
    model: ModelConfig = dataclass_field(ModelConfig)
    train: TrainConfig = dataclass_field(TrainConfig)
    data: DataConfig = dataclass_field(DataConfig)


def dataclass_from_dict(cls: type[Any], values: dict[str, Any] | None) -> Any:
    if values is None:
        values = {}
    allowed = {field.name for field in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        unknown_keys = ", ".join(sorted(unknown))
        raise ValueError(f"unknown keys for {cls.__name__}: {unknown_keys}")
    return cls(**values)


def experiment_config_from_dict(values: dict[str, Any]) -> ExperimentConfig:
    name = values.get("name", "dev")
    model = dataclass_from_dict(ModelConfig, values.get("model"))
    train = dataclass_from_dict(TrainConfig, values.get("train"))
    data = dataclass_from_dict(DataConfig, values.get("data"))
    known = {"name", "model", "train", "data"}
    unknown = set(values) - known
    if unknown:
        unknown_keys = ", ".join(sorted(unknown))
        raise ValueError(f"unknown experiment config keys: {unknown_keys}")
    return ExperimentConfig(name=name, model=model, train=train, data=data)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("experiment config must be a mapping")
    return experiment_config_from_dict(raw)


def config_to_dict(config: Any) -> dict[str, Any]:
    if not is_dataclass(config):
        raise TypeError("config_to_dict expects a dataclass instance")
    return asdict(config)  # type: ignore[arg-type]

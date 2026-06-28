from __future__ import annotations

import pytest
import torch

from recursive_diffusion.attention import MeanShiftSelfAttention, SharedQKSelfAttention
from recursive_diffusion.config import ModelConfig, load_experiment_config
from recursive_diffusion.model import GPTLanguageModel
from recursive_diffusion.utils import attention_calls_per_block, causal_mask


def tiny_config(variant: str, **overrides: object) -> ModelConfig:
    values = {
        "vocab_size": 64,
        "context_length": 8,
        "d_model": 16,
        "n_layer": 1,
        "n_head": 4,
        "dropout": 0.0,
        "attention_variant": variant,
        "beta_type": "fixed",
        "eta_type": "fixed",
        "eta_init": 0.5,
        "beta_init": 1.0,
        "beta_cap": 32.0,
    }
    values.update(overrides)
    return ModelConfig(**values)


@pytest.mark.parametrize(
    "variant",
    [
        "vanilla",
        "qk_norm",
        "qk_rms_norm",
        "shared_qk",
        "mean_shift",
        "mean_shift_direct",
        "two_attn_qk_norm",
        "two_attn_qk_rms_norm",
    ],
)
def test_model_forward_shapes(variant: str) -> None:
    cfg = tiny_config(variant, ms_T=1)
    model = GPTLanguageModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.context_length))

    logits, loss, metrics = model(idx, targets=idx, return_metrics=True)

    assert logits.shape == (2, cfg.context_length, cfg.vocab_size)
    assert loss is not None
    assert torch.isfinite(loss)
    assert "layer_0" in metrics


def test_two_attention_control_reports_two_attention_metrics() -> None:
    cfg = tiny_config("two_attn_qk_norm")
    model = GPTLanguageModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.context_length))

    _, loss, metrics = model(idx, targets=idx, return_metrics=True)

    assert loss is not None
    assert attention_calls_per_block(cfg) == 2
    assert "attn_1" in metrics["layer_0"]
    assert "attn_2" in metrics["layer_0"]


def test_causal_mask_blocks_future_tokens() -> None:
    mask = causal_mask(4, torch.device("cpu"), torch.float32)

    assert mask.shape == (1, 1, 4, 4)
    assert mask[0, 0, 0, 0] == 0
    assert mask[0, 0, 3, 0] == 0
    assert torch.isneginf(mask[0, 0, 0, 1])
    assert torch.isneginf(mask[0, 0, 1, 3])


def test_mean_shift_t0_matches_shared_qk_retrieval_only() -> None:
    shared_cfg = tiny_config("shared_qk")
    ms_cfg = tiny_config("mean_shift", ms_T=0, mean_shift_geometry="strict")
    shared = SharedQKSelfAttention(shared_cfg)
    mean_shift = MeanShiftSelfAttention(ms_cfg)

    mean_shift.geometry_proj.load_state_dict(shared.geometry_proj.state_dict())
    mean_shift.content_proj.load_state_dict(shared.content_proj.state_dict())
    mean_shift.out_proj.load_state_dict(shared.out_proj.state_dict())
    mean_shift.beta_r.load_state_dict(shared.beta_r.state_dict())

    x = torch.randn(2, shared_cfg.context_length, shared_cfg.d_model)
    mask = causal_mask(shared_cfg.context_length, torch.device("cpu"), torch.float32)

    shared_out, _ = shared(x, mask, return_metrics=False)
    mean_shift_out, _ = mean_shift(x, mask, return_metrics=False)

    assert torch.allclose(shared_out, mean_shift_out, atol=1e-6)


def test_eta_zero_matches_no_refinement() -> None:
    cfg_t0 = tiny_config("mean_shift", ms_T=0, eta_init=0.0)
    cfg_t2 = tiny_config("mean_shift", ms_T=2, eta_init=0.0)
    base = MeanShiftSelfAttention(cfg_t0)
    refined = MeanShiftSelfAttention(cfg_t2)
    refined.load_state_dict(base.state_dict())

    x = torch.randn(2, cfg_t0.context_length, cfg_t0.d_model)
    mask = causal_mask(cfg_t0.context_length, torch.device("cpu"), torch.float32)

    base_out, _ = base(x, mask, return_metrics=False)
    refined_out, _ = refined(x, mask, return_metrics=False)

    assert torch.allclose(base_out, refined_out, atol=1e-6)


def test_mean_shift_parameters_receive_gradients() -> None:
    cfg = tiny_config(
        "mean_shift",
        ms_T=2,
        mean_shift_geometry="separate",
        eta_type="learnable_per_head",
        beta_type="learnable_per_head",
    )
    model = GPTLanguageModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.context_length))
    _, loss, _ = model(idx, targets=idx, return_metrics=True)
    assert loss is not None
    loss.backward()

    missing = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is None
    ]
    assert missing == []


def test_mean_shift_direct_has_no_content_retrieval_parameters() -> None:
    cfg = tiny_config(
        "mean_shift_direct",
        ms_T=2,
        mean_shift_geometry="strict",
        mean_shift_norm="rms",
        eta_type="learnable_per_head",
        beta_type="learnable_per_head",
    )
    model = GPTLanguageModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.context_length))
    _, loss, metrics = model(idx, targets=idx, return_metrics=True)
    assert loss is not None
    loss.backward()

    names = {name for name, _ in model.named_parameters()}
    assert not any("content_proj" in name for name in names)
    assert not any("beta_r" in name for name in names)
    assert "direct_output_norm" in metrics["layer_0"]

    missing = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is None
    ]
    assert missing == []


def test_mean_shift_l2_learnable_scale_receives_gradients() -> None:
    cfg = tiny_config(
        "mean_shift",
        ms_T=1,
        mean_shift_geometry="strict",
        mean_shift_norm="l2",
        mean_shift_l2_scale="learnable_per_dim",
        eta_type="learnable_per_head",
        beta_type="learnable_per_head",
    )
    model = GPTLanguageModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.context_length))
    _, loss, _ = model(idx, targets=idx, return_metrics=True)
    assert loss is not None
    loss.backward()

    scale = model.blocks[0].attn.geometry_l2_scale
    assert scale.grad is not None
    assert torch.isfinite(scale.grad).all()


def test_mean_shift_l2_sqrtd_scale_uses_rms_temperature() -> None:
    cfg = tiny_config(
        "mean_shift",
        mean_shift_geometry="strict",
        mean_shift_norm="l2",
        mean_shift_l2_scale="learnable_per_dim",
        mean_shift_l2_scale_init="sqrt_d_head",
        mean_shift_l2_temperature="rms",
    )
    attn = MeanShiftSelfAttention(cfg)
    beta = torch.ones(1, cfg.n_head, 1, 1)

    assert torch.allclose(
        attn.geometry_l2_scale,
        torch.full_like(attn.geometry_l2_scale, cfg.d_head**0.5),
    )
    assert torch.allclose(attn._temperature(beta), beta * cfg.d_head**-0.5)


def test_mean_shift_rms_without_affine_has_no_norm_weight() -> None:
    cfg = tiny_config(
        "mean_shift",
        mean_shift_geometry="strict",
        mean_shift_norm="rms",
        mean_shift_rms_affine=False,
    )
    attn = MeanShiftSelfAttention(cfg)

    assert (
        not hasattr(attn.geometry_norm, "weight") or attn.geometry_norm.weight is None
    )


def test_load_experiment_config() -> None:
    config = load_experiment_config("configs/sanity/mean_shift_t1_overfit.yaml")

    assert config.name == "mean_shift_t1_overfit"
    assert config.model.attention_variant == "mean_shift"
    assert config.model.ms_T == 1
    assert config.data.fixed_batch is True


@pytest.mark.parametrize(
    "path",
    [
        "configs/screening/wikitext2_two_attn_qk_norm_tiny.yaml",
        "configs/screening/wikitext2_mean_shift_t2_tiny.yaml",
        "configs/screening/wikitext2_mean_shift_separate_qk_t1_tiny.yaml",
        "configs/phase_a/wikitext2_vanilla_5k.yaml",
        "configs/phase_a/wikitext2_qk_norm_5k.yaml",
        "configs/phase_a/wikitext2_qk_rms_norm_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_t1_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_t2_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_direct_rms_t1_recurrence_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_direct_rms_t2_recurrence_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_l2_t1_recurrence_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_l2_t2_recurrence_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_rms_t1_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_rms_t2_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_rms_t1_recurrence_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_rms_t2_recurrence_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_rms_no_affine_t2_recurrence_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_l2_scaled_t2_recurrence_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_l2_scaled_sqrtd_t2_recurrence_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_rms_t2_recurrence_mask_retrieval_norm_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_rms_t1_all_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_strict_rms_t2_all_mask_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_separate_t1_5k.yaml",
        "configs/phase_a/wikitext2_mean_shift_separate_t2_5k.yaml",
        "configs/phase_a/wikitext2_two_attn_qk_norm_5k.yaml",
        "configs/phase_a/wikitext2_two_attn_qk_rms_norm_5k.yaml",
    ],
)
def test_load_screening_configs(path: str) -> None:
    config = load_experiment_config(path)

    assert config.data.source == "hf_text"
    assert config.data.tokenizer_name == "hf:gpt2"
    assert config.model.context_length == 128

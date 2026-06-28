# Recursive Diffusion

Implementation scaffold for the mean-shift attention workflow in
`mean_shift_attention_experiment_workflow.md`.

The current code covers the Stage 0/1 foundation:

- GPT-2 style decoder-only language model with Pre-LN blocks.
- Vanilla GPT-2 attention.
- QK-Norm attention with learnable/capped beta.
- Shared-QK retrieval-only attention.
- Strict and separate-QK mean-shift attention.
- Compute-matched `two_attn_qk_norm` control block.
- Mean-shift metrics: energy, delta energy, displacement, attention entropy,
  retrieval entropy, diagonal mass, eta, beta_m, beta_r.
- Synthetic single-batch overfit runner.
- YAML experiment configs with CSV/JSONL/TensorBoard logging.
- Unit tests for shape, causal mask, T=0 equivalence, eta=0 equivalence, and
  gradient flow.

## Setup

```bash
uv sync
```

PyTorch is pinned to 2.8.0 in `pyproject.toml`.

## Tests

```bash
uv run pytest -q
uv run ruff check src tests
```

## Tiny overfit sanity check

```bash
uv run recursive-diffusion overfit \
  --variant mean_shift \
  --context-length 64 \
  --d-model 128 \
  --n-layer 2 \
  --n-head 4 \
  --batch-size 16 \
  --steps 200 \
  --device auto
```

Other variants:

```bash
uv run recursive-diffusion overfit --variant vanilla
uv run recursive-diffusion overfit --variant qk_norm
uv run recursive-diffusion overfit --variant shared_qk
uv run recursive-diffusion overfit --variant mean_shift --mean-shift-geometry separate
```

## YAML experiment runner

Quick smoke test:

```bash
uv run recursive-diffusion run --config configs/sanity/smoke_mean_shift.yaml
```

Stage 1 sanity configs:

```bash
uv run recursive-diffusion run --config configs/sanity/vanilla_overfit.yaml
uv run recursive-diffusion run --config configs/sanity/qk_norm_overfit.yaml
uv run recursive-diffusion run --config configs/sanity/mean_shift_t1_overfit.yaml
uv run recursive-diffusion run --config configs/sanity/mean_shift_t2_overfit.yaml
```

WikiText-2 tiny screening:

```bash
uv run recursive-diffusion run --config configs/screening/wikitext2_vanilla_tiny.yaml
uv run recursive-diffusion run --config configs/screening/wikitext2_qk_norm_tiny.yaml
uv run recursive-diffusion run --config configs/screening/wikitext2_mean_shift_t1_tiny.yaml
uv run recursive-diffusion run --config configs/screening/wikitext2_mean_shift_t2_tiny.yaml
uv run recursive-diffusion run --config configs/screening/wikitext2_mean_shift_separate_qk_t1_tiny.yaml
```

Summarize completed runs:

```bash
uv run python scripts/summarize_runs.py runs/screening
```

Phase A longer WikiText-2 runs:

```bash
uv run recursive-diffusion run --config configs/phase_a/wikitext2_vanilla_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_qk_norm_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_qk_rms_norm_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_t1_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_t2_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_l2_t1_recurrence_mask_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_l2_t2_recurrence_mask_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_rms_t1_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_rms_t2_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_rms_t1_recurrence_mask_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_rms_t2_recurrence_mask_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_rms_t1_all_mask_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_strict_rms_t2_all_mask_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_separate_t1_5k.yaml
uv run recursive-diffusion run --config configs/phase_a/wikitext2_mean_shift_separate_t2_5k.yaml
```

Summarize Phase A:

```bash
uv run python scripts/summarize_runs.py runs/phase_a
```

Each run writes:

- `config.json`
- `metrics.csv`
- `metrics.jsonl`
- `tb/` TensorBoard logs when enabled
- `checkpoint.pt` when enabled

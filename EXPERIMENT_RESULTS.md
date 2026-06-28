# Recursive Diffusion Experiment Results

Last updated: 2026-06-28

This note summarizes the current implementation state, completed experiments, and the main interpretation so far. The raw logs remain under `runs/`, and the exact configs remain under `configs/`.

## Goal

The original research question was whether a tied geometry branch,

```text
Q = K = G
```

combined with mean-shift recurrence can make token representations self-organize into useful sentence-internal clusters, improving later layers and language modeling.

The most important distinction discovered so far is:

```text
retrieval mean-shift:
  Z^T is used only as a refined query for retrieving content C

direct-Z mean-shift:
  Z^T itself is written to the residual stream
```

The first is closer to query refinement. The second tests the stronger "self-organizing representation" idea, but currently performs poorly.

## Implemented Variants

- `vanilla`
- `qk_norm`: L2 QK norm with learnable beta
- `qk_rms_norm`: modern RMS-normalized Q/K baseline
- `shared_qk`
- `mean_shift`: retrieval-style mean-shift with final `B C`
- `mean_shift_direct`: direct-Z output without final retrieval attention
- `two_attn_qk_norm` and `two_attn_qk_rms_norm` exist but are no longer a priority

Mean-shift options implemented:

- strict vs separate geometry
- L2 vs RMS geometry normalization
- RMS affine on/off
- L2 learnable per-dim scale
- L2 sqrt-d initialization with RMS-style temperature
- diagonal policies: `self_allowed`, `recurrence_self_masked`, `all_self_masked`, `diagonal_penalty`
- optional retrieval normalization

## Phase A Setup

Most completed experiments use:

```text
dataset: Salesforce/wikitext / wikitext-2-raw-v1
tokenizer: hf:gpt2
model: ~6.8M parameters
context: 128
batch: 8
steps: 5000
train tokens: 5.12M
```

This is a small screening scale. It is useful for eliminating bad variants, not for a final claim.

## 3-Seed Results

Command:

```bash
uv run python scripts/aggregate_runs.py runs/phase_a
```

Current 3-seed means:

| Family | n | Val Loss Mean | Val Loss Std | FLOPs/token | Tokens/sec Mean |
|---|---:|---:|---:|---:|---:|
| `qk_rms_norm` | 3 | 5.691924 | 0.040159 | 851,968 | 164,932 |
| `vanilla` | 3 | 5.694513 | 0.038079 | 851,968 | 156,684 |
| `mean_shift strict rms T2 recurrence_self_masked` | 3 | 5.733748 | 0.019309 | 1,048,576 | 94,910 |
| `mean_shift strict rms T3 recurrence_self_masked` | 3 | 5.735265 | 0.015705 | 1,179,648 | 91,105 |
| `mean_shift strict rms T1 recurrence_self_masked` | 3 | 5.765180 | 0.017667 | 917,504 | 83,051 |

Interpretation:

- The initial single-seed win of `mean_shift strict rms T2 recurrence_self_masked` did not survive seed averaging.
- `qk_rms_norm` and `vanilla` are the best Phase A variants by mean validation loss.
- `T=3` does not improve over `T=2`.
- Retrieval-style mean-shift is also more expensive than the baselines, so the current Phase A result is unfavorable.

## Important Single-Seed Ablations

| Variant | Val Loss | Notes |
|---|---:|---|
| `mean_shift strict rms T2 recurrence_self_masked` | 5.711821 | Best single-seed mean-shift result, but seed artifact likely |
| `mean_shift strict rms T2 recurrence_self_masked retrieval_norm` | 5.722462 | Slightly worse than best; final unnormalized `Z` helps somewhat |
| `mean_shift strict rms T2 no_affine recurrence_self_masked` | 5.743125 | Removing RMS affine hurts |
| `mean_shift strict l2 scaled sqrt_d T2 recurrence_self_masked` | 5.742384 | Matching RMS-like radius/temperature did not rescue L2 |
| `mean_shift strict l2 scaled unit T2 recurrence_self_masked` | 5.751738 | Learnable L2 scale helps but remains below baseline |
| `mean_shift strict rms T2 self_allowed` | 5.767106 | Self diagonal collapse hurts |
| `mean_shift separate T1/T2 self_allowed` | 5.793146 / 5.805112 | Separate Q/K was weak at this scale |

Interpretation:

- The best mean-shift result depends strongly on `RMS affine + recurrence self-mask`.
- L2 variants did not become competitive even after scale/temperature matching.
- Self diagonal masking is necessary for RMS tied geometry, but not sufficient for a robust win.

## Direct-Z Experiment

Motivation:

The retrieval-style architecture uses `Z^T` only to retrieve content:

```text
R = softmax(Z^T P^T) C
H_next = H + W_O R
```

This may not implement the intended self-organizing representation. Direct-Z tests:

```text
H_next = H + W_O Z^T
```

Results:

| Variant | Val Loss | FLOPs/token | Tokens/sec |
|---|---:|---:|---:|
| `mean_shift_direct strict rms T1 recurrence_self_masked` | 5.871553 | 720,896 | 113,333 |
| `mean_shift_direct strict rms T2 recurrence_self_masked` | 5.844232 | 851,968 | 109,890 |

Interpretation:

- Direct-Z is much worse than both `vanilla` and `qk_rms_norm`.
- Writing geometry state directly to the residual stream loses too much content information.
- This suggests content/geometry separation is important.
- However, retrieval-style mean-shift may still be too query-refinement-like to realize the original representation self-organization idea.

## Gradient And Geometry Findings

Checkpoint audit showed:

| Condition | `W_G` Grad | `p_norm` | Displacement | Recurrence Diag Gap | Retrieval Diag Gap |
|---|---:|---:|---:|---:|---:|
| L2 self allowed | 0.057 | 1.00 | 0.38 | 1.50 | 0.90 |
| L2 recurrence mask | 0.071 | 1.00 | 0.38 | 1.69 | 0.91 |
| RMS self allowed | 0.184 | 5.34 | 0.71 | 7.85 | 6.09 |
| RMS recurrence mask | 0.249 | 4.73 | 1.90 | 4.16 | 2.01 |

Interpretation:

- L2 bounds geometry strongly and limits logit/radius dynamics.
- RMS geometry produces much larger geometry norms and stronger `W_G` gradients.
- RMS without a recurrence self-mask collapses toward self diagonal.
- Recurrence self-mask redirects the RMS geometry update away from direct self-copy.
- But this did not translate into a robust seed-averaged LM win.

## FLOPs Notes

For Phase A:

```text
vanilla / qk_rms_norm: 851,968 FLOPs/token
retrieval mean_shift T=1: 917,504 FLOPs/token
retrieval mean_shift T=2: 1,048,576 FLOPs/token
retrieval mean_shift T=3: 1,179,648 FLOPs/token
direct-Z T=1: 720,896 FLOPs/token
direct-Z T=2: 851,968 FLOPs/token
```

For Stage 3 33M FineWeb configs:

| Variant | Params | Attention Calls | FLOPs/token |
|---|---:|---:|---:|
| vanilla | 33.71M | 1 | 32.24M |
| qk_rms_norm | 33.71M | 1 | 32.24M |
| retrieval mean_shift T=2 | 32.53M | 3 | 42.47M |
| direct-Z mean_shift T=1 | 31.34M | 1 | 27.53M |
| direct-Z mean_shift T=2 | 31.34M | 2 | 33.82M |

Direct-Z was computationally attractive, but the Phase A loss was too poor.

## nGPT Scale Comparison

The local nGPT paper (`2410.01131v2.pdf`) uses much larger experiments:

```text
nGPT ablation scale:
  ~0.5B params
  context 1k
  100k iterations
  ~52B tokens

nGPT main scale:
  0.5B to 1B params
  context 1k / 4k / 8k
  tens to hundreds of billions of tokens
  64 A100 GPUs
```

Compared with current Phase A:

```text
params: ~0.5B / 6.8M ~= 73x
tokens: 52B / 5.12M ~= 10,000x
context: 1024 / 128 = 8x
```

FineWeb alone does not make the experiment nGPT-scale. The actual trained token budget matters.

## Stage 3 Prepared But Not Completed

FineWeb configs have been prepared for:

```text
dataset: HuggingFaceFW/fineweb / sample-10BT
model: ~33M params
context: 512
batch: 32
steps: 3052
train tokens: ~50M
val tokens: 2M
```

Configs:

```text
configs/stage3/fineweb_33m_vanilla_50m.yaml
configs/stage3/fineweb_33m_qk_rms_norm_50m.yaml
configs/stage3/fineweb_33m_mean_shift_rms_t2_50m.yaml
configs/stage3/fineweb_33m_mean_shift_rms_t3_50m.yaml
configs/stage3/fineweb_33m_mean_shift_direct_rms_t1_50m.yaml
configs/stage3/fineweb_33m_mean_shift_direct_rms_t2_50m.yaml
```

There are also short VRAM/data probe configs:

```text
configs/stage3/fineweb_33m_mean_shift_rms_t2_probe_b32.yaml
configs/stage3/fineweb_33m_mean_shift_rms_t2_probe_b64.yaml
```

FineWeb uses `streaming: true` and token cache under:

```text
.hf_cache/tokenized/
```

## Current Conclusion

The current evidence does not support a strong claim that the implemented retrieval-style mean-shift improves language modeling.

The strongest current conclusions are:

1. `qk_rms_norm` and `vanilla` are stronger than all completed mean-shift variants on 3-seed WikiText-2 Phase A.
2. Retrieval-style mean-shift can produce attractive single-seed results, but this did not replicate across seeds.
3. `T=3` does not show stable improvement over `T=2`.
4. Direct-Z is a poor residual payload, suggesting that geometry state alone does not carry enough content.
5. The current retrieval-style architecture may not fully implement the intended "sentence-internal self-organizing representation" mechanism; it mostly acts as refined-query retrieval.

## Recommended Next Steps

Short-term:

1. Do not spend more runs on L2/RMS normalization ablations.
2. Treat direct-Z as failed unless a new content-preserving version is introduced.
3. If running Stage 3, prioritize:

```text
vanilla
qk_rms_norm
retrieval mean_shift T=2
```

but interpret any mean-shift result cautiously because Phase A seed averages are negative.

Architecture direction:

The most plausible next variant is a hybrid that preserves content and also passes geometry structure forward:

```text
R = B C
G = Z^T
H_next = H + W_O concat(R, G)
```

This would test the original self-organization idea better than pure retrieval mean-shift while avoiding direct-Z's content bottleneck.

Useful commands:

```bash
uv run python scripts/summarize_runs.py runs/phase_a
uv run python scripts/aggregate_runs.py runs/phase_a
uv run tensorboard --logdir runs/phase_a
```


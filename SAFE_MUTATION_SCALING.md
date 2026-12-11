# Safe Mutation Scaling for EGGROLL

*Author: Jahnavi Ravipudi (jr84@illinois.edu). Part of the team project "Classical Evolutionary Approaches For Modern LLMs".*

This page explains the safe mutation scaling (SMS) part of the repository: what it does, where the code is, how to
reproduce every result in the report, and where the raw results are stored.

## 1. The idea in one paragraph

EGGROLL mutates every weight matrix with the same noise size σ: member *i* evaluates
`W + σ/√r · A_i B_iᵀ`. But the layers of a pretrained LLM are not equally fragile. SMS measures how sensitive each
layer is **once, before training**, using forward passes only, and gives each layer a multiplier `m_l`:
fragile layers get smaller mutations, robust layers get larger ones. The multipliers average to 1 (weighted by layer
size), so the total amount of noise is unchanged. Member *i* evaluates `W_l + m_l · σ/√r · A_i B_iᵀ`, and the update
of layer *l* is multiplied by the same `m_l`. With every `m_l = 1` it is exactly EGGROLL. The perturbation stays
low-rank, needs no gradients, and adds no memory.

```
1. Probe (once):   for each layer l: perturb only l, measure RMS change of the output logits / σ  ->  s_l
2. Multipliers:    m_l ∝ s_l^(-α), clipped to [0.1, 10], parameter-weighted mean = 1
3. Train:          normal EGGROLL, but layer l uses noise σ·m_l and update η·m_l
```

**Column scaling** (optional) applies the same idea inside a layer: input feature *j* gets a factor
`c_j ∝ rms(activation_j)^(-α)`, normalised so the layer's total output change is unchanged. Because
`(A Bᵀ) diag(c) = A (diag(c) B)ᵀ`, the noise is still rank *r*. Per-weight scaling is not supported: a different
factor for every weight makes the noise full-rank, which removes EGGROLL's memory savings.

## 2. Where the code is

All SMS code is new; the shared EGGROLL code under `src/egg/es/` is unchanged.

| File | What it contains |
|---|---|
| `src/egg/sms.py` | The method. `SensitivityProbe` (step 1), `compute_multipliers` (step 2), `SafeLowRankPerturbation` and `SafeSGDUpdate` (step 3, drop-in replacements for EGGROLL's perturbation and update stages), `SafeEggrollES` (ties them together), column scaling (`activation_rms`, `compute_column_scales`), and `sweep_metrics`. |
| `scripts/sanity_eval.py` | Accuracy of the unmutated model at 64/128/256/384 new tokens (chooses the token budget). |
| `scripts/probe_check.py` | Checks that the probe is trustworthy: seed stability, linearity, spread before/after scaling. |
| `scripts/sigma_sweep.py` | Experiment A, no training: accuracy of 64 mutated copies at each σ, for each method. |
| `scripts/train_sms.py` | Experiment B: training with `--mode base` (EGGROLL) or `--mode sms`. |
| `scripts/analyze.py` | Tables, figures and paired statistics (bootstrap interval, McNemar) from the logs. |
| `runpod/setup.sh`, `runpod/run.sh` | One-command setup and staged runs on a GPU pod. See `RUNPOD.md`. |
| `src/egg/patches/qwen3_5.py` | 5-line fix so the Qwen3.5 linear-attention patch works with newer `transformers` (grouped value heads). |
| `tests/test_sms.py` | 12 CPU unit tests: multipliers, the scaled hook matches the formula, update scaling, column scaling, a small end-to-end learning check. |

## 3. How to reproduce

Requirements: one GPU with 48 GB (we used an NVIDIA L40S on RunPod), Python 3.10+, PyTorch 2.x.

```bash
pip install -e .                    # or: bash runpod/setup.sh  (installs packages, downloads model + GSM8K, runs tests)
python -m pytest -q tests           # 12 tests, CPU only

bash runpod/run.sh sanity           # token budget check                  -> logs/sanity.json
bash runpod/run.sh probe            # layer sensitivities + trust checks  -> logs/sens_cache.json, logs/probe_check.json
bash runpod/run.sh sweep            # Experiment A (base, layer α=0.5, layer α=1)
bash runpod/run.sh colsweep         # Experiment A: layer + column scaling
bash runpod/run.sh colonly          # Experiment A: column scaling only
bash runpod/run.sh train            # Experiment B: base vs SMS (α=0.5), seeds 0 1 2
bash runpod/run.sh analyze          # tables + figures                    -> logs/figs/
```

Default settings match the report: Qwen3.5-4B, population 32, 8 prompts per step, rank 1, σ = lr = 1e-3, 100 steps,
256 new tokens, greedy decoding, test on the first 200 GSM8K test questions every 20 steps. Every stage skips work that
is already finished, so it can be resumed. Timing on one L40S: probe ~6 min, each sweep cell ~6 min, each training run
~80 min.

## 4. Results (stored in `results/safe_mutation_scaling/`)

**Layers differ.** Sensitivity varies 24× across the 248 layers; the ranking is stable across probe seeds
(rank correlation 0.94); MLP projections are the most sensitive. Multipliers at α = 0.5 range from 0.55 to 2.7.

**Experiment A: accuracy of mutated models (no training), unmutated = 78.1%.**

| Method | σ = 1e-3 | 2e-3 | 3e-3 | 4e-3 |
|---|---|---|---|---|
| EGGROLL baseline | 77.3% | 60.9% | 5.7% | 0.2% |
| Layer scaling, α = 0.5 | 76.8% | 63.8% | **15.9%** | 0.5% |
| Layer scaling, α = 1 | 77.0% | 63.4% | **21.7%** | 0.8% |
| Layer + column, α = 0.5 | 76.9% | 59.3% | 7.9% | not run |
| Column only, α = 0.5 | 77.5% | 56.2% | 1.4% | 0.4% |

Layer scaling makes large mutations about 3× less damaging; column scaling does not help. At σ = 1e-3, where
training works, all methods are equally safe.

**Experiment B: GSM8K test accuracy after 100 steps (3 seeds, paired).**

| Method | Step 0 | Final | Population train reward (last 20 steps) |
|---|---|---|---|
| EGGROLL baseline | 73.5% | 81.0% ± 1.0 | 0.734 |
| Layer scaling, α = 0.5 | 73.5% | 81.5% ± 1.0 | 0.757 (higher in 3/3 seeds) |

Paired difference +0.5 points, 95% bootstrap interval [−3.0, +4.0]: no detectable difference. Mutations are safer,
but at the σ where EGGROLL learns there is little damage to prevent, so final accuracy is unchanged.

### Files

| File | Contents |
|---|---|
| `sanity.json` | Unmutated accuracy and cut-off rate at each token limit. |
| `probe_check.json`, `sens_cache.json` | Probe validation and the per-layer sensitivities used in training. |
| `sigma_sweep.json`, `sweep_table.csv`, `sweep_summary.txt` | Experiment A (base, layer α=0.5/1, layer + column). |
| `sweep_column_only.csv` | Experiment A, column only. Copied from the printed summary table of that run. |
| `train/{base,sms}_seed{0,1,2}_eval.json` | Per-question test results at every evaluation step. |
| `train/sms_seed*_report.json` | Per-layer sensitivity and multiplier used in each SMS run. |
| `train/*.log`, `train_summary.txt` | Training logs and the paired statistics. |
| `figures/sms_*.pdf` | The three figures in the report. |

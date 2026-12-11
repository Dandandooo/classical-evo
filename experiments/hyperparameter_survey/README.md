# EGGROLL hyperparameter survey

Part of *Classical Evolutionary Approaches for Modern LLMs*. Before testing any extension of EGGROLL we needed a
setting that actually trains a small model on GSM8K within our budget, and we wanted to know which of EGGROLL's
settings matter: population size `N`, problems per member per step `M`, rank `r`, noise scale `sigma` and learning
rate `lr`. The survey ran in three rounds, each planned from what the previous one showed. The setting it found is
also the baseline of the lexicase study (branch `lexicase-analysis`).

All runs: Qwen3.5-0.8B in float16, the 186 linear layers of the decoder blocks perturbed (0.50B parameters),
200 GSM8K training questions held out for validation (fixed permutation, seed 0), the full GSM8K test set
(1,319 questions), greedy decoding, reward 1 for a correct final number.

## Findings

1. **The model tolerates random mutations up to about `sigma = 1e-3`; twice that breaks it.** Mutated copies of
   the untrained model keep most of its accuracy at `1e-3` (15.8% against 18.8% on the probe prompts) and drop to
   1.8% at `2e-3`.
2. **Only some learning rates work, and the step-size rule says why.** Because the fitness weights are
   standardized, one step moves every weight by about `lr/sqrt(N)` (RMS) whether or not the rewards carry signal,
   and successive steps are close to independent, so the total drift grows like a random walk, `lr*sqrt(T/N)`.
   In all 18 round-2 runs with a constant learning rate the measured step was 0.99 to 1.08 times `lr/sqrt(N)` and
   the drift 0.95 to 1.02 times `step*sqrt(T)`. Runs whose drift stayed below about `1e-3` mostly improved; all
   eight runs at `1.9e-3` or more lost 15 to 27 validation points, close to where one random mutation breaks the
   model (figure below). The learning rate must be large enough to move the model in `T` steps but keep
   `lr*sqrt(T/N)` well under `1e-3`; that window moves with `N` and `T`. A cosine schedule helps by shrinking
   the late steps (38.5% against 30.0% at the same peak rate in round 2).
3. **Most of the early gains were about answer length.** At 256 tokens three quarters of the untrained model's
   answers were cut off. Gains tracked the drop in cut-off answers (r = 0.99 on test across the ten round-2
   selection runs, 0.77 on validation across all 19 round-2 runs). Raising the budget to 512 tokens alone takes
   the untrained model from 27.0% to 53.5% on validation, more than any training run gained.
4. **At 512 tokens rank makes no difference, in accuracy or in cost.** Ranks 1 to 32 all ended within about a
   point of rank 4 on test (all p >= 0.17), none beat the untrained model (54.0%) by more than half a point on
   average, and peak memory only grew from 9.76 to 10.07 GB. The large rank effects in rounds 1 and 2 were noise
   in single runs.

![Drift against change in validation accuracy](figures/survey_noise_drift.png)

## Rounds

| Round | Notebook | Setting | What it varied |
|---|---|---|---|
| 1 (pilot) | `notebooks/eggroll_lexicase_v1_pilot.ipynb` | N 32, M 4, r 1, sigma 2e-3, lr 1e-3, 40 steps, 256 tokens, 1 seed, last checkpoint | sigma, lr, N x M split, rank; then 60-step selection runs at N 16, lr 1e-3 |
| 2 | `notebooks/eggroll_lexicase_v2.ipynb` | N 32, M 4, r 1, sigma 1e-3, lr 5e-4, 40 steps, 256 tokens, 1 seed, best validation checkpoint, drift logged | sigma, lr, cosine schedule, N x M split, rank; mutation probe |
| 3 | `notebooks/eggroll_lexicase_v3.ipynb` | N 16, M 16, sigma 1e-3, lr 3.54e-4, 40 steps, 512 tokens, 3 seeds, validation every 5 steps | rank 1, 2, 4, 8, 16, 32; time and memory per rank; token budget |

Round 3's learning rate is `5e-4 * sqrt(16/32)`: it keeps the step size of the stable round-2 setting.

## Results

### Round 1: most runs got worse (validation, %, untrained 26.5)

| Setting | Best | Final | Predicted drift (1e-3) |
|---|---|---|---|
| reference (sigma 2e-3, lr 1e-3) | 32.5 | 32.5 | 1.12 |
| sigma 1e-3 | 37.0 | 37.0 | 1.12 |
| sigma 4e-3 | 26.5 | 25.0 | 1.12 |
| lr 5e-4 | 29.5 | 27.0 | 0.56 |
| lr 2e-3 | 23.5 | 6.0 | 2.24 |
| lr 4e-3 | 4.0 | 0.0 | 4.47 |
| 16 x 8 | 27.5 | 18.5 | 1.58 |
| 64 x 2 | 24.5 | 21.0 | 0.79 |
| rank 4 | 25.0 | 21.0 | 1.12 |

The six 60-step selection runs (N 16, lr 1e-3, predicted drift 1.9e-3) all collapsed: test accuracy fell from
23.3% to between 5.4% and 8.9%, although validation had risen first (to 43% in one run).

### Mutation probe (round 2; 32 rank-1 mutations of the untrained model, 16 prompts, 256 tokens)

| sigma | 2.5e-4 | 5e-4 | 1e-3 | 2e-3 | 4e-3 |
|---|---|---|---|---|---|
| mean accuracy of mutated copies (%) | 19.7 | 17.8 | 15.8 | 1.8 | 0.4 |

Unmutated model on the same prompts: 18.8%.

### Round 2 (validation, %, untrained 27.0)

| Setting | Best | Final | Drift (1e-3) |
|---|---|---|---|
| reference (sigma 1e-3, lr 5e-4) | 33.5 | 33.5 | 0.59 |
| sigma 5e-4 | 35.0 | 35.0 | 0.58 |
| sigma 2e-3 | 27.5 | 25.5 | 0.54 |
| lr 2.5e-4 | 33.5 | 33.5 | 0.30 |
| lr 1e-3 | 33.5 | 30.0 | 1.14 |
| lr 1e-3, cosine | 38.5 | 38.5 | 0.72 |
| 16 x 8 | 42.0 | 42.0 | 0.86 |
| 64 x 2 | 31.5 | 31.5 | 0.40 |
| rank 4 | 43.0 | 40.5 | 0.59 |

Single runs: the standard error of a gain on 200 validation questions is about 3.3 points.

### Token budget (untrained model, %)

| Split | Tokens | Accuracy | Cut off | Correct if finished | Correct if cut off |
|---|---|---|---|---|---|
| val | 256 | 27.0 | 75.5 | 75.5 | 11.3 |
| val | 512 | 53.5 | 18.0 | 64.0 | 5.6 |
| val | 1024 | 56.0 | 9.5 | 60.8 | 10.5 |
| test | 512 | 54.0 | 18.4 | 64.4 | 7.4 |

### Round 3: rank survey (512 tokens, 3 seeds; untrained model 54.0% on test)

| Rank | Test (%) | vs. rank 4 | p | Steps to +5 val | s/step (one run) | Peak GB | Noise MB |
|---|---|---|---|---|---|---|---|
| 1 | 53.8 +- 1.8 | +0.4 | 0.61 | 8 | 71* | 9.76 | 10 |
| 2 | 53.3 +- 0.7 | -0.1 | 0.97 | 18 | 55 | 9.77 | 21 |
| 4 | 53.3 +- 0.2 | | | 22 | 57 | 9.79 | 41 |
| 8 | 52.2 +- 1.6 | -1.1 | 0.17 | 12 | 55 | 9.83 | 83 |
| 16 | 54.3 +- 0.5 | +1.0 | 0.22 | 17 | 57 | 9.91 | 165 |
| 32 | 53.6 +- 1.3 | +0.3 | 0.73 | 20 | 56 | 10.07 | 330 |

Plain inference: 30 s per step and 8.82 GB. Full-rank noise for the same 16 members would need about 15 GB.
*Rank 1 was benchmarked first and its time probably includes warm-up. p: exact McNemar test on the same test
questions, pooled over seeds (treats seeds as independent, so it is optimistic). Round 3 trained 44 runs (this
sweep and the lexicase study) in groups of six that shared each generate() call: about 20 GPU hours on one A100
(80 GB).

Caveats: best-of-nine validation checkpoints on 200 questions are optimistic (even the shuffle control reached
+6.5 points on validation and nothing on test), and the 1,024-token re-check reused the validation questions that
chose each checkpoint, so it is not used.

## Files

```
experiments/
  egglab/                         shared EGGROLL code (see experiments/README.md); survey.py is the survey part
  tests/test_survey.py            step-size rule, probe, plans and tables on a tiny CPU model
  hyperparameter_survey/
    scripts/
      run_rank_survey.py          round 3: every rank x seeds at 512 tokens (resumable)
      run_one_factor_survey.py    round 2: one setting at a time around a base setting
      mutation_probe.py           random mutations of the untrained model, no training
      token_budget.py             untrained model at several answer budgets
      bench_ranks.py              time and memory of one ES step per rank
      analyze_survey.py           tables and plots from a results folder (no GPU)
      make_figures.py             rebuilds figures/survey_noise_drift.pdf from results/
    results/                      every number above, as CSV/JSON (round1_*, round2_*, round3_*), raw round-2 logs
    figures/                      report figure and the summary tables as images
```

## Running

```bash
pip install -r experiments/requirements.txt
python -m pytest experiments/tests                                   # CPU, about a minute
python experiments/hyperparameter_survey/scripts/run_rank_survey.py --dry-run   # whole pipeline on a tiny model

# on a GPU (A100 80 GB: about 2.6 h per group of six runs at 512 tokens)
python experiments/hyperparameter_survey/scripts/mutation_probe.py
python experiments/hyperparameter_survey/scripts/token_budget.py
python experiments/hyperparameter_survey/scripts/bench_ranks.py
python experiments/hyperparameter_survey/scripts/run_rank_survey.py --seeds 1 2 3
python experiments/hyperparameter_survey/scripts/analyze_survey.py --run-dir classical-evo-results/Qwen3.5-0.8B/survey
```

Every script takes `--model`, `--results-root`, `--max-runs-per-group` and `--no-fast-kernels`; see `--help`.
Runs are appended to `runs.jsonl` and skipped when found there, so an interrupted run can simply be restarted.
The notebooks in `experiments/notebooks/` are the exact code that produced the results; `tests/test_notebook_equivalence.py`
checks that the package reproduces the v3 notebook's training step for step.

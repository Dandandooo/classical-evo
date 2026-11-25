# Gated momentum (`momentum-gated`, `gate.py`)

**Idea.** Heavy-ball momentum that has to keep earning its coefficient on prompts it was not fitted to. The velocity is
what momentum would re-apply this step, `u = Σ_{a=1..W} β^a G_{t−a}`. Two of the `N` population slots are a probe pair
at `W ± u`, rescaled to the size of an ordinary perturbation and scored on the current prompts. Their reward gap, in
units of the running RMS gap of ordinary pairs, is averaged into `trust`, and the step is `lr · (G_t + γ u)` with
`γ = clamp(gain · trust, floor, 1)`. A negative `γ` takes back part of recent steps.

**Flags.** `--gate W` (0 is off), `--gate_beta β`, `--gate_rate` (averaging rate of `trust`), `--gate_gain`,
`--gate_floor`.

**Cost.** `W · (N − 2)/2` factor pairs per layer and one extra update pass. Two of the `N` members are the probe, so
the evaluation budget equals plain EGGROLL's.

## Setup

Qwen3.5-2B on GSM8K, `N = 32`, 8 fresh problems per step, 41 steps, test reward on the first 512 test problems
(about ±0.02 standard error) at steps 0, 20 and 40. `seed` also changes the order of the training problems. Train reward
is the mean over all members and steps; the problems are new every step, so it is out-of-sample as well. Each run takes
about 49 minutes; runs go one at a time on a 24 GB GPU (a step needs 13 GB or more, and two concurrent half-size runs
gave only about 10% more throughput than running them in turn).

Reproduce with `scripts/sweep_gate_robust.sh` and tabulate with `scripts/summarize_gate.py`.

## Results

**lr 3e-4, three seeds: a tie.**

| Seed | Base test@40 | Gated test@40 | Base train | Gated train | Gated mean `γ` |
|---|---|---|---|---|---|
| 0 | 0.686 | 0.703 | 0.648 | 0.650 | −0.02 |
| 1 | 0.660 | 0.699 | 0.648 | 0.650 | −0.03 |
| 2 | 0.699 | 0.666 | 0.617 | 0.616 | −0.12 |
| Mean | 0.682 | 0.689 | 0.638 | 0.639 | |

The difference changes sign between seeds, and train reward is identical. `trust` hovers around 0, so the gate keeps
momentum switched off.

**Gate settings, lr 3e-4, seed 0: all within noise of each other and of the baseline (0.686).**

| Variant | Test@40 | Train | Mean `γ` |
|---|---|---|---|
| `W = 4` / `8` / `16` | 0.699 / 0.703 / 0.711 | 0.644 / 0.650 / 0.648 | 0.03 / −0.02 / 0.01 |
| `β = 0.8` / `0.95` | 0.688 / 0.691 | 0.655 / 0.645 | 0.09 / −0.06 |
| `rate = 0.3` | 0.693 | 0.648 | −0.01 |
| `floor = 0` (never takes back) | 0.691 | 0.641 | 0.08 |
| Forced on (`γ = 1`) | **0.299** | 0.422 | 0.98 |

Forced heavy-ball momentum collapses, and its probe keeps losing (`trust` −1.13): the accumulated direction makes things
worse on new problems.

**lr 1e-3, three seeds: gated wins every time.**

| Seed | Base test@40 | Gated test@40 | Δ | Base train | Gated train | Gated mean `γ` |
|---|---|---|---|---|---|---|
| 0 | 0.646 | 0.709 | +0.063 | 0.592 | 0.634 | −0.19 |
| 1 | 0.625 | 0.693 | +0.068 | 0.619 | 0.635 | −0.16 |
| 2 | 0.619 | 0.662 | +0.043 | 0.582 | 0.606 | −0.20 |
| Mean | 0.630 | 0.688 | **+0.058** | 0.598 | 0.625 | |

At lr 1e-3 plain EGGROLL overshoots: test falls from 0.664 to 0.630. The gate settles on `γ ≈ −0.18` every time,
takes back part of each recent step, and ends above the start (paired t-test over seeds, p ≈ 0.02).

## Verdict

- The gate is an automatic brake on the learning rate, not an accelerator. Its only win comes from a negative `γ`.
- It does not improve sample efficiency over a tuned baseline: gated at lr 1e-3 (test 0.683 at step 20, 0.688 at step
  40, train 0.625) is level with plain EGGROLL at lr 3e-4 (0.678, 0.682, 0.638).
- What it buys is robustness: the learning rate matters less, because the gate stops an overshooting run from
  degrading.
- As with carried pairs, the velocity says nothing about fresh problems at 8 per step. The remaining lever is more
  problems per step, which needs each step's generations split into chunks to fit in 24 GB.

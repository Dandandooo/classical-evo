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

**Learning-rate grid, three seeds each.** Test reward at step 40 (untrained model 0.664), mean train reward over all
steps, and the gate's mean `γ`:

| lr | 1e-4 | 2e-4 | 3e-4 | 5e-4 | 7e-4 | 1e-3 | 1.5e-3 | 2e-3 | 3e-3 |
|---|---|---|---|---|---|---|---|---|---|
| Plain test | 0.671 | 0.678 | 0.682 | 0.675 | 0.669 | 0.630 | 0.486 | 0.245 | 0.008 |
| Gated test | 0.679 | 0.691 | 0.689 | 0.680 | 0.651 | 0.688 | 0.557 | 0.284 | 0.017 |
| Δ test | +0.008 | +0.012 | +0.008 | +0.005 | −0.018 | +0.058 | +0.071 | +0.038 | +0.008 |
| Δ train | +0.003 | −0.001 | +0.001 | 0.000 | +0.012 | +0.027 | +0.067 | +0.053 | +0.046 |
| Gated `γ` | +0.12 | +0.10 | ≈0 | −0.06 | −0.16 | −0.18 | −0.25 | −0.31 | −0.28 |

- Where plain EGGROLL's step overshoots (lr 1e-3 to 2e-3), gated has the higher train reward on all 9 seed pairs and
  the higher test reward on 7 of 9.
- Elsewhere the difference is within noise. The 7e-4 test dip is not matched by train reward (+0.012), so it is most
  likely evaluation noise, but it means the usable range does not have a clean edge.
- `γ` follows the step size: positive (real momentum) at 1e-4 to 2e-4, negative from 7e-4 up.
- At 2e-3 and above both collapse. The gate only takes back the velocity, never the current step, and `γ` levels off
  near −0.3.

**Floor 0 at lr 1e-3 (cannot take steps back): test 0.631**, the same as plain EGGROLL (0.630). The gain comes from
the negative `γ`.

`runs/report.html` (from `scripts/report_runs.py`) charts all of this: test and train reward by learning rate, the
per-seed gain, and curves for any chosen set of runs.


## TPA in the same setup

Two-point step-size adaptation (TPA, Hansen 2008) is ported to this branch as `TwoPointAdaptation` in `stepsize.py`
(`--tpa True`). It uses the same 2 probe slots as the gate, with the probe pair at ± the direction of the previous update,
scaled to an ordinary perturbation. If the forward probe ranks above the backward one, the lr grows; otherwise it
shrinks: `lr *= exp(signal / damping)`, clamped to [lr₀/10, 10·lr₀]. The gate adds or takes back past velocity; TPA
rescales every step from then on. Damping is 4 here: the original 16 was chosen for 200-step runs and barely moves the
lr in 41 steps.

Test reward at step 40, mean of 3 seeds (TPA wins / seeds against plain EGGROLL on the same seed):

| lr | Plain | Gated | TPA | TPA − plain | wins | TPA lr at step 40 |
|---|---|---|---|---|---|---|
| 3e-4 | 0.682 | 0.689 | **0.702** | +0.020 | 3/3 | 2.3–3.2e-4 |
| 1e-3 | 0.630 | **0.688** | 0.656 | +0.026 | 3/3 | 2.9–7.3e-4 |
| 1.5e-3 | 0.486 | 0.557 | **0.635** | +0.149 | 3/3 | 2.2–4.7e-4 |
| 2e-3 | 0.245 | 0.284 | **0.561** | +0.316 | 3/3 | 6.7–7.4e-4 (s0, s1) |

Mean train reward over all 41 steps: 1e-3 plain 0.598, gated 0.625, TPA 0.599; 1.5e-3 plain 0.510, gated 0.577, TPA
0.569; 2e-3 plain 0.380, gated 0.433, TPA 0.498.

- TPA is never below plain EGGROLL on any seed, and its advantage grows with the learning rate. At 2e-3, where plain
  and gated have collapsed (0.25, 0.28), TPA still holds 0.56; starting there, it halves the lr by step 20.
- Gated wins at 1e-3 (3/3 seeds against TPA). TPA's lr moves slowly and noisily there; seed 2 still had 7e-4 at the
  end and scored 0.623.
- At the tuned 3e-4, TPA's +0.020 is at the edge of the ±0.02 eval noise, so it is a hint, not a result.
- TPA can overshoot downwards: from 1.5e-3 one seed ended at 2.2e-4, below the tuned rate. Over longer runs that would
  cost speed.
- Still running at the time of writing (not in the table): TPA at 3e-3 × 3 seeds, and damping 16 at 1e-3.

`scripts/report_runs.py --template slide_template.html --show {gated,tpa,both} --out runs/slide_<show>.html` builds a
two-chart figure (test reward by learning rate, and gain over plain) for slides.

## Verdict

- The gate is an automatic brake on the learning rate, not an accelerator. Its only win comes from a negative `γ`.
- It does not improve sample efficiency over a tuned baseline: gated at lr 1e-3 (test 0.683 at step 20, 0.688 at step
  40, train 0.625) is level with plain EGGROLL at lr 3e-4 (0.678, 0.682, 0.638).
- What it buys is robustness where the learning rate is too high (1e-3 to 2e-3), not a wider range in general: past
  2e-3 it collapses with plain EGGROLL.
- The same probe drives TPA, which acts on the learning rate instead of the velocity. Run in the same setup, TPA keeps
  training useful from 3e-4 up to 2e-3 (7× the tuned rate), where gated collapses; gated is better only at 1e-3.
- As with carried pairs, the velocity says nothing about fresh problems at 8 per step. The remaining lever is more
  problems per step, which needs each step's generations split into chunks to fit in 24 GB.

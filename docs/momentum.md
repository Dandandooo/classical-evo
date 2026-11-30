# Momentum approaches for EGGROLL

Four ways of using earlier generations, each on its own branch and worktree under `.claude/worktrees/`, plus the
shared baseline work they are all built on. Results are from Qwen3.5-2B on GSM8K, population 32, 8 problems per step,
30 steps, one seed.

## Notation

One generation of plain EGGROLL:

1. Sample `N/2` random directions `E_j = A_j B_jᵀ` per layer. Members come in antithetic pairs: member `j` runs the
   model at `W + σE_j`, member `j + N/2` at `W − σE_j`.
2. Score every member on the same `M` problems and standardise the scores into weights `f_i`.
3. Move the weights: `W += lr/N · Σ_i f_i E_i`. A pair contributes `(f_j − f_{j+N/2}) · E_j`, so the size of its
   **gap** decides how hard its direction is pushed, and its sign decides which way.

Momentum is any scheme where step 1 or step 3 also uses something from earlier generations.

## Baseline (`es-signal`)

Not a momentum method; the groundwork the others are merged with.

- **Diagnostics** logged every step: `flipped` (share of outcomes a perturbation changed), `tied`, `pairs_split`
  (share of pairs with a non-zero gap), `fit_std`, `weight_max`, `step_rel` (step size relative to the weights).
- **`--compensate`**: keeps the part of each update that bfloat16 rounding drops and adds it to the next one.
- **`--fitness pair`**: scales weights by a running size of the gaps rather than standardising inside each generation.
- **`--train_size`** and `scripts/sweep_baseline.sh`: the overfit check, training on the same 8 problems every step.

**Finding.** Plain EGGROLL works. On the overfit check, train reward rose from 0.72–0.73 (steps 0–9) to 0.79 at
lr 3e-4 and 0.81 at lr 1e-3 (steps 20–29). The earlier flat runs were flat because 8 fresh problems per step is too
small a sample, not because the step was wrong.

## 1. History momentum (`momentum-history`, `history.py`)

**Idea.** Keep every past generation's directions and weights, and re-apply them each step with a decay:

```
W += c · Σ_age β^age · update(directions_{-age}, weights_{-age})
```

**What is remembered.** The whole of each past generation (all `N` factor pairs per layer) for `window` generations.
Nothing is selected and nothing is evaluated again: old directions keep pushing with the weights they earned once.

**Flags.** `--momentum β --momentum_window W --momentum_normalize True|False`.

**Cost.** Memory and one extra update pass per stored generation, every step. No extra model evaluations.

**Problem found.** The update is linear, so re-applying a generation over several steps is the same as applying it
once with a larger learning rate, only later. Unnormalised, β = 0.9 with window 4 multiplies the learning rate by
1 + 0.9 + 0.81 + 0.73 = 3.44; that is what made the first trial collapse (test 0.75 → 0.36 in 20 steps). The fix
(`c = 1/3.44`, now the default) makes each generation count once in total.

**Result.** Ties with plain EGGROLL at the same learning rate: train reward 0.779 against 0.786 over steps 20–29.

## 2. Carried pairs (`momentum-carry`, `momentum.py`)

**Idea.** After each generation, keep the `k` pairs with the largest gap. Put them into the next generation in place
of `k` freshly sampled pairs, flipped so the winning member is the `+` one, and optionally scaled up.

**What is remembered.** Only `k` directions (their factors), for one generation at a time. Unlike history momentum
they are **evaluated again**: a kept direction only keeps pushing if it wins again on the next batch, and it drops out
as soon as `k` other pairs beat it.

**Flags.**

- `--carry k`: pairs kept. The noise generator samples `N − 2k` fresh members and the kept ones fill the rest.
- `--carry_gain α`: a kept pair is scaled by `1 + α·|gap|`.
- `--carry_compound True`: a pair that wins again multiplies its previous gain, up to `--carry_max_gain`.
- `--carry_scale_eval False`: apply the gain only to the pair's update weight, not to its perturbation.

**Cost.** No extra memory to speak of and no extra evaluations, but `2k` of the `N` members are spent on old
directions, so fewer new directions are explored per step.

**Diagnostics added.** `selected_gap` (mean gap the kept pairs were chosen for), `retest_gap` (their mean gap when
evaluated again, positive if the same member won), `retest_win` (share where it did).

**Results.**

| Setting | Outcome |
|---|---|
| Overfit check, `k = 4`, no gain | Ties with baseline: 0.780 against 0.786 |
| Overfit check, `k = 4`, gain 0.5, compounding | Worse on train reward (0.657), though that mean includes the scaled-up members; kept pairs won again only 50% of the time |
| Fresh problems, `k = 4`, no gain | `selected_gap` 2.22, `retest_gap` 0.001 ± 0.146, `retest_win` 48.7% |

The last row is the decisive one. On new problems a pair that won is no more likely to win again than a coin flip, so
at 8 problems per step there is nothing to carry. (On the overfit check the same pairs won again 92% of the time, but
only because they were being re-scored on the same 8 problems.)

## 3. Persistent subspace (`momentum-subspace`, `subspace.py`)

**Idea.** Shrink the search space until generations measure the same coordinates repeatedly. Each layer gets fixed
random bases `U [out, r]` and `V [in, r]`; a member samples only a small core `C_i [r, r]` and is perturbed by
`σ · U C_i Vᵀ`. The update then runs on the `r × r` core coordinates.

**What is remembered.** Per layer, two running averages over the core coordinates (`r²` numbers each): the mean of the
gradient estimate and the mean of its square. The step is the first divided by the root of the second (Adam), so a
coordinate whose estimates keep agreeing moves at full rate and one whose estimates are noise barely moves.

**Flags.** `--subspace r`, `--subspace_optimizer adam|sgd`, `--subspace_refresh T` (redraw the bases every `T`
generations and reset the averages), `--beta1`, `--beta2`.

**Cost.** Tiny state (16 numbers per layer at `r = 4`). Same number of evaluations. The price is that only directions
inside the random subspace can be found until the bases are redrawn.

**Results (overfit check, `r = 4`).**

| Setting | Train reward, steps 20–29 | Test at step 20 | Step size at the end |
|---|---|---|---|
| Plain EGGROLL, lr 3e-4 | 0.786 | 0.688 | 0.45% of the weights |
| Adam, lr 1e-4 | 0.785 | 0.562 | 0.21% |
| SGD, lr 3e-4 | 0.752 | 0.594 | 0.45% |

Adam reaches the same train reward with about half the step size, but its test score is the lowest of any run. Plain
SGD inside the subspace is worse than plain EGGROLL, so the restriction costs something by itself. `--subspace_refresh`
has not been run on the model.

## How the three differ

| | History | Carried pairs | Persistent subspace |
|---|---|---|---|
| Kept from the past | Every direction of the last `W` generations | The `k` best pairs of the last generation | Running averages over a fixed set of coordinates |
| Chosen by | Nothing; all are kept | Largest gap | Nothing; coordinates are fixed in advance |
| Evaluated again | No | Yes, every generation | Yes, implicitly: every generation re-measures the same coordinates |
| Effect on the step | Re-applies old steps (a delayed, larger learning rate) | Replaces part of the population | Sizes each coordinate's step by how consistent its evidence is |
| Extra memory | `W` generations of factors | `k` pairs of factors | `2r²` numbers per layer |
| Verdict so far | Ties once normalised | Ties without gain, worse with it | Ties with Adam, worse with SGD |

## What the results say together

- Nothing beat plain EGGROLL at lr 1e-3 (train 0.808, test 0.766 at step 20), and the momentum variants were only run
  at lower learning rates.
- All three rely on one generation's result saying something about the next. With 8 fresh problems per step it does
  not (`retest_win` 48.7%), which caps what any of them can do.
- The untested lever is the number of problems per member. Re-running the carry re-test at 32 or 64 problems per step
  would show whether directions start to persist; if they do, carry and the subspace are worth revisiting there.
- Everything here is one seed and 30 steps: enough to see failures and clear wins, not small differences.

## 4. Gated momentum (`momentum-gated`, `gate.py`)

Full write-up and tables in `docs/momentum-gated.md` on that branch; 19 runs, 41 steps, 512 test problems, 3 seeds.

**Idea.** Heavy-ball velocity over the last `W` generations, applied with a coefficient `γ ∈ [floor, 1]` that a probe
pair at `W ± u` has to earn on the current (unseen) prompts; `γ < 0` takes back part of recent steps.

**Results.**

- lr 3e-4: ties plain EGGROLL over 3 seeds (test@40 0.689 against 0.682, train 0.639 against 0.638). `γ` stays near
  0 for every window, `β` and `rate` tried. Forced to `γ = 1` it collapses (test 0.299).
- lr 1e-3: wins on all 3 seeds (test@40 0.688 against 0.630, +0.058, p ≈ 0.02), with `γ ≈ −0.18`: it brakes the
  overshoot that makes plain EGGROLL degrade there.

**Verdict.** A brake, not an accelerator: it makes EGGROLL robust to a too-high learning rate but is only level with
plain EGGROLL at a tuned one. No gain in sample efficiency at 8 problems per step.

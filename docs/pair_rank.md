# Per-pair prompts and rank fitness

Two variance-reduction ideas from classical ES, each a flag on top of plain EGGROLL:

- **`--pair_prompts True`**: each antithetic pair gets its own `M` prompts (`N/2 · M` distinct prompts per step)
  instead of every member sharing the same `M`. Same number of generations per step. A pair's gap still compares two
  members on identical prompts, so prompt difficulty cancels inside the pair.
- **`--fitness rank|gap_rank`** (`fitness.py`): centered-rank weights in `[-1, 1]` (Salimans et al. 2017) instead of
  z-scores. `rank` ranks member means; `gap_rank` ranks each member's advantage over its partner, `f_i − f_partner`,
  which is difficulty-free and gives tied pairs zero weight.

Diagnostic added: `step_rel`, the update's norm relative to the norm of the perturbed weights, logged every step.

## Setup

Qwen3.5-2B, GSM8K, population 32, 8 problems per member per step, fresh problems every step, 40 steps, σ 1e-3, one
seed. Test reward on the first 256 test problems (standard error ≈ ±0.03), evaluated every 10 steps and after the last.
Scripts: `scripts/sweep_pair_rank.sh`, `scripts/sweep_pair_rank_followup.sh`.

## Results

| Run | Prompts | Fitness | lr | `step_rel` | Test 0 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|---|---|
| `pg_base` | shared | zscore | 1e-3 | 0.0163 | 0.660 | 0.688 | 0.688 | 0.664 | 0.645 |
| `pg_pair_zscore` | per pair | zscore | 1e-3 | not measured | 0.660 | 0.676 | 0.676 | 0.652 | 0.656 |
| `pg_pair_gaprank_lr1e-3` | per pair | gap_rank | 1e-3 | 0.0122 | 0.660 | 0.656 | 0.621 | 0.621 | 0.688 |
| `pg_gaprank` | shared | gap_rank | 1.7e-3 | 0.0208 | 0.660 | 0.715 | 0.617 | 0.566 | **0.535** |
| `pg_pair_gaprank` | per pair | gap_rank | 1.7e-3 | 0.0209 | 0.660 | 0.680 | 0.668 | 0.547 | **0.555** |

`step_rel` for the lr 1.7e-3 runs and `pg_base` comes from 6-step probes with the same settings; the lr 1e-3 gap_rank
value is the mean over its 40 steps (0.0122–0.0123 in every 10-step block).

Train reward, mean per 10-step block (shared-prompt runs average 8 problems per step, per-pair runs 128):

| Run | 0–9 | 10–19 | 20–29 | 30–39 |
|---|---|---|---|---|
| `pg_base` | 0.651 | 0.548 | 0.625 | 0.573 |
| `pg_pair_zscore` | 0.590 | 0.626 | 0.617 | 0.577 |
| `pg_pair_gaprank_lr1e-3` | 0.585 | 0.592 | 0.599 | 0.567 |
| `pg_pair_gaprank` (1.7e-3) | 0.582 | 0.589 | 0.549 | 0.457 |

## Findings

- **No variant learned.** Every run that did not degrade ended within ±0.03 of its 0.660 start, the baseline
  included. Over 40 steps in this setting there is no improvement for the variance-reduction methods to speed up, so
  this sweep cannot show whether they help.
- **Degradation follows step size, not the fitness rule.** Test reward at step 40 by `step_rel`: 0.0122 → 0.688,
  0.0163 → 0.645/0.656, 0.0208 → 0.535/0.555. The two gap_rank runs at lr 1.7e-3 both lost about 0.11 (≈ 4 standard
  errors); the same fitness at lr 1e-3 did not lose anything.
- **Rank weights take a near-constant step.** gap_rank's `step_rel` varied by about ±1% between steps against ±12% for
  zscore: almost every pair splits on 8 problems, so the ranks always fill `[-1, 1]`. The intended property, smaller
  steps when few pairs split, almost never applies here.
- **The lr conversion is 1.33×, not 1.7×.** At equal lr gap_rank steps 0.75× as far as zscore (measured), not 0.58×
  (estimated from the weights' spread). The estimate was wrong because zscore's per-generation std also includes
  between-pair variance, which cancels in the antithetic update, so zscore's steps are smaller than its unit-variance
  weights suggest.
- **Per-pair prompts were neutral on test reward** and made the train curve steadier, as expected from averaging 128
  problems instead of 8.

## Next

- The baseline drifts rather than learns at lr 1e-3 (`step_rel` 1.6% per step). Sweep lr downward (3e-4, 1e-4) with
  `step_rel` logged, and run longer, to find a setting where the baseline improves on held-out problems. Only then can
  per-pair prompts and rank fitness be judged on what they are meant to do: reach the same reward in fewer steps or
  with less variance.
- Compare gap_rank and zscore at **equal `step_rel`** (gap_rank at 1.33× the zscore lr), not at equal lr.
- Measure `step_rel` for `pg_pair_zscore`: with per-pair prompts the zscore std includes prompt difficulty, which should
  shrink its steps.
- All of this is one seed.

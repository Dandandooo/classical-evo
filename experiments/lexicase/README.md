# Lexicase selection inside EGGROLL

Part of *Classical Evolutionary Approaches for Modern LLMs*. EGGROLL scores every population member by its mean
reward over the step's problems, which favours safe generalists. Lexicase selection (La Cava et al., 2016) instead
filters the population one problem at a time, so a member that solves a rare problem can survive. We built it in
the three planned stages (plain, mini-batch and epsilon-lexicase), tested each against mean fitness, and looked at
what the reward gives lexicase to work with.

All runs: Qwen3.5-0.8B in float16, GSM8K (200 held-out training questions for validation, the full 1,319-question
test set), greedy decoding, each run tested at its best validation checkpoint. The EGGROLL settings come from the
hyperparameter survey (branch `hyperparameter-survey`).

## How lexicase fits into EGGROLL

EGGROLL throws the population away after every step, so there are no parents to choose. Lexicase therefore only
sets the weights `f_i` of the EGGROLL update. Each member is scored on the step's `M` problems (the cases), and 500
selection events are run on that score matrix: each event visits the cases in random order and keeps the members
within `epsilon` of the best remaining score, until one is left or the cases run out (ties share the selection).
The selection counts are standardized into `f_i`, so members never selected all get the lowest weight. The noise
and the step size are those of EGGROLL.

| Rule (`selection`) | Cases | Reward | epsilon |
|---|---|---|---|
| `lexicase` | single problems | 0/1 | 0 |
| `mb_lexicase` | shuffled batches of `lex_batch` problems (batch mean) | 0/1 | 0 |
| `eps_lexicase` | single problems | graded | a number, `auto` (per-case MAD) or `anneal` |
| `mean`, `mean_graded`, `shuffle` | controls: EGGROLL, EGGROLL on the graded reward, mean-fitness weights given to random members | | |

The graded reward is 1 for a correct answer and otherwise `0.1 + 0.2 q` if the answer has a `####` line (0 if
not), where `q = 1 / (1 + |p - a| / max(1, |a|))` measures how close the number is. A wrong answer is worth at
most 0.3, so a correct one always wins. The annealed epsilon falls linearly from 0.75 to 0.05 as the best
validation gain reaches 15 points.

## Findings

1. **Lexicase is no better than mean fitness here, in any form.** At 512 tokens plain lexicase and mini-batch
   lexicase with B = 4 or 8 tie with mean fitness (within 0.2 points), and a tight or medium epsilon on the graded
   reward does worse (MAD: -1.5 points and lower in all three seeds; epsilon 0.2: -2.9 points, p = 0.004). With
   the longer budget, mean fitness itself does not beat the untrained model (53.3% against 54.0%).
2. **The 0/1 reward gives epsilon nothing to work with.** On an untrained population the per-problem MAD was 0 on
   94% of problems, so the automatic epsilon is simply 0. The graded reward separates members much more often
   (97% of problems at epsilon <= 0.1 against 84%), and the population splits most evenly at epsilon = 0.1, the
   target we would suggest. From epsilon = 0.3 up the graded reward selects exactly like the 0/1 reward.
3. **Every mutated member is worse than its parent.** On 64 problems the untrained model solved 45.3%, the
   average member 37.2% and the best member 43.8%, so selection chooses among damaged copies.
4. **In round 2 lexicase lost because it ignored most of the population.** It selected about a quarter of the
   members per step, so only 42% of antithetic pairs moved the weights (73% under mean fitness), and it finished
   5.8 points below mean fitness (p < 1e-14), lower in every seed.
5. **The early gains were about answer length.** At 256 tokens the test gain of the round-2 runs tracked the drop
   in cut-off answers (r = 0.99 across the ten runs); at 512 tokens that correlation is gone (0.11 across the
   averages of the 17 round-3 methods and ranks), and every method, the shuffle control included, gains on questions the untrained model cut
   off and loses on questions it finished, which is churn from random drift rather than learning.

At this scale the bottleneck seems to be the noisy update, not the selection rule: each step sees 16 slightly
damaged members and 16 problems. Lexicase may do better with more problems per step, a larger population or less
damaging mutations.

![Test accuracy of each selection rule](figures/lexicase_test_accuracy.png)

## Results

### Round 1 (pilot; N 16, M 8, rank 1, sigma 1e-3, lr 1e-3, 60 steps, 256 tokens, 2 seeds)

All six runs collapsed: test accuracy fell from 23.3% to 8.7 / 7.1% (mean fitness), 5.4 / 8.9% (lexicase) and
8.3 / 7.2% (even blend). The predicted drift, `lr*sqrt(T/N) = 1.9e-3`, is where random mutations break the model,
so the learning rate decided these runs, not the selection rule. Later rounds used a smaller step and kept the best
validation checkpoint.

### Round 2 (N 16, M 8, rank 4, sigma 1e-3, lr 3.54e-4, 40 steps, 256 tokens; untrained 23.5% on test)

| Method | Seeds | Test (%) | Per seed | vs. mean | p |
|---|---|---|---|---|---|
| mean fitness | 3 | 37.1 | 36.9 / 38.6 / 35.9 | | |
| lexicase (automatic epsilon, 0/1 reward) | 3 | 31.4 | 33.4 / 36.1 / 24.6 | -5.8 | 3.8e-15 |
| even blend of mean fitness and lexicase | 3 | 34.6 | 40.6 / 32.1 / 31.2 | -2.6 | 6.8e-4 |
| shuffle control | 1 | 24.9 | 24.9 | | |

Mean fitness beat the shuffle control by 12.0 points (p = 5.3e-20); the shuffle control did not beat the
untrained model (+1.4 points, p = 0.26).

### Reward diagnostics (16 untrained members x 64 training problems, 512 tokens)

| Reward, epsilon | Problems that split the pool (%) | Members ever selected (%) | Correlation with mean fitness |
|---|---|---|---|
| 0/1, 0 | 84 | 63 | 0.72 |
| graded, 0.05 | 97 | 86 | 0.60 |
| graded, 0.1 (suggested) | 97 | 86 | 0.67 |
| graded, 0.2 | 95 | 81 | 0.71 |
| graded, 0.3 | 84 | 63 | 0.72 |
| graded, 0.75 | 81 | 63 | 0.63 |
| graded, 0.9 | 73 | 41 | -0.09 |
| graded, MAD (mean 0.073) | 97 | 84 | 0.59 |

58% of wrong answers still had an answer line; nobody solved 14% of the problems.

### Round 3 (N 16, M 16, rank 4, sigma 1e-3, lr 3.54e-4, 40 steps, 512 tokens; untrained 54.0% on test)

| Method | Seeds | Test (%) | vs. mean | p | Seeds better | Members selected | Pairs used | Corr. with mean |
|---|---|---|---|---|---|---|---|---|
| mean fitness (EGGROLL) | 3 | 53.3 +- 0.2 | | | | all | 0.84 | 1.00 |
| mean fitness, graded reward | 3 | 52.7 +- 1.7 | -0.6 | 0.46 | 1/3 | all | 1.00 | 0.97 |
| shuffle control | 1 | 51.8 | -1.7 | 0.25 | 0/1 | all | 0.79 | 0.01 |
| lexicase | 3 | 53.2 +- 0.2 | -0.1 | 0.95 | 1/3 | 0.54 | 0.77 | 0.75 |
| mini-batch, B = 2 | 2 | 52.2 +- 0.4 | -1.2 | 0.24 | 0/2 | 0.58 | 0.81 | 0.76 |
| mini-batch, B = 4 | 3 | 53.1 +- 0.7 | -0.2 | 0.83 | 1/3 | 0.55 | 0.79 | 0.74 |
| mini-batch, B = 8 | 2 | 53.2 +- 0.3 | -0.2 | 0.85 | 0/2 | 0.48 | 0.73 | 0.67 |
| epsilon-lexicase, MAD | 3 | 51.9 +- 0.1 | -1.5 | 0.08 | 0/3 | 0.84 | 0.96 | 0.64 |
| epsilon-lexicase, 0.05 | 2 | 53.0 +- 0.2 | -0.4 | 0.71 | 0/2 | 0.81 | 0.95 | 0.69 |
| epsilon-lexicase, 0.2 | 2 | 50.5 +- 0.4 | -2.9 | 0.004 | 0/2 | 0.72 | 0.91 | 0.74 |
| epsilon-lexicase, 0.75 | 2 | 53.6 +- 1.8 | +0.1 | 0.94 | 1/2 | 0.52 | 0.76 | 0.62 |
| epsilon-lexicase, annealed | 3 | 52.5 +- 0.7 | -0.9 | 0.31 | 0/3 | 0.55 | 0.79 | 0.72 |

vs. mean and p: paired difference from mean fitness on the same test questions, pooled over the seeds both have
(exact McNemar test; seeds treated as independent, so p is optimistic). Pairs used: share of antithetic pairs whose
two members got different weights (only those move the weights). The annealed epsilon never fell below about 0.45,
because no run gained the 15 validation points needed. Test cut-off rates at 512 tokens: 15.5% (mean fitness),
17.6% (lexicase), 20.0% (shuffle), 18.4% (untrained). Every method, the shuffle control included, gained 5 to 9
points on validation that vanished on test: the best of nine checks on 200 questions is an optimistic number.

## Files

```
experiments/
  egglab/lexicase.py              lexicase rules (registered with egglab.selection), annealing, the round-3 plan,
                                  reward diagnostics, summary table and plot
  tests/test_lexicase.py          rules, annealing, plan, diagnostics, and step-for-step agreement with the v3 notebook
  lexicase/
    scripts/
      run_selection_study.py      round 3: twelve methods x seeds at 512 tokens (resumable, by priority)
      reward_diagnostics.py       how the 0/1 and graded rewards split an untrained population, suggested epsilon
      analyze_lexicase.py         tables and plot from a results folder (no GPU)
      make_figures.py             rebuilds figures/lexicase_test_accuracy.* from results/
    results/                      every number above as CSV/JSON (round1_*, round2_*, round3_*), raw round-2 logs
    figures/                      report figure and the summary tables as images
```

## Running

```bash
pip install -r experiments/requirements.txt
python -m pytest experiments/tests                                     # CPU, about a minute
python experiments/lexicase/scripts/run_selection_study.py --dry-run   # whole pipeline on a tiny model

# on a GPU (A100 80 GB: about 2.6 h per group of six runs; all 29 study runs about 13 h)
python experiments/lexicase/scripts/reward_diagnostics.py
python experiments/lexicase/scripts/run_selection_study.py --priorities 1      # one seed of every method first
python experiments/lexicase/scripts/run_selection_study.py                     # then the remaining seeds
python experiments/lexicase/scripts/analyze_lexicase.py --run-dir classical-evo-results/Qwen3.5-0.8B/lexicase
```

New selection rules can be added without touching the trainer: write a `shape` function and `register` a
`Selection` (see `egglab/selection.py` and how `egglab/lexicase.py` does it).

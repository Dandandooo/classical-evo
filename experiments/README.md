# EGGROLL experiments (egglab)

Code, tests, notebooks and results for two parts of *Classical Evolutionary Approaches for Modern LLMs*:

| Part | Folder | Branch |
|---|---|---|
| EGGROLL hyperparameter survey | `experiments/hyperparameter_survey/` | `hyperparameter-survey` |
| Lexicase selection inside EGGROLL | `experiments/lexicase/` | `lexicase-analysis` |

Both parts share the package in `experiments/egglab/`, which is identical on the two branches, so they merge
without conflicts. Each part's README describes its experiments, results and scripts.

## egglab in one paragraph

`MultiRunEggroll` adds EGGROLL's low-rank noise (Sarkar et al., 2026) through forward hooks on every linear layer of
the decoder blocks: `W x + sign * sigma/sqrt(r) * A_p (B_p^T x)` for the rows of member `p`, so no full-rank noise
is ever stored. It also keeps a separate accumulated update for each of several independent runs, so a whole group
of runs (different seeds, selection rules, ranks, noise scales or learning rates) shares one frozen model and one
`generate()` call per ES step. `trainer.run_group` trains such a group in lockstep, validates every few steps,
tests each run at its best validation checkpoint and appends one JSON line per run; `run_queue` splits a queue of
runs into groups, skips finished runs and shrinks groups if the GPU runs out of memory. Fitness shaping is a small
registry (`selection.py`): mean fitness, mean fitness on the graded reward and a shuffle control are built in, and
other rules (lexicase) register themselves.

| Module | Contents |
|---|---|
| `data.py` | prompt template (chat format, thinking off) and the train / validation split used in every run |
| `reward.py` | answer extraction (`####` line, then `\boxed{}`, then the last number), 0/1 and graded rewards |
| `generation.py` | batched greedy decoding that also reports which answers hit the token limit |
| `eggroll.py` | `MultiRunEggroll` |
| `selection.py` | fitness-shaping registry and `shape_fitness` |
| `config.py` | run settings, run names, learning-rate schedules |
| `trainer.py` | `EsContext`, `run_group`, `run_queue`, `load_results` |
| `kernels.py` | fast linear-attention kernels for Qwen3.5, used only after they match the reference code |
| `bench.py` | group-size calibration, time and memory benchmarks, run-time estimates |
| `stats.py`, `analysis.py` | exact McNemar test, paired comparisons, convergence measures, truncation split |
| `loading.py`, `cli.py` | model and data loading and the options shared by all scripts |
| `testing.py` | tiny random Qwen3.5 model, stub tokenizer and synthetic questions for CPU tests and `--dry-run` |

## Install and test

```bash
pip install -r experiments/requirements.txt        # or: pip install -e experiments
python -m pytest experiments/tests                 # CPU only, about a minute
```

The tests check the hooks against explicitly perturbed weights, the update against the closed-form EGGROLL step,
the rewards and statistics, the training queue end to end on a tiny model, and that the package reproduces the
v3 notebook's training step for step (`tests/test_notebook_equivalence.py`, which runs the notebook's own library
cell on the same tiny model).

## Notebooks

`experiments/notebooks/` holds the executed notebooks that produced every reported number: the pilot (v1),
round 2 (v2) and round 3 (v3). They are self-contained and ran on Colab or a single GPU.
`results/round3_summary_v3.txt` is the summary the v3 notebook printed at the end of round 3.

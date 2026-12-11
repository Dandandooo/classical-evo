# Classical ES for LLMs

<table>
  <tr>
    <td align="center">Daniel Philipov<br><i>dp33@illinois.edu</i></td>
    <td align="center">Jahnavi Ravipudi<br><i>jr84@illinois.edu</i></td>
    <td align="center">Sree Vinay Ravuru<br><i>sravuru2@illinois.edu</i></td>
    <td align="center">Adithyaa Veerabathiran Seran<br><i>av72@illinois.edu</i></td>
  </tr>
</table>

This project will cover techniques inspired by classical machine learning that haven't yet been implemented for LLMs.
Below is a short list of techniques we will try:

- Mutation Momentum: If a perturbation improves model performance, will amplifying next turn improve even more?
- Safe Mutation Scaling: scale the perturbation up or down depending on the parameter's effect on the final output of the model.
- Lexicase selection: Instead of culling population members at the end of each epoch, perform sweeps at each step (or after batches) to discourage safe generalists.

More will be explained later.

Objective datasets:
- GSM8K (Pass@1)
- Math500 (Pass@1)

## Approaches in progress (branches)

We are trying approaches in parallel, so work in progress lives on its own branch rather than on `main`.
None of these is merged yet; each branch's commit messages (and its README or `docs/`, where it has them) describe its flags and results.
Check one out with `git switch <branch>`.

Mutation momentum (Daniel):

| Branch | What it tries |
| --- | --- |
| `es-signal` | Shared baseline the momentum branches build on: signal diagnostics (flipped/tied/pairs_split, step_rel), a bfloat16 rounding-compensated update, `--fitness pair`, and a small fixed-train-set overfit check. |
| `momentum-history` | Re-apply past generations' mutations decayed by β^age, normalised so `lr` keeps its meaning. |
| `momentum-carry` | Carry the strongest antithetic pairs into the next generation in place of fresh samples, and log how they do when retested. |
| `momentum-guided` | Mix past update directions into every perturbation and re-apply them scaled by their measured slope. |
| `momentum-gated` | Heavy-ball velocity applied only as far as a probe pair shows it holds on unseen prompts; learning-rate robustness sweep, HTML run report, comparison with TPA. |
| `momentum-evidence` | Agreement fitness: scale each step by how reproducible its pair gaps are across prompts. |
| `momentum-subspace` | Persistent-subspace ES: keep low-rank bases across generations and sample only a small core per member. |
| `momentum-tpa` | Two-point step-size adaptation of the learning rate, plus a lower-memory Qwen3.5 prefill kernel. |
| `pair-rank-and-momentum` | Per-pair prompts, rank fitness, history and carried-pair momentum together, with write-ups in `docs/momentum.md` and `docs/pair_rank.md`. |

Other members' branches:

| Branch | What it tries |
| --- | --- |
| `safe-mutation-scaling` | Safe mutation scaling. |

## Development

Code lives in `src/egg/`; entry points live in `scripts/`.

- `egg/es/`: the EGGROLL algorithm, split into swappable stages composed by `EggrollES`:
  `noise.py` (sample low-rank perturbations), `perturb.py` (apply them via forward hooks),
  `fitness.py` (per-prompt rewards `[N, M]` → member weights `[N]`), `update.py` (member weights → parameter update).
- `egg/trainer.py`: `EggrollTrainer`, the rollout → reward → ES step loop. Pass a custom `es=EggrollES(...)` to swap components.
- `egg/data/`: dataset loaders that return fully preprocessed HF datasets (`input_ids` + columns the rewards need).
- `egg/rewards/`: TRL-style reward functions, `reward(completions, **columns) -> list[float]`.
- `egg/patches/`: model-specific monkeypatches.

Run (Nix, ROCm): `nix develop -c python scripts/train_gsm8k.py --population 32 --steps 200`

Run (uv): `uv sync && uv run scripts/train_gsm8k.py`. Plain PyPI `torch` is the CUDA build; ROCm users need the PyTorch ROCm index.

### Tracking experiments

Every run gets its own directory, `runs/<run_name>/` (default name: a timestamp), containing `config.json` (all hyperparameters plus the git commit and whether the tree was dirty), `metrics.jsonl`, and TensorBoard event files. Everything stays local: no account, no server.

```sh
python scripts/train_gsm8k.py --run_name sigma3e-3 --sigma 3e-3
python scripts/train_gsm8k.py --run_name sigma1e-2 --sigma 1e-2

tensorboard --logdir runs                                # curves overlaid; HParams tab compares configs
python scripts/compare_runs.py --sort best_test_reward   # terminal table of differing hparams + metrics
```

To track from your own script, use `Tracker(log_dir, name, [config, ...], ["train_reward", "test_reward"])` and pass it as `EggrollTrainer(..., tracker=tracker)`. The tracker also works as a context manager.

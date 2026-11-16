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



## Development

Code lives in `src/egg/`; entry points live in `scripts/`.

- `egg/es/`: the EGGROLL algorithm, split into swappable stages composed by `EggrollES`:
  `noise.py` (sample low-rank perturbations), `perturb.py` (apply them via forward hooks),
  `fitness.py` (per-prompt rewards `[N, M]` → member weights `[N]`; `--fitness zscore|pair`), `update.py` (member weights → parameter update; `--compensate` carries what half-precision rounding drops into the next step),
  `diagnostics.py` (per-step signal stats logged next to `train_reward`: `flipped`, `tied`, `pairs_split`, `fit_std`, `weight_max`, `step_rel`).
  Guided momentum (off by default): `guided.py` (`--guide W --guide_alpha α`) mixes the last `W` update directions into every member's perturbation, spending the share `α` of its variance on them, so each generation measures on its own prompts how much each past update is still worth and re-applies it by that: pushed again if it still pays, taken back if it overshot. Logged every step: `guide_z` (slope along the newest direction, standard normal if it is no better than a random one), `guide_z_mean`, `guide_rel`. Compare with `scripts/sweep_guide.sh`; tests run with `python -m unittest discover -s tests`.
- `egg/trainer.py`: `EggrollTrainer`, the rollout → reward → ES step loop. Pass a custom `es=EggrollES(...)` to swap components.
- `egg/data/`: dataset loaders that return fully preprocessed HF datasets (`input_ids` + columns the rewards need).
- `egg/rewards/`: TRL-style reward functions, `reward(completions, **columns) -> list[float]`.
- `egg/patches/`: model-specific monkeypatches.

Run (Nix, ROCm): `nix develop -c python scripts/train_gsm8k.py --population 32 --steps 200`

Overfit check (is the ES step working at all?): `scripts/sweep_baseline.sh` trains on the same 8 problems every step (`--train_size 8`), where `train_reward` must climb.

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

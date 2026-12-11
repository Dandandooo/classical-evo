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
  `fitness.py` (per-prompt rewards `[N, M]` → member weights `[N]`), `update.py` (member weights → parameter update).
- `egg/trainer.py`: `EggrollTrainer`, the rollout → reward → ES step loop. Pass a custom `es=EggrollES(...)` to swap components.
- `egg/data/`: dataset loaders that return fully preprocessed HF datasets (`input_ids` + columns the rewards need).
- `egg/rewards/`: TRL-style reward functions, `reward(completions, **columns) -> list[float]`.
- `egg/patches/`: model-specific monkeypatches.

Run (Nix, ROCm): `nix develop -c python scripts/train_gsm8k.py --population 32 --steps 200`

Run (uv): `uv sync && uv run scripts/train_gsm8k.py`. Plain PyPI `torch` is the CUDA build; ROCm users need the PyTorch ROCm index.

## Safe Mutation Scaling

See [SAFE_MUTATION_SCALING.md](SAFE_MUTATION_SCALING.md) for the method, code map, reproduction steps and results,
and [RUNPOD.md](RUNPOD.md) for running it on a GPU pod.

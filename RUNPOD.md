# Running the safe-mutation-scaling experiments on RunPod

Everything runs from one script, `runpod/run.sh`, in stages. Each stage saves its results to `logs/`. Finished work is
skipped if you run a stage again, so a disconnect costs at most the one job that was running.

## 1. Create the pod (once)

1. **Storage -> New Network Volume**: about 60 GB, in a Secure Cloud data center that has the GPU below. Holds the
   repo, the model (~8 GB), the datasets and all logs, so nothing is lost when the pod stops.
2. **Pods -> Deploy**:
   - GPU with **48 GB**: A40, RTX A6000, L40S or RTX 6000 Ada. 24 GB works for the 2B model, or for 4B with `GEN_BATCH=128`.
   - Template: the latest official **RunPod PyTorch** image.
   - Attach the network volume. It mounts at `/workspace`.
3. Open the pod's **Jupyter** (or its web terminal), upload `classical-evo-runpod.zip` to `/workspace`, then in a terminal:

```bash
cd /workspace && unzip -o classical-evo-runpod.zip && cd classical-evo
bash runpod/setup.sh          # checks the GPU, installs packages, downloads model + GSM8K, runs the logic tests
```

## 2. Always run inside tmux

```bash
tmux new -s egg               # start a session (reattach later with: tmux attach -t egg)
cd /workspace/classical-evo
```
Detach with `Ctrl-b` then `d`. The runs keep going when you close the browser.

## 3. Run the stages in order and check each one

| Stage | Command | What to check before moving on |
|---|---|---|
| Smoke (~10 min) | `bash runpod/run.sh smoke` | The `[estimate]` lines: time per step, peak memory, hours for each experiment. |
| 1. Sanity | `bash runpod/run.sh sanity` | Accuracy at 256 tokens should be roughly 0.7 for the 4B model, with few answers cut off. If 256 is also low, stop and look at the samples in `logs/sanity.log`. |
| 2. Probe | `bash runpod/run.sh probe` | Seed stability "good" (rank correlation > 0.9). Read the rounding-floor line. "After scaling" spread should be far smaller than before. |
| 3. Sweep (Exp. A) | `bash runpod/run.sh sweep` | `logs/figs/sweep.png` and `sweep_summary.txt`. See section 4. |
| Column sweep | `bash runpod/run.sh colsweep` | Adds layer + column scaling to the sweep (existing cells are skipped). |
| Column only | `bash runpod/run.sh colonly` | Adds column scaling without layer multipliers. |
| Training (Exp. B) | `bash runpod/run.sh train` | Uses the σ the sweep recommended for each method; override with `SIGMA_BASE=... SIGMA_SMS=...`. |
| Analyze | `bash runpod/run.sh analyze` | `logs/figs/train_summary.txt` and `train_base_vs_sms.png`. Works on partial results too. |

Or run everything unattended: `bash runpod/run.sh all`. Run smoke first anyway, to see the cost.

## 4. How to read the results

**Sweep (Experiment A).** No training. For each σ, 64 perturbed copies of the model answer the same 32 questions.
Baseline and SMS use the *same* random directions; only the per-layer scale differs.
- *Population accuracy*: how much of the model survives the mutation (damage).
- *Reliability*: does a pair's score gap reproduce on a different half of the questions? 0 = noise, 1 = real signal.
  This is the signal an ES update is built from. Error bars are about ±0.1 at 64 members.
- **The SMS claim to test:** in the third panel (signal vs damage), the SMS curve sits *above* the baseline. That means more
  reproducible signal for the same damage. Or SMS keeps the model intact at a σ where the baseline collapses.
- If the curves overlap within their error bars, report that honestly. It still documents where the σ window is.

**Training (Experiment B).** The number to report is the **95% bootstrap interval** of `sms − base` per question,
pooled over seeds. "Interval excludes 0" is a real difference. The per-seed numbers show consistency. "zero-signal
steps" is the share of steps where every member scored the same, so nothing was updated.

## 5. Cost and speed

- RunPod bills per second while the pod runs. **Stop the pod** when a stage finishes and you are not starting another.
  The volume keeps everything; stopped pods and volumes cost only storage.
- **Run seeds in parallel** to finish sooner at the same total cost. First run `probe` and `sweep` once. Then start one pod
  per seed, all attached to the same volume, each with its own tmux:
  `SEEDS="0" bash runpod/run.sh train`, `SEEDS="1" ...`, `SEEDS="2" ...`. They write different files, so this is safe.
  Run `analyze` from one pod at the end.
- Smaller or shorter options if the estimate is too high: `STEPS=60`, `MODEL=Qwen/Qwen3.5-2B LOGS=logs_2b`, or
  `SWEEP_ALPHAS=1.0` (one SMS strength instead of two).
- **Faster kernels (optional):** `FAST_KERNELS=1 bash runpod/setup.sh` installs flash-linear-attention, which replaces the
  slow pure-PyTorch fallback Qwen3.5 uses for its linear-attention layers. Afterwards, rerun the smoke stage
  (`rm -r logs/smoke` first) and check two things: the step time dropped, and sanity accuracy matches the first smoke
  run. If anything breaks, `pip uninstall -y flash-linear-attention`.

## 6. If something goes wrong

- **Out of GPU memory** during training: `GEN_BATCH=128 bash runpod/run.sh train` (64 on a 24 GB card). During the sweep
  it halves the batch by itself.
- **A run stopped half way:** just run the same stage again. Finished runs are skipped. The sweep resumes cell by cell.
  A training run that was cut off restarts that seed from step 0.
- **The script printed FAILED:** the last 30 lines of the log are shown; the full log is in `logs/`.

## 7. Settings you can change (environment variables)

`MODEL`, `LOGS`, `MAX_NEW` (256), `SEEDS` ("0 1 2"), `POP` (32), `PROMPTS` (8 per step), `STEPS` (100), `LR` (1e-3),
`EVAL_SIZE` (200), `EVAL_EVERY` (20), `ALPHA` (0.5), `SCALE_UPDATE` (True), `SIGMA_BASE` / `SIGMA_SMS` (from sweep),
`TAG_BASE` / `TAG_SMS` (log names; change them when running variants), `GEN_BATCH`,
`SWEEP_SIGMAS` (1e-3,2e-3,3e-3,4e-3), `SWEEP_ALPHAS` (0.5,1.0), `SWEEP_PROMPTS` (32), `SWEEP_POP` (64),
`PROBE_PROMPTS` (8), `PROBE_POP` (8).

## Design notes

- 256 new tokens per answer: with 64 tokens, 98% of answers were cut off and nearly every reward was 0
  (see `results/safe_mutation_scaling/sanity.json`). Population 32, 8 prompts per step, 200 test questions.
- The sensitivity probe uses 8 fixed prompts and fixed noise, identical for every seed. It is computed once and cached
  (`logs/sens_cache.json`), so all seeds use the same multipliers.
- Extra stages before training: sanity check, probe trust checks, and the σ sweep.
- Training logs `member_std` (0 = a step that changed nothing), minutes and peak GPU memory. Per-question test results
  are saved, so base and SMS can be compared question by question (paired design).
- Training evaluates once more after the last step, so the final weights are always evaluated.

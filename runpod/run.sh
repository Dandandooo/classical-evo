#!/usr/bin/env bash
# Runs the safe-mutation-scaling experiments in stages. Run inside tmux so a closed browser tab cannot kill it:
#
#   bash runpod/run.sh smoke     # ~10 min: sanity check on 20 questions + 2 timed training steps -> time/cost estimate
#   bash runpod/run.sh sanity    # step 1: unperturbed model on 200 questions at 64/128/256/384 new tokens
#   bash runpod/run.sh probe     # step 2: sensitivity probe + trust checks (seed stability, rounding floor)
#   bash runpod/run.sh sweep     # step 3 / Experiment A: sigma window, no training (resumable)
#   bash runpod/run.sh train     # Experiment B: base vs sms training, every seed (finished runs are skipped)
#   bash runpod/run.sh analyze   # tables + figures for whatever has finished
#   bash runpod/run.sh colonly   # column scaling ALONE (no layer multipliers), ~30-45 min
#   bash runpod/run.sh colsweep  # add column scaling (layer + column) to the existing sweep, ~20 min
#   bash runpod/run.sh all       # sanity -> probe -> sweep -> train -> analyze
#
# Every setting below can be overridden from the command line, e.g.
#   SEEDS="1" STEPS=60 bash runpod/run.sh train
#   MODEL=Qwen/Qwen3.5-2B LOGS=logs_2b bash runpod/run.sh all
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" HF_HOME="${HF_HOME:-/workspace/hf_cache}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

# ---- settings ----------------------------------------------------------------------------------------------------
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
LOGS="${LOGS:-logs}"                       # all output goes here (keep it on /workspace)
MAX_NEW="${MAX_NEW:-256}"                  # new tokens per answer (64 cuts off most answers)
# Experiment B (training)
SEEDS="${SEEDS:-0 1 2}"
POP="${POP:-32}"                           # population (even)
PROMPTS="${PROMPTS:-8}"                    # prompts per step
STEPS="${STEPS:-100}"
LR="${LR:-1e-3}"
EVAL_SIZE="${EVAL_SIZE:-200}"
EVAL_EVERY="${EVAL_EVERY:-20}"
ALPHA="${ALPHA:-0.5}"                      # SMS strength used for training
SCALE_UPDATE="${SCALE_UPDATE:-True}"
SIGMA_BASE="${SIGMA_BASE:-}"               # empty = take the recommendation from the sweep (else 1e-3)
SIGMA_SMS="${SIGMA_SMS:-}"
TAG_BASE="${TAG_BASE:-base}"
TAG_SMS="${TAG_SMS:-sms}"
GEN_BATCH="${GEN_BATCH:-0}"                # >0 caps rows per generate() call if the GPU runs out of memory
# Experiment A (sigma sweep)
SWEEP_SIGMAS="${SWEEP_SIGMAS:-1e-3,2e-3,3e-3,4e-3}"
SWEEP_ALPHAS="${SWEEP_ALPHAS:-0.5,1.0}"
SWEEP_PROMPTS="${SWEEP_PROMPTS:-32}"
SWEEP_POP="${SWEEP_POP:-64}"            # 32 antithetic pairs: reliability noise about +-0.1 (16 pairs: +-0.2)
SWEEP_GEN_BATCH="${SWEEP_GEN_BATCH:-256}"
# Column scaling (finer granularity): extra sweep cells, appended to the same sweep file
COL_SIGMAS="${COL_SIGMAS:-1e-3,2e-3,3e-3}"
COL_ALPHAS="${COL_ALPHAS:-0.5}"            # layer + column scaling, both at this alpha
COL_ONLY_ALPHAS="${COL_ONLY_ALPHAS:-}"     # column scaling alone (optional)
# Sensitivity probe (fixed prompts and noise: identical for every seed, computed once and cached)
PROBE="--probe_prompts ${PROBE_PROMPTS:-8} --probe_pop ${PROBE_POP:-8} --sens_cache $LOGS/sens_cache.json --col_cache $LOGS/col_cache.pt"

mkdir -p "$LOGS/train" "$LOGS/smoke" "$LOGS/figs"

# Runs python, saves the full log, shows only the progress lines. Skips the job if its log already ends in [done].
run() {
  local log=$1; shift
  if [[ -f "$log" ]] && grep -q '^\[done\]' "$log"; then echo "skip (already finished): $log"; return 0; fi
  echo; echo ">>> $(date '+%H:%M') $log"
  python -u "$@" 2>&1 | tee "$log" | grep --line-buffered -E '^(\[(run|sms|sanity|probe|sweep)\]|step|Traceback|.*Error)'
  local rc=${PIPESTATUS[0]}
  if [[ $rc -ne 0 ]]; then echo "FAILED (exit $rc). Last lines of $log:"; tail -n 30 "$log"; exit "$rc"; fi
}

sigma_for() {  # $1 = base|sms: explicit setting, else the sweep's recommendation, else 1e-3
  local explicit=$2 key=$1
  [[ "$key" == sms ]] && key="sms_a$(python -c "print(f'{float($ALPHA):g}')")"
  if [[ -n "$explicit" ]]; then echo "$explicit"; return; fi
  python - "$LOGS/figs/sweep_recommended_sigma.json" "$key" <<'EOF'
import json, os, sys
p, k = sys.argv[1], sys.argv[2]
print(json.load(open(p)).get(k, 1e-3) if os.path.exists(p) else 1e-3)
EOF
}

stage_smoke() {
  run "$LOGS/smoke/sanity.log" scripts/sanity_eval.py --model "$MODEL" --eval_size 20 --token_limits "128,$MAX_NEW" \
      --batch_size 20 --out "$LOGS/smoke/sanity.json"
  rm -f "$LOGS/smoke/timing.log"
  run "$LOGS/smoke/timing.log" scripts/train_sms.py --mode base --model "$MODEL" --population "$POP" \
      --prompts_per_step "$PROMPTS" --steps 2 --eval_every 100 --eval_size 8 --max_new_tokens "$MAX_NEW" \
      --gen_batch "$GEN_BATCH" --seed 0
  python - "$LOGS/smoke/timing.log" "$STEPS" "$SEEDS" "$EVAL_SIZE" "$EVAL_EVERY" "$POP" "$PROMPTS" "$SWEEP_SIGMAS" "$SWEEP_ALPHAS" "$SWEEP_PROMPTS" "$SWEEP_POP" <<'EOF'
import re, sys
log, steps, seeds, ev, every, pop, m, sig, alp, sp, spop = sys.argv[1:]
mins = [float(x) for x in re.findall(r"^step \d+ train_reward .* minutes ([\d.]+)", open(log).read(), re.M)]
mem = re.findall(r"mem_gb ([\d.]+)", open(log).read())
step = mins[1] - mins[0]  # step 1 alone: no eval, no warm-up
steps, n_seeds, pop, m = int(steps), len(seeds.split()), int(pop), int(m)
evals = (steps // int(every) + 1) * int(ev) / (pop * m)  # an eval of E questions ~ E / (pop*m) of a step
train_h = 2 * n_seeds * (steps + evals) * step / 60
cells = len(sig.split(",")) * (1 + len(alp.split(",")))
sweep_h = cells * (int(sp) * int(spop)) / (pop * m) * step / 60
print(f"\n[estimate] one training step ({pop} members x {m} prompts): {step:.2f} min | peak GPU memory {mem[-1] if mem else '?'} GB")
print(f"[estimate] probe + checks: ~5 probes, see the [probe] lines when it runs")
print(f"[estimate] sweep (Experiment A): {cells} cells -> about {sweep_h:.1f} h")
print(f"[estimate] training (Experiment B): 2 methods x {n_seeds} seeds x {steps} steps -> about {train_h:.1f} h")
print("[estimate] multiply by your pod's $/h; split seeds across pods to finish sooner (see RUNPOD.md)")
EOF
}

stage_sanity() {
  run "$LOGS/sanity.log" scripts/sanity_eval.py --model "$MODEL" --eval_size 200 --token_limits "64,128,256,384" \
      --batch_size 50 --out "$LOGS/sanity.json"
}

stage_probe() {
  run "$LOGS/probe_check.log" scripts/probe_check.py --model "$MODEL" $PROBE --alpha "$ALPHA" --out "$LOGS/probe_check.json"
}

stage_sweep() {
  run "$LOGS/sigma_sweep.log" scripts/sigma_sweep.py --model "$MODEL" $PROBE --sigmas "$SWEEP_SIGMAS" \
      --alphas "$SWEEP_ALPHAS" --population "$SWEEP_POP" --n_prompts "$SWEEP_PROMPTS" --max_new_tokens "$MAX_NEW" \
      --gen_batch "$SWEEP_GEN_BATCH" --out "$LOGS/sigma_sweep.json"
  python scripts/analyze.py sweep --sweep "$LOGS/sigma_sweep.json" --out "$LOGS/figs" | tee "$LOGS/figs/sweep_summary.txt"
}

stage_colsweep() {
  # Only the new configurations run: the sweep file already holds the baseline and layer-scaling cells.
  rm -f "$LOGS/col_sweep.log"
  run "$LOGS/col_sweep.log" scripts/sigma_sweep.py --model "$MODEL" $PROBE --sigmas "$COL_SIGMAS" --alphas "" \
      --col_alphas "$COL_ALPHAS" --col_only_alphas "$COL_ONLY_ALPHAS" --population "$SWEEP_POP" \
      --n_prompts "$SWEEP_PROMPTS" --max_new_tokens "$MAX_NEW" --gen_batch "$SWEEP_GEN_BATCH" --out "$LOGS/sigma_sweep.json"
  python scripts/analyze.py sweep --sweep "$LOGS/sigma_sweep.json" --out "$LOGS/figs" | tee "$LOGS/figs/sweep_summary.txt"
}

stage_colonly() {
  # Column scaling ALONE (no layer multipliers), at the same sigmas as the main sweep. Existing cells are skipped,
  # so with the old sigma_sweep.json in $LOGS only the new col_a cells run (~30-45 min on an L40S).
  rm -f "$LOGS/colonly_sweep.log"
  run "$LOGS/colonly_sweep.log" scripts/sigma_sweep.py --model "$MODEL" $PROBE --sigmas "${COLONLY_SIGMAS:-1e-3,2e-3,3e-3,4e-3}" \
      --alphas "" --col_alphas "" --col_only_alphas "${COLONLY_ALPHA:-0.5}" --population "$SWEEP_POP" \
      --n_prompts "$SWEEP_PROMPTS" --max_new_tokens "$MAX_NEW" --gen_batch "$SWEEP_GEN_BATCH" --out "$LOGS/sigma_sweep.json"
  python scripts/analyze.py sweep --sweep "$LOGS/sigma_sweep.json" --out "$LOGS/figs" | tee "$LOGS/figs/sweep_summary.txt"
}

stage_train() {
  local sb ss
  sb=$(sigma_for base "$SIGMA_BASE"); ss=$(sigma_for sms "$SIGMA_SMS")
  echo "training sigma: $TAG_BASE=$sb  $TAG_SMS=$ss  (alpha=$ALPHA, seeds: $SEEDS)"
  local common="--model $MODEL --population $POP --prompts_per_step $PROMPTS --steps $STEPS --lr $LR \
      --max_new_tokens $MAX_NEW --eval_size $EVAL_SIZE --eval_every $EVAL_EVERY --gen_batch $GEN_BATCH"
  for seed in $SEEDS; do   # base and sms alternate, so every finished seed is a complete pair
    run "$LOGS/train/${TAG_BASE}_seed$seed.log" scripts/train_sms.py --mode base $common --sigma "$sb" --seed "$seed" \
        --eval_out "$LOGS/train/${TAG_BASE}_seed${seed}_eval.json"
    run "$LOGS/train/${TAG_SMS}_seed$seed.log" scripts/train_sms.py --mode sms $common --sigma "$ss" --seed "$seed" \
        $PROBE --alpha "$ALPHA" --scale_update "$SCALE_UPDATE" --report "$LOGS/train/${TAG_SMS}_seed${seed}_report.json" \
        --eval_out "$LOGS/train/${TAG_SMS}_seed${seed}_eval.json"
  done
}

stage_analyze() {
  [[ -f "$LOGS/sigma_sweep.json" ]] && python scripts/analyze.py sweep --sweep "$LOGS/sigma_sweep.json" --out "$LOGS/figs" \
      | tee "$LOGS/figs/sweep_summary.txt"
  ls "$LOGS"/train/*_seed*.log >/dev/null 2>&1 && python scripts/analyze.py train --logs "$LOGS/train" \
      --tags "$TAG_BASE,$TAG_SMS" --seeds "$(echo $SEEDS | tr ' ' ,)" --out "$LOGS/figs" | tee "$LOGS/figs/train_summary.txt"
  echo "Figures and summaries are in $LOGS/figs"
}

case "${1:-}" in
  smoke) stage_smoke ;;
  sanity) stage_sanity ;;
  probe) stage_probe ;;
  sweep) stage_sweep ;;
  colsweep) stage_colsweep ;;
  colonly) stage_colonly ;;
  train) stage_train ;;
  analyze) stage_analyze ;;
  all) stage_sanity; stage_probe; stage_sweep; stage_train; stage_analyze ;;
  *) sed -n '2,16p' "$0"; exit 1 ;;
esac

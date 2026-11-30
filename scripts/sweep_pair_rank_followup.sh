#!/usr/bin/env bash
# Follow-up to sweep_pair_rank.sh: is gap_rank's decline the fitness or the 1.7e-3 lr? Short step_rel probes, then the
# per-pair gap_rank run at the baseline lr.
set -u
cd "$(dirname "$0")/.."
common=(--model Qwen/Qwen3.5-2B --population 32 --prompts_per_step 8 --eval_every 10)
run() { name=$1; shift; echo "=== $name $(date +%T)"; nix develop -c python scripts/train_gsm8k.py "${common[@]}" --run_name "$name" "$@" > "runs/$name.log" 2>&1 || echo "FAILED $name"; }
probe=(--steps 6 --eval_size 16)
run probe_base "${probe[@]}"
run probe_pair_gaprank "${probe[@]}" --pair_prompts True --fitness gap_rank --lr 1.7e-3
run probe_gaprank "${probe[@]}" --fitness gap_rank --lr 1.7e-3
run pg_pair_gaprank_lr1e-3 --steps 40 --eval_size 256 --pair_prompts True --fitness gap_rank
echo "=== done $(date +%T)"

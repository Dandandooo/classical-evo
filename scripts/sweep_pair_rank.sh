#!/usr/bin/env bash
# Per-pair prompts x rank fitness, 2x2 on Qwen3.5-2B GSM8K (fresh problems every step). Runs sequentially.
set -u
cd "$(dirname "$0")/.."
common=(--model Qwen/Qwen3.5-2B --population 32 --prompts_per_step 8 --steps 40 --eval_every 10 --eval_size 256)
run() { name=$1; shift; echo "=== $name $(date +%T)"; nix develop -c python scripts/train_gsm8k.py "${common[@]}" --run_name "$name" "$@" > "runs/$name.log" 2>&1 || echo "FAILED $name"; }
run pg_pair_gaprank --pair_prompts True --fitness gap_rank --lr 1.7e-3
run pg_base
run pg_pair_zscore --pair_prompts True
run pg_gaprank --fitness gap_rank --lr 1.7e-3
echo "=== done $(date +%T)"

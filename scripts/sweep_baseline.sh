#!/usr/bin/env bash
# Overfit check for plain EGGROLL: the same 8 problems every step, so with greedy decoding a member's fitness is a
# deterministic function of its weights and train_reward must climb if the ES step is doing its job.
# Runs land in runs/overfit_<name>.
# Usage: scripts/sweep_baseline.sh [name ...]   (no names runs all of them)
set -u
cd "$(dirname "$0")/.."
COMMON=(--model Qwen/Qwen3.5-2B --population 32 --prompts_per_step 8 --train_size 8 --steps 30 --eval_every 10 --eval_size 64)
declare -A VARIANTS=(
  [z_lr3e-4]="--lr 3e-4"
  [z_lr1e-3]="--lr 1e-3"
  [pair_lr3e-4]="--lr 3e-4 --fitness pair"
  [z_lr1e-4]="--lr 1e-4"
)
names=("$@")
[ ${#names[@]} -eq 0 ] && names=(z_lr3e-4 z_lr1e-3 pair_lr3e-4 z_lr1e-4)
mkdir -p runs
for name in "${names[@]}"; do
  echo "### $name start $(date +%T)"
  # shellcheck disable=SC2086
  nix develop -c python scripts/train_gsm8k.py "${COMMON[@]}" --run_name "overfit_$name" ${VARIANTS[$name]} > "runs/overfit_$name.log" 2>&1
  echo "### $name exit $? $(date +%T)"
  grep -E "^step" "runs/overfit_$name.log" | cut -d' ' -f1-4 | tr '\n' ';'
  echo
done

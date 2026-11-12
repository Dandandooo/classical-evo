#!/usr/bin/env bash
# Persistent-subspace ES against plain EGGROLL on the overfit check (same 8 problems every step, see
# sweep_baseline.sh). Runs land in runs/overfit_<name>.
# Usage: scripts/sweep_subspace.sh [name ...]   (no names runs all of them)
set -u
cd "$(dirname "$0")/.."
COMMON=(--model Qwen/Qwen3.5-2B --population 32 --prompts_per_step 8 --train_size 8 --steps 30 --eval_every 10 --eval_size 64)
declare -A VARIANTS=(
  [base_lr3e-4]="--lr 3e-4"
  [sub4_adam_lr1e-4]="--subspace 4 --lr 1e-4"
  [sub4_adam_lr3e-4]="--subspace 4 --lr 3e-4"
  [sub4_sgd_lr3e-4]="--subspace 4 --subspace_optimizer sgd --lr 3e-4"
  [sub4_adam_lr1e-4_refresh10]="--subspace 4 --lr 1e-4 --subspace_refresh 10"
)
names=("$@")
[ ${#names[@]} -eq 0 ] && names=(sub4_adam_lr1e-4 sub4_sgd_lr3e-4 sub4_adam_lr3e-4 sub4_adam_lr1e-4_refresh10)
mkdir -p runs
for name in "${names[@]}"; do
  echo "### $name start $(date +%T)"
  # shellcheck disable=SC2086
  nix develop -c python scripts/train_gsm8k.py "${COMMON[@]}" --run_name "overfit_$name" ${VARIANTS[$name]} > "runs/overfit_$name.log" 2>&1
  echo "### $name exit $? $(date +%T)"
  grep -E "^step" "runs/overfit_$name.log" | cut -d' ' -f1-4 | tr '\n' ';'
  echo
done

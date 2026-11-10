#!/usr/bin/env bash
# Plain EGGROLL against mutation-momentum variants, same model, data order and budget. Runs land in runs/sweep_<name>.
# Usage: scripts/sweep_carry.sh [name ...]   (no names runs all of them)
set -u
cd "$(dirname "$0")/.."
COMMON=(--model Qwen/Qwen3.5-2B --population 32 --prompts_per_step 8 --steps 41 --eval_every 20 --eval_size 256)
declare -A VARIANTS=(
  [base]=""
  [compound_a05]="--carry 4 --carry_gain 0.5 --carry_compound True --carry_max_gain 4"
  [old_a01]="--carry 4 --carry_gain 0.1"
  [scale_a05]="--carry 4 --carry_gain 0.5"
  [upd_compound_a05]="--carry 4 --carry_gain 0.5 --carry_compound True --carry_max_gain 4 --carry_scale_eval False"
  [upd_a05]="--carry 4 --carry_gain 0.5 --carry_scale_eval False"
)
names=("$@")
[ ${#names[@]} -eq 0 ] && names=(base compound_a05 old_a01 scale_a05 upd_compound_a05 upd_a05)
mkdir -p runs
for name in "${names[@]}"; do
  echo "### $name start $(date +%T)"
  # shellcheck disable=SC2086
  nix develop -c python scripts/train_gsm8k.py "${COMMON[@]}" --run_name "sweep_$name" ${VARIANTS[$name]} > "runs/sweep_$name.log" 2>&1
  echo "### $name exit $? $(date +%T)"
  grep test_reward "runs/sweep_$name.log"
done

#!/usr/bin/env bash
# Plain EGGROLL against gated momentum on fresh prompts every step, same model, data order and budget. The number to
# read first is vel_trust: it says whether the velocity is worth anything on prompts it was not fitted to.
# Runs land in runs/gate_<name>.
# Usage: scripts/sweep_gate.sh [name ...]   (no names runs all of them)
set -u
cd "$(dirname "$0")/.."
COMMON=(--model Qwen/Qwen3.5-2B --population 32 --prompts_per_step 8 --lr 3e-4 --steps 41 --eval_every 20 --eval_size 256)
declare -A VARIANTS=(
  [base]=""
  [w8]="--gate 8"
  [w8_add]="--gate 8 --gate_floor 0"
  [w8_forced]="--gate 8 --gate_gain 1e9 --gate_floor 1"
)
names=("$@")
[ ${#names[@]} -eq 0 ] && names=(base w8 w8_add w8_forced)
mkdir -p runs
for name in "${names[@]}"; do
  echo "### $name start $(date +%T)"
  # shellcheck disable=SC2086
  nix develop -c python scripts/train_gsm8k.py "${COMMON[@]}" --run_name "gate_$name" ${VARIANTS[$name]} > "runs/gate_$name.log" 2>&1
  echo "### $name exit $? $(date +%T)"
  grep test_reward "runs/gate_$name.log"
done

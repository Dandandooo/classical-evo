#!/usr/bin/env bash
# Plain EGGROLL against guided momentum on fresh prompts every step, same model, data order and budget. The number to
# read first is guide_z: its mean over steps says whether past updates are better directions than fresh noise.
# Runs land in runs/guide_<name>.
# Usage: scripts/sweep_guide.sh [name ...]   (no names runs all of them)
set -u
cd "$(dirname "$0")/.."
COMMON=(--model Qwen/Qwen3.5-2B --population 32 --prompts_per_step 8 --lr 3e-4 --steps 41 --eval_every 20 --eval_size 256)
declare -A VARIANTS=(
  [base]=""
  [w4_a05]="--guide 4 --guide_alpha 0.5"
  [w8_a05]="--guide 8 --guide_alpha 0.5"
  [w4_a02]="--guide 4 --guide_alpha 0.2"
)
names=("$@")
[ ${#names[@]} -eq 0 ] && names=(base w4_a05 w8_a05 w4_a02)
mkdir -p runs
for name in "${names[@]}"; do
  echo "### $name start $(date +%T)"
  # shellcheck disable=SC2086
  nix develop -c python scripts/train_gsm8k.py "${COMMON[@]}" --run_name "guide_$name" ${VARIANTS[$name]} > "runs/guide_$name.log" 2>&1
  echo "### $name exit $? $(date +%T)"
  grep test_reward "runs/guide_$name.log"
done

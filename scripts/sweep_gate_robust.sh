#!/usr/bin/env bash
# Robustness sweep for gated momentum: plain EGGROLL against VelocityGate across seeds (seed also changes the prompt
# order), learning rates and gate hyperparameters. Every gated run spends 2 of its 32 members on the probe pair, so the
# budget matches the baseline exactly. One run at a time: a population-32 step needs 13-20 GB and two concurrent runs
# were measured to give only ~10% more throughput than running them back to back.
# Runs land in runs/robust_<name>; a run whose metrics already reach the last step is skipped, so the sweep resumes.
# Usage: scripts/sweep_gate_robust.sh [name ...]   (no names runs all, in the order below)
set -u
cd "$(dirname "$0")/.."
STEPS=41
COMMON=(--model Qwen/Qwen3.5-2B --population 32 --prompts_per_step 8 --steps $STEPS --eval_every 20 --eval_size 512)
ORDER=(base w8 base_s1 w8_s1 base_s2 w8_s2 w8_add w8_forced base_lr1e-3 w8_lr1e-3 w4 w16 w8_b0.8 w8_b0.95 w8_rate0.3
       base_lr1e-3_s1 w8_lr1e-3_s1 base_lr1e-3_s2 w8_lr1e-3_s2)
declare -A VARIANTS=(
  [base]="--lr 3e-4"
  [w8]="--lr 3e-4 --gate 8"
  [base_s1]="--lr 3e-4 --seed 1"
  [w8_s1]="--lr 3e-4 --gate 8 --seed 1"
  [base_s2]="--lr 3e-4 --seed 2"
  [w8_s2]="--lr 3e-4 --gate 8 --seed 2"
  [w8_add]="--lr 3e-4 --gate 8 --gate_floor 0"
  [w8_forced]="--lr 3e-4 --gate 8 --gate_gain 1e9 --gate_floor 1"
  [base_lr1e-3]="--lr 1e-3"
  [w8_lr1e-3]="--lr 1e-3 --gate 8"
  [base_lr1e-3_s1]="--lr 1e-3 --seed 1"
  [w8_lr1e-3_s1]="--lr 1e-3 --gate 8 --seed 1"
  [base_lr1e-3_s2]="--lr 1e-3 --seed 2"
  [w8_lr1e-3_s2]="--lr 1e-3 --gate 8 --seed 2"
  [w4]="--lr 3e-4 --gate 4"
  [w16]="--lr 3e-4 --gate 16"
  [w8_b0.8]="--lr 3e-4 --gate 8 --gate_beta 0.8"
  [w8_b0.95]="--lr 3e-4 --gate 8 --gate_beta 0.95"
  [w8_rate0.3]="--lr 3e-4 --gate 8 --gate_rate 0.3"
)
# Learning-rate grid: how the gate's effect grows as plain EGGROLL overshoots more. Seed-major, so every learning rate
# has one seed early on. Then the gate at lr 1e-3 without its ability to take steps back (floor 0).
for seed in 0 1 2; do
  sfx=$([ $seed -eq 0 ] && echo "" || echo "_s$seed")
  for lr in 5e-4 2e-3 3e-3; do
    VARIANTS[base_lr$lr$sfx]="--lr $lr --seed $seed"
    VARIANTS[w8_lr$lr$sfx]="--lr $lr --gate 8 --seed $seed"
    ORDER+=("base_lr$lr$sfx" "w8_lr$lr$sfx")
  done
done
VARIANTS[w8_add_lr1e-3]="--lr 1e-3 --gate 8 --gate_floor 0"
ORDER+=(w8_add_lr1e-3)
# Second grid: below the tuned rate (1e-4, 2e-4), and the two transitions (7e-4 where the gate starts to matter,
# 1.5e-3 where both start to collapse).
for seed in 0 1 2; do
  sfx=$([ $seed -eq 0 ] && echo "" || echo "_s$seed")
  for lr in 1e-4 2e-4 7e-4 1.5e-3; do
    VARIANTS[base_lr$lr$sfx]="--lr $lr --seed $seed"
    VARIANTS[w8_lr$lr$sfx]="--lr $lr --gate 8 --seed $seed"
    ORDER+=("base_lr$lr$sfx" "w8_lr$lr$sfx")
  done
done
# TPA (two-point step-size adaptation) through the same grid, seed-major. Damping 4 instead of the default 16, which
# was set for 200-step runs: at 16 the lr can barely move in 41 steps. 3e-3 and a damping-16 check at 1e-3 come last.
for seed in 0 1 2; do
  sfx=$([ $seed -eq 0 ] && echo "" || echo "_s$seed")
  for lr in 3e-4 1e-3 1.5e-3 2e-3; do
    VARIANTS[tpa_lr$lr$sfx]="--lr $lr --tpa True --tpa_damping 4 --seed $seed"
    ORDER+=("tpa_lr$lr$sfx")
  done
done
for sfx in "" _s1 _s2; do
  seed=${sfx#_s}; seed=${seed:-0}
  VARIANTS[tpa_lr3e-3$sfx]="--lr 3e-3 --tpa True --tpa_damping 4 --seed $seed"
  ORDER+=("tpa_lr3e-3$sfx")
done
VARIANTS[tpa_d16_lr1e-3]="--lr 1e-3 --tpa True --tpa_damping 16"
ORDER+=(tpa_d16_lr1e-3)
names=("$@")
[ ${#names[@]} -eq 0 ] && names=("${ORDER[@]}")
mkdir -p runs
for name in "${names[@]}"; do
  run="robust_$name"
  if grep -q "\"step\": $((STEPS - 1)), .*train_reward" "runs/$run/metrics.jsonl" 2>/dev/null; then
    echo "### $name already done"; continue
  fi
  rm -rf "runs/$run"
  echo "### $name start $(date +%T)"
  # shellcheck disable=SC2086
  nix develop -c python scripts/train_gsm8k.py "${COMMON[@]}" --run_name "$run" ${VARIANTS[$name]} > "runs/$run.log" 2>&1
  echo "### $name exit $? $(date +%T)"
  grep test_reward "runs/$run.log"
done
echo "### sweep done $(date +%T)"

#!/usr/bin/env bash
# Runs the single-agent + 9-sample self-consistency baseline for seeds 0, 1, 2 in parallel,
# 300 fixed GSM8K questions each. One file per seed, so the runs never clash; reruns resume.
#
# Usage, from the repo root with the vbtq environment active:
#   bash gsm/run_baselines.sh --stop-after 3   # smoke test: 3 questions per seed
#   bash gsm/run_baselines.sh                  # full runs (resumes the smoke-test files)
set -uo pipefail

if [ ! -f .env ]; then
  echo "No .env found. Run this from the repo root." >&2
  exit 1
fi
set -a; source .env; set +a

mkdir -p runs runs/console
MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_SLUG="${MODEL##*/}"
pids=()
names=()

for seed in 0 1 2; do
  name="self_consistency_k9_${MODEL_SLUG}_${seed}"
  GSM_RUN_SEED="$seed" GSM_OUTPUT_PATH="runs/${name}.json" \
    python -m gsm.gen_baselines --seed-policy-approved --subset 300 "$@" \
      > "runs/console/${name}.txt" 2>&1 &
  pids+=($!)
  names+=("$name")
  echo "Started ${name}"
done

echo "Watch progress with:  tail -n 1 runs/console/self_consistency_*.txt"
failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "Finished ${names[$i]}"
  else
    echo "FAILED ${names[$i]}: see runs/console/${names[$i]}.txt" >&2
    failed=1
  fi
done
exit $failed

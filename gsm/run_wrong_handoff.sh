#!/usr/bin/env bash
# Runs all 6 wrong-handoff configurations in parallel: 2 variants (silent, loud) x 3 seeds (0, 1, 2),
# 300 fixed GSM8K questions each. Each run writes its own file, so they never clash.
#
# Usage, from the repo root with the vbtq environment active:
#   bash gsm/run_wrong_handoff.sh --stop-after 3   # pilot: 3 questions per run
#   bash gsm/run_wrong_handoff.sh                  # full runs (resumes the pilot files)
set -uo pipefail

if [ ! -f .env ]; then
  echo "No .env found. Run this from the repo root." >&2
  exit 1
fi
set -a; source .env; set +a

mkdir -p runs runs/console
MODEL_SLUG="${VLLM_MODEL##*/}"
pids=()
names=()

for variant in silent loud; do
  for seed in 0 1 2; do
    name="wrong_handoff_${variant}_${MODEL_SLUG}_${seed}"
    GSM_RUN_SEED="$seed" GSM_OUTPUT_PATH="runs/${name}.json" \
      python -m gsm.gen_gsm --seed-policy-approved --subset 300 \
        --mode wrong_handoff --variant "$variant" "$@" \
        > "runs/console/${name}.txt" 2>&1 &
    pids+=($!)
    names+=("$name")
    echo "Started ${name}"
  done
done

echo "Watch progress with:  tail -f runs/console/*.txt"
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

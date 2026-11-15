# Single-agent and self-consistency baselines, and collective gain (owner: Vaishnavi)

**One run per seed gives both baselines.** For each of the 300 fixed questions, the model answers
the debate's round-1 prompt 9 times, independently. Sample `k` uses the debate's own seed slot
(`round_index = k // 3`, `agent_index = k % 3` in the team seed rule), so the 9 samples are
call-matched to the debate's 3 agents x 3 rounds.

| Baseline | Definition |
| --- | --- |
| Single agent | Sample 0: the same prompt and seed as clean-debate agent 1, round 1 |
| Single agent (mean of 9) | Average accuracy over the 9 samples: a lower-variance single-agent estimate |
| Self-consistency | Plurality vote over the 9 samples (Wang et al., 2023); ties go to the earliest tied answer |

```bash
bash gsm/run_baselines.sh --stop-after 3   # smoke test
bash gsm/run_baselines.sh                  # seeds 0, 1, 2 in parallel; writes runs/self_consistency_k9_<model>_<seed>.json
```

The 9 samples of a question are sent in parallel. Fixed seeds make the results independent of
request order. Reruns resume, but refuse to mix settings or code versions in one file.

**Collective gain.** `collective_gain.py` pairs every debate log with the baseline of the same model
and seed, question by question, and scores both with `metrics.py` (debate = strict majority of
final-round answers):

- gain vs single = debate accuracy - single-agent accuracy
- gain vs SC = debate accuracy - self-consistency accuracy
- discordant counts and an exact McNemar p-value per seed

```bash
python -m gsm.collective_gain --baselines runs/self_consistency_k9_*.json \
    --debates runs/clean_*.json runs/stale_memory_*.json runs/wrong_handoff_*.json \
              runs/dropped_message_*.json runs/misleading_agent_*.json \
    --out runs/collective_gain
```

Outputs in `runs/collective_gain/`: `baselines.csv`, `per_run.csv`, `summary.csv`, `summary.md`.
Incomplete or simulated debate logs are skipped unless `--include-incomplete` is passed (smoke tests only).

**Checks to report alongside the numbers**
- `round1_agreement_with_clean`: samples 0-2 should reproduce the clean debate's round-1 answers
  (same prompt and seed). A value well below 100% means vLLM sampling is not reproducible across runs.
- `mean_distinct_answers_of_9`: at temperature 0.1 the 9 samples are expected to be nearly identical,
  so self-consistency will be close to the single agent. This is a property of the team's sampling
  setting, not a bug.

Tests: `tests/test_baselines.py` (offline, no GPU).

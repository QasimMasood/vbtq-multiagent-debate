# Stale-memory fault (owner: Qasim)

**What it does.** In round 3, the stale agent (default: agent 1) is shown its partners'
**round-1** answers instead of their round-2 answers. Everything else is the clean run:
same prompts, same request seeds (so stale and clean runs pair question by question).

| Flag | Values | Effect |
| --- | --- | --- |
| `--mode` | `clean` (default), `stale_memory` | Which failure is switched on |
| `--variant` | `silent`, `loud` | Loud adds `(note: this message may be outdated)` to each partner answer in the stale prompt |
| `--stale-agents` | one-based IDs, default `1` | `--stale-agents 1 2` is the "2 stale agents" fallback; variant becomes `silent_2stale` |

```bash
python -m gsm.gen_gsm --seed-policy-approved --mode stale_memory --variant silent
# writes stale_memory_silent_Qwen2.5-7B-Instruct_<seed>.json
```

**Extra log fields (stale runs only; clean logs are unchanged).**
- `metadata.fault`: `type`, `visibility`, `stale_agents`, `stale_round` (3), `lag_rounds` (1), `loud_tag`.
- `questions[].fault_events`: one record per stale agent with `round`, `target_agent`,
  `source_agents`, `delivered_from_round`, `expected_from_round`, `stale_answers`,
  `fresh_answers`, `content_changed`, and `fault_applied`.

`fault_applied` is true when at least one partner's parsed answer differs between rounds 1 and 2.
When it is false, the agent got old text but the same numbers, so the fault could not change the vote.
Report `mean(fault_applied)` as the **effective trigger rate**.

`validate_log` rebuilds every prompt from the saved answers and recomputes `fault_events`, so
a mislabelled or hand-edited log is rejected. Tests: `tests/test_stale_memory.py`.

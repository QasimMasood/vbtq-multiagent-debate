# Wrong-handoff fault (owner: Vaishnavi)

**What it does.** In round 2, agent 1 is shown its partners' round-1 answers **to the previous
question in the same run** instead of the answers to its own question. The prompt still states
agent 1's own question, as a real misrouted message would. Everything else is the clean run:
same prompts for agents 2 and 3, same request seeds (so wrong-handoff and clean runs pair
question by question).

Round 2 is used so the fault has a round to spread in: agent 1's round-2 answer reaches its
partners in round 3 (RQ2), and agent 1 can also recover in round 3.

| Flag | Values | Effect |
| --- | --- | --- |
| `--mode` | `wrong_handoff` | Switches the failure on |
| `--variant` | `silent`, `loud` | Loud adds `(note: this message may be misrouted)` to each partner answer in the misrouted prompt |

```bash
GSM_RUN_SEED=0 python -m gsm.gen_gsm --seed-policy-approved --subset 300 --mode wrong_handoff --variant silent
# writes wrong_handoff_silent_Qwen2.5-7B-Instruct_0.json
```

**Donor rule.** The donor is question `question_index - 1` from the same log
(`donor_rule: "previous_question"`). Question 0 has no earlier question, so it runs clean and
its event has `donor_question_index: null` and `fault_applied: false`. The donor answers come
from the run's own saved log, so a run needs no other file and resumes correctly.

**Extra log fields (wrong-handoff runs only; clean logs are unchanged).**
- `metadata.fault`: `type`, `visibility`, `target_agents` ([1]), `handoff_round` (2),
  `donor_rule`, `loud_tag`.
- `questions[].fault_events`: one record per misrouted agent with `round`, `target_agent`,
  `source_agents`, `donor_question_index`, `delivered_answers`, `expected_answers`,
  `content_changed`, and `fault_applied`.

`fault_applied` is true when at least one partner's parsed answer differs between the donor
question and the agent's own question. Report `mean(fault_applied)` as the **effective trigger
rate** (at most 299/300, since question 0 has no donor).

`validate_log` rebuilds every prompt from the saved answers, including the donor's, and
recomputes `fault_events`, so a mislabelled or hand-edited log is rejected.
Tests: `tests/test_wrong_handoff.py` (offline, no GPU).

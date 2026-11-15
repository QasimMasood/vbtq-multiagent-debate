# Qwen calculator drift · November 8 review

Base `main` is `499a2c040a161243cffd7967c00b677988430394`. The
[November 1 spec](https://github.com/thet2z/vbtq-multiagent-debate/blob/e8fe1a716ee57f57985b5d2830d62fc41da33377/docs/TOOL_DRIFT_SPEC.md)
describes the interfaces. [Farhan’s plan, p. 7](https://823algoversefall26.slack.com/files/U0BNCGGBHNK/F0CC9C3PZ9C/team_vbtq_____aaai-27_workshop_proposal___action_plan.pdf)
assigns 300 questions for this deliverable. The [November 5 decision](https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1793929633488179)
confirms the answer seeds and sampling. The [November 10 review](https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1794364790653699)
identified activation timing as a reason to rerun another fault.

## What runs

All conditions use the checked-in 300 questions in file order (SHA-256
`ad03c04c0ef9e23e22750a9224173b9aee18e896b3833c4ae754a15c8a175ff7`).
The first asks how far Ahito ran (ground truth 16). Each agent gets the original
question in R1. In R2/R3 it also sees both peers’ previous scored responses.
For seed 0 that question gets answer seeds 0–8. Across all conditions the
zero-based rule is `run_seed * 1_000_000 + question_index * 9 + round_index * 3 + agent_index`.
The runner calls its own OpenAI-compatible client with SDK retries disabled.
The separate `src/model_client.py` helper has other defaults and is outside this path.

```text
fixed question → 3 independent agent turns in R1
                 each turn: propose a call → see reply → retry or PASS → scored answer
                 R1 answers → peer exchange → R2 answers → peer exchange → R3 answers
                 9 scored responses in the log                  3 answers → 1 majority vote
next question  → all 3 agents start with the original calculator again
```

### Choices awaiting team approval

The review configuration lives in `gsm/tool_drift_review.json`. Its null
`approval_reference` blocks real generation before the network client opens.
For a real run, save the agreed settings in a separate file and record the actual
team decision in that field. The final-answer seed approval covers only the nine
scored responses. The following choices affect the intervention and need review.

| Choice | Review implementation and reason |
| --- | --- |
| Timing and recipients | All three agents share the original interface in R1. For both drifts it switches in R2, persists through R3, and resets on each question. The activation round is configurable. |
| Precision and grammar | Base-10 arithmetic, 28 significant digits, half-even rounding. Decimal literals, parentheses, unary signs and configurable binary `+-*/`. Limit input to 160 characters and decimal exponent range to −200…200. Both response shapes serialize the same computed value. |
| Required calls | Ask the model for one arithmetic check per turn. Errors remain visible and logged. An uncooperative model can still miss the check. The configuration can allow PASS on the first decision. |
| Retry and disclosure | Every agent gets one optional second dispatch, even after success. A second decision is always sampled, including when it says PASS. Loud old-name errors disclose the available name by default. This disclosure is configurable. No automatic rename, repair, or advance notice. |
| Adapter and extra seeds | The model proposes a JSON action in an ordinary chat completion. The adapter runs it locally and gives the raw reply to that agent. Peers receive only its scored response. The two decision seeds are `offset + 2 * answer_seed + slot`, slots 0 and 1, proposed offset 10,000,000. The same slots and sampling budget in every condition prevent extra chances to reason in only one condition. |
| Traces | Separate JSON sidecar per completed question. The scored question stores its SHA-256 over canonical JSON. Resume and paired analysis replay actions, delivered replies, request hashes, usage shape and answer bindings. A crash between the two atomic writes leaves a trace that is recreated on retry. |

## Offline evidence

**MOCK ONLY.** The scripted client requests `2*6`, retries a disclosed rename,
and emits a labeled constant answer. In seed 0, question 0, these were agent 1’s
actual first replies. The transport-boundary test also checks the subsequent
answer messages of all three agents, every round, and question 1.

| Condition | R1 | R2 | R3 | Next question R1 |
| --- | --- | --- | --- | --- |
| clean_with_tool | `{"result":12}` | `{"result":12}` | `{"result":12}` | `{"result":12}` |
| loud | `{"result":12}` | `UNKNOWN_TOOL: calculator; available: calculator_v2` | same old-name error | `{"result":12}` |
| silent | `{"result":12}` | `{"output":{"value":"12"}}` | `{"output":{"value":"12"}}` | `{"result":12}` |

The loud retry sent `{"name":"calculator_v2","expression":"2*6"}` and received
`{"result":12}` in both drift rounds. Its seed-0 first trace digest was
`b9dd8c5ef95533c611fa61ebb7b8894f5f49ec80c34c5867cebfe72da4e56ce7`.
Each seed had 300 validated question/trace pairs per condition. For loud there
were 1,800 unknown-tool errors in 4,500 dispatch attempts, with 1,800 successful
renamed retries. Silent and clean each had zero errors in 2,700 attempts.
Changed-reply exposure counts were 0/300 clean, 300/300 loud, 300/300 silent.
Retry decisions that returned PASS did not count as dispatch attempts. A zero
denominator is JSON null (N/A). Mocks supply no measured token usage, latency,
Qwen behavior, or accuracy estimate.

From the repository root, the following commands reproduce the full offline check.
The three condition loops were initially run concurrently, each processing its
seeds sequentially. Each existing compatible output resumes and verifies its traces.

```bash
set -e
for variant in clean_with_tool loud silent; do
  for seed in 0 1 2; do
    name="tool_drift_${variant}_Qwen2.5-7B-Instruct_${seed}"
    GSM_RUN_SEED="$seed" GSM_OUTPUT_PATH="runs/MOCK_FULL/$name.json" \
      python3 -m gsm.gen_gsm --mode tool_drift --variant "$variant" --subset 300 --tool-mock
  done
done
for seed in 0 1 2; do
  python3 -m gsm.compare_tool_drift --mock \
    runs/MOCK_FULL/tool_drift_{clean_with_tool,loud,silent}_Qwen2.5-7B-Instruct_${seed}.json
done
```

Local SDK-enabled suites (use the project Python on another machine):

```bash
../vbtq-multiagent-debate-backup/.venv312/bin/python -m unittest discover -s tests -v
../vbtq-multiagent-debate-backup/.venv312/bin/python -m unittest discover -s gsm -p 'test_metrics.py' -v
```

The first suite includes a corruption test that moves the R2 intervention but
also recomputes the trace digest. Replay must reject the activation round.
Other checks capture outbound messages, verify paired seeds, reject swapped
sidecars or mismatched seeds, and keep failed retries out of the vote.

## GPU commands · only after configuration and cost approval

Use [the team’s serving script](https://823algoversefall26.slack.com/files/U0BNCGGBHNK/F0CFSE04AD8/serve_qwen.py)
with its existing Modal secret. It pins vLLM 0.21.0 and model/tokenizer revision
`a09a35458c702b33eeacc393d103063234e8bc28`. If the approved team endpoint is
already deployed, use its URL. Otherwise, from the directory containing the
downloaded script, the deployment command is `modal deploy serve_qwen.py`.
Set the private endpoint ending in `/v1` and its key in the local `.env`.
The commands below assume the actual approved decision file has been saved as
`runs/approved_tool_config.json` and the repository Python environment is active.

```bash
set -e
set -a
source .env
set +a
export VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct GSM_TEMPERATURE=0.1 GSM_TOP_P=1 GSM_MAX_TOKENS=2048
for seed in 0 1 2; do
  for variant in clean_with_tool loud silent; do
    name="tool_drift_${variant}_Qwen2.5-7B-Instruct_${seed}"
    GSM_RUN_SEED="$seed" GSM_OUTPUT_PATH="runs/real/$name.json" \
      python -m gsm.gen_gsm --seed-policy-approved --subset 300 --mode tool_drift \
      --variant "$variant" --tool-config runs/approved_tool_config.json
  done
  python -m gsm.compare_tool_drift \
    runs/real/tool_drift_{clean_with_tool,loud,silent}_Qwen2.5-7B-Instruct_${seed}.json
done
```

The real comparison requires all 300 fixed questions, matching metadata and
seeds, complete verified sidecars and three distinct ordered variants. It scores
every agent by round, tallies correct-to-wrong transitions among previously
correct answers, and compares final strict-majority scores on the same questions.
An absent majority scores zero. A positive paired percentage-point delta means
the drift condition scored higher than clean-with-tool.

**Workload and estimated spend.** Nine runs × 300 questions × 9 turns = 24,300
scored responses, including 8,100 final-round answers and 2,700 question-level
votes. Two additional completions per turn yield 48,600 decision calls and 72,900
total requests. Each allows 2,048 output tokens (149,299,200 total output-token
ceiling). Assuming sequential requests on one A100 40 GB, 4–10 seconds per
scored response and 0.5–1 second per decision gives 33.75–81 GPU-hours.
At $0.000583/s that is **about $71–$170 GPU-only**, before CPU, memory, startup,
checkpoint pauses, scale-down, storage, or credits. This is a planning range,
not a spending cap. Throughput and actual costs require a separately approved
timed real smoke run. [Modal pricing](https://modal.com/pricing)

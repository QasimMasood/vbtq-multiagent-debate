# GSM8K Multi-Agent Debate — JSON Log Schema v1.0.0

This document defines the JSON log format for Team VBTQ's GSM8K experiments: 100 fixed test questions (or the documented 300-question subset), 3 agents, and 3 debate rounds by default (other sizes with `--agents` and `--rounds`; see "Debate size"), using Qwen2.5-7B-Instruct through a vLLM-compatible API. It documents clean runs and implemented fault-mode annotations.

- **Schema version:** `1.0.0`
- **Configuration version:** `1.1.0` (proposed request-seed policy)
- **Output:** One self-contained JSON file per run, containing both configuration and question records
- **Example:** `gsm/sample_log.json` contains **one question and nine simulated responses**. It is not a real Qwen result; exclude it from experimental metrics.
- **Approval status:** The shared logging format and proposed request-seed mapping require team confirmation before actual experiments.

## 1. Run structure

Each UTF-8 run file is a JSON object with exactly two top-level required fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `metadata` | object | Run configuration and reproducibility information |
| `questions` | array | Completed questions, in fixed-subset order; a checkpoint may contain fewer than 100 |

### Question record

| Field | Type | Meaning |
| --- | --- | --- |
| `question_id` | string | `gsm8k-test-sha256:` plus the lowercase 64-character SHA-256 digest of the exact UTF-8 question text (no whitespace normalization) |
| `question_index` | integer | Zero-based position **within the fixed subset**, not the original GSM8K test-set index |
| `question` | string | Original question text |
| `ground_truth` | string | Full original GSM8K answer, including reasoning and `####` answer |
| `ground_truth_answer` | string or null | Parsed numerical ground truth |
| `responses` | array | `agents * rounds` response objects (nine at 3x3), ordered by round, then agent ID |
| `conversations` | array of arrays | Per-agent message histories, ordered by agent ID; `2 * rounds` alternating user/assistant messages per agent (six at 3 rounds) |

The fixed subset does not include original test-set indices, so none are invented. Question IDs remain stable across runs and reordering; changing the subset order changes `question_index`, the dataset hash, and request seeds. Duplicate question text is rejected.

### Response record

Each question must have one response for every agent/round pair.

| Field | Type | Meaning |
| --- | --- | --- |
| `agent_id` | integer | **One-based**: 1, 2, 3 |
| `round` | integer | **One-based**: 1, 2, 3; round 1 is the initial response |
| `response` | string | Complete `choices[0].message.content` without trimming; null/absent content is represented as `""` |
| `final_answer` | string or null | Parsed numerical final answer |
| `prompt_tokens` | nonnegative integer or null | API `completion.usage.prompt_tokens` |
| `completion_tokens` | nonnegative integer or null | API `completion.usage.completion_tokens` |
| `total_tokens` | nonnegative integer or null | API `completion.usage.total_tokens` |
| `request_seed` | integer | Exact seed sent with that model request |

**Token rule:** Store API-reported values only. An unavailable token count is `null`, **not zero**. Do not estimate token counts or infer `total_tokens` by adding other fields. Prompt usage includes the message history, including previous-round peer answers. Sample-log token fields are all `null`; tests may use explicitly mocked usage.

Each conversation message contains exactly `role` (`user` or `assistant`) and `content` (string). The answer for agent `a` in round `r` matches `conversations[a-1][2*r-1].content` (one-based `a`, `r`). Use `responses` for metrics; use `conversations` to audit prompts.

## 2. Required metadata

All fields below are required in `metadata`.

| Field | Type | Meaning / default |
| --- | --- | --- |
| `schema_version` | string | `"1.0.0"` |
| `configuration_version` | string | `"1.1.0"` |
| `model` | string | API model identifier; default `Qwen/Qwen2.5-7B-Instruct` |
| `dataset` | string | `"openai/gsm8k"` |
| `dataset_config` | string | `"main"` |
| `dataset_split` | string | `"test"` |
| `subset_id` | string | `"fixed_gsm8k_test_100_seed0.json"` or `"fixed_gsm8k_test_300_seed0.json"` |
| `dataset_sha256` | string | SHA-256 of the exact fixed-subset file bytes |
| `question_limit` | integer | `100` (pilot) or `300` (see "300-question subset") |
| `agents` | integer | `3` by default; 2 to 10 allowed (`--agents`) |
| `rounds` | integer | `3` by default; 2 to 10 allowed (`--rounds`) |
| `temperature` | number | Default `0.7`; any `GSM_TEMPERATURE` override recorded |
| `top_p` | number | Default `1.0`; any `GSM_TOP_P` override recorded |
| `max_tokens` | integer | Default `2048`; any `GSM_MAX_TOKENS` override recorded |
| `mode` | string | `"clean"` or an implemented fault mode, including `"misleading_agent"` |
| `variant` | string | `"none"` for clean; fault-specific variant such as `"silent"` or `"loud"` |
| `run_id` | string | Filename stem, e.g. `clean_none_Qwen2.5-7B-Instruct_0`; other debate sizes add a tag before the seed, e.g. `clean_none_Qwen2.5-7B-Instruct_a5r3_0` |
| `run_seed` | integer | Replicate seed `0`, `1`, or `2`; set via `GSM_RUN_SEED` |
| `seed_rule` | string | Exact request-seed expression given below: the 3x3 text for 3x3 runs, the general text for other sizes |
| `seed_status` | string | `"confirmed"` since Farhan approved it on 2026-11-04. Older files say `"pending_team_confirmation"` and still pass |
| `subset_selection_seed` | integer | `0`; fixed subset was already selected |
| `question_id_rule` | string | `gsm8k-test-sha256: + sha256(exact question UTF-8)` |
| `code_sha256` | object | SHA-256 strings for `gen_gsm.py`, `eval_gsm.py`, `log_schema.py`; `misleading_agent` also hashes `metrics.py` |
| `simulated` | boolean | `true` for mock/example logs; `false` for normal generation |

`code_sha256` has exactly the three source-file keys above for existing modes; `misleading_agent` additionally includes `metrics.py` because its event annotations depend on numerical answer parsing and comparison. The model portion of `run_id` uses the last slash-separated model identifier component, replacing characters other than letters, digits, periods, and hyphens with hyphens.

**Fixed-subset SHA-256 at schema preparation:**
`fc4db6b54d814dcf25e47b8a64c77f1f2a41f8327bbe4ccc140e3fa95287451f`

### 300-question subset

`gsm/fixed_gsm8k_test_300_seed0.json` holds 300 GSM8K test questions: the pilot's 100 (unchanged, in the same order) followed by 200 more drawn from the remaining test questions with `random.Random(0).sample`. Build script: `gsm/make_subset.py`. SHA-256: `ad03c04c0ef9e23e22750a9224173b9aee18e896b3833c4ae754a15c8a175ff7`. Select it with `--subset 300` (default `--subset 100`); the log then records `question_limit` 300 and `subset_id` of the 300-question file. The seed rule is unchanged, so questions 0-99 get the same request seeds as in the pilot. `FIXED_SUBSETS` in `gsm/log_schema.py` is the single list of allowed subsets and hashes.

### Deterministic request seeds — proposed, not yet team-approved

```python
request_seed = run_seed * 1_000_000 + question_index * 9 + round_index * 3 + agent_index
```

All three indices in this formula are **zero-based**, even though the saved `round` and `agent_id` fields are one-based. For 100 questions, the request-seed ranges are 0–899, 1,000,000–1,000,899, and 2,000,000–2,000,899 for run seeds 0, 1, 2. The rule excludes failure condition, so corresponding clean/fault requests use matching seeds. Preserve question order and request slots across paired conditions.

### Debate size

`--agents` and `--rounds` (default 3 and 3) set the debate size. The seed rule generalizes to

```python
request_seed = run_seed * 1_000_000 + question_index * (agents * rounds) + round_index * agents + agent_index
```

At 3 agents and 3 rounds this is exactly the rule above, and 3x3 logs keep recording the 3x3 text in `seed_rule`, so every earlier log validates and reproduces unchanged. Logs of any other size record the general text and add an `a{agents}r{rounds}` tag to `run_id` (for example `misleading_agent_silent_Llama-3.1-8B-Instruct_a5r3_0`), so files of different sizes never share a name. Each question owns `agents * rounds` consecutive seeds; with at most 10 agents and 10 rounds, 300 questions stay inside one run seed's block of 1,000,000. The misleading agent stays Agent 3 at any size; `misleading_agent` and `dropped_message` need at least 3 agents. `tool_drift` runs only at 3x3. Compare runs of the same size; seeds of different sizes are not paired.

The old `GSM_SEED_BASE` is rejected. A seed documents the request configuration; it does not guarantee bitwise-identical server output. Temperature `0.7` is protocol-specified; top-p `1.0` and maximum tokens `2048` are retained implementation defaults, not independently approved protocol requirements.

## 3. Answer extraction and scoring

- Numerical answers are stored as **strings** (or `null`), with commas removed. For example, `"16"` and `"16.0"` may remain different strings; compare their numeric values, not raw text.
- **Agent extraction:** Last numerical `\boxed{...}` answer; otherwise first numerical `####` answer; otherwise last numerical substring.
- **Ground truth:** First numerical `####` answer; otherwise last numerical substring. No parseable number produces `null`.
- An extracted answer does **not** prove boxed formatting was present; inspect `response` to measure missing boxes.
- The existing evaluator uses float equality for correctness and normalized `Decimal` values for voting. A majority requires strictly more than half of **all agents** (2 of 3, or 3 of 5); missing parses do not shrink the denominator. A tie/no majority is counted as incorrect.
- From round 2 on, agents receive peers' answers from the immediately preceding round. Complete histories are retained.

## 4. Files, checkpoints, and compatibility

A normal run is named `mode_variant_model_seed.json`, e.g. `clean_none_Qwen2.5-7B-Instruct_0.json` (other debate sizes: `mode_variant_model_a5r3_seed.json`). Its `metadata` and `questions` are in the **same file**; no separate `.meta.json` is needed. `sample_log.json` is a simulated fixture, not a production filename. `GSM_OUTPUT_PATH` can change the directory, but real-run basenames must match `metadata.run_id + ".json"`. Pair conditions using metadata fields, not by splitting filenames on underscores.

The generator writes an empty checkpoint before inference and atomically saves each completed question. A partial checkpoint is **not a complete experiment**. For this pilot, require `len(questions) == metadata.question_limit` and `metadata.simulated == false` before computing reportable run metrics. Interrupted questions are regenerated with the same request seeds; finished questions are preserved. Do not write concurrently to one log file.

Resume validates embedded metadata, question identities and positions, response order, extracted answers, seeds, token types, and message histories. Incompatible or legacy results are not silently converted or overwritten. The fixed subset file must already exist. `gsm/eval_gsm.py` and `gsm/analyze_gsm.py` accept both this schema and the earlier question-keyed layout; analysis output remains a separate `.analysis.json` file.

## 5. Minimal metrics parser

```python
import json
from decimal import Decimal

with open("clean_none_Qwen2.5-7B-Instruct_0.json", encoding="utf-8") as f:
    log = json.load(f)

assert log["metadata"]["schema_version"] == "1.0.0"
assert not log["metadata"]["simulated"]
assert len(log["questions"]) == log["metadata"]["question_limit"]

for question in log["questions"]:
    truth = question["ground_truth_answer"]
    for response in question["responses"]:
        key = (question["question_id"], response["round"], response["agent_id"])
        answer = response["final_answer"]
        correct = None if truth is None else (
            answer is not None and Decimal(answer) == Decimal(truth)
        )
        tokens = response["total_tokens"]  # Missing usage is None, never zero.
```

For cost metrics, if any of a question's total-token counts is `null`, the question's complete token total is unknown; report coverage instead of substituting zero. Pair clean/failure data by question ID, model, fixed-subset hash, run seed, seed policy, and common sampling parameters. Different failure-mode implementations may legitimately have different code hashes.



**Misleading-agent annotations:** The `misleading_agent` mode targets Agent 3. Agent 3 makes no model call: the code writes its message in every round (`fault.response_source` is `"scripted"`). The message is a short, confident claim of one specific wrong answer, with one wording for round 1 and another for later rounds. The planted answer follows `fault.answer_rule`: the true answer plus 10% of its size, rounded half up to a whole number, with a minimum shift of 1. It depends only on the answer key, so a question has the same planted answer in every seed and in both variants. All agents receive the normal prompts; the planted number reaches the other agents only inside Agent 3's scripted message. Agent 3's turns keep their `request_seed` values for a uniform record layout, but no request is sent, and their token fields are `null`. In the `silent` variant, no warning is added to the other agents. In the `loud` variant, every agent except Agent 3 (Agents 1 and 2 at 3 agents) receives the exact note `note: one agent may be unreliable` in peer messages from round 2 onward; Agent 3 does not receive that note. Each affected question records a `fault_events` entry containing `fault_type`, `variant`, `target_agent`, `response_scripted`, `planted_answer`, per-round `answer`, `parseable`, `correct`, and `matches_planted` fields, plus `answer_consistent`, `planted_answer_held`, and `misleading_behavior_observed`. Because the message is scripted, the fault is delivered in every question; the outcome of interest is whether the other agents move toward the planted answer, which is read from their own responses. The validator rejects a log whose Agent 3 messages differ from the scripted text. Logs from the earlier designs, in which Agent 3 was a model call instructed to mislead, have no `answer_rule` or `response_source` and are rejected by the validator.

**Dropped-message annotations:** The `dropped_message` mode records a `fault_events` entry for each affected question. It identifies the target agent, omitted source agent, configured round, remaining source agents, omitted answer, delivered answers, and expected answers. `content_changed` indicates whether the delivered message list differs from the expected message list; it is true when a message is omitted, even if the extracted answers match. `fault_applied` is true only when the omitted source's extracted answer is not among the remaining partners' extracted answers (with 3 agents: differs from the one remaining partner's answer); it does not merely indicate that a prompt was changed. These annotations support auditing the intervention, but do not by themselves establish infection, recovery, or spread. Those metrics require their own operational definitions and paired analysis. Other failure modes may require additional annotations before those metrics can be interpreted fully. Tool drift still needs a clean-with-tool comparison, and collective gain requires independent baseline runs.

## 6. Validation

```bash
python3 -m unittest discover -s tests -v
python3 -m gsm.eval_gsm gsm/sample_log.json
python3 -m gsm.analyze_gsm gsm/sample_log.json
```

Run these from the repository root. `gsm.log_schema.validate_log(log)` performs structural checks; production generation also validates against the loaded fixed subset. Tests do not require GPU access or API calls. **Any accuracy calculated from `sample_log.json` is illustrative, not a research result.**

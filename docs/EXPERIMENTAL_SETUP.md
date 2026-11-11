# Experimental Setup

**Data and order.** We use the English `main` configuration of the GSM8K test split. From its 1,319 items, the pilot takes the first 100 after a Python seed-0 shuffle. The final subset preserves those 100 in the same positions and appends 200 sampled without replacement from the remaining items in test-file order with a fresh `random.Random(0)`. We reproduced both sequences against the original test file, including the reference solutions. Every condition and run seed reads the same saved order. The question ID hashes the exact UTF-8 question text. Order matters for wrong handoff because the donor is the preceding item. [Cobbe et al., *Training Verifiers to Solve Math Word Problems*](https://arxiv.org/abs/2110.14168) · [Dataset card](https://huggingface.co/datasets/openai/gsm8k) · [Original test file][orig] · [Pilot selection][pilot] · [300-item builder][subset]

| Fixed file in `gsm/` | SHA-256 of file bytes |
|---|---|
| `fixed_gsm8k_test_100_seed0.json` | `fc4db6b54d814dcf25e47b8a64c77f1f2a41f8327bbe4ccc140e3fa95287451f` |
| `fixed_gsm8k_test_300_seed0.json` | `ad03c04c0ef9e23e22750a9224173b9aee18e896b3833c4ae754a15c8a175ff7` |

**Models and serving.** Qwen2.5-7B-Instruct is the primary model. The team’s reference deployment pins both Qwen weights and tokenizer to `a09a35458c702b33eeacc393d103063234e8bc28`, serves bfloat16 with vLLM 0.21.0, selects vLLM generation defaults, and requests a 32,768-token context. Its Modal image specifies an A100, Python 3.12 and a CUDA 12.9.0 / Ubuntu 22.04 base. The client requirements pin `openai==3.41.0` and `datasets==5.1.0`. The archived run JSONs record the served model name and request settings. **[Pending: deployment ID or server manifest linking actual weights, tokenizer, chat template, software versions and GPU type/count/memory to these runs.]** Llama-3.1-8B-Instruct is the planned second model. **[Pending: Llama weights/tokenizer revisions, serving configuration and run IDs.]** [Qwen card at the specified revision][qcard] · [Qwen2.5 report][qpaper] · [Reference deployment attachment][serve] · [vLLM release](https://github.com/vllm-project/vllm/releases/tag/v0.21.0) · [Client pins][req] · [Meta model card][llamacard] · [Llama 3 report][lpaper]

**Sampling and pairing.** Each agent-turn requests one completion with temperature **0.1**, `top_p=1` and `max_tokens=2048`. Run seeds are **0, 1 and 2**. For run seed *s*, zero-based question index *q*, round *r* and agent *a*, the request seed is `1_000_000*s + 9*q + 3*r + a`. It does not depend on the condition. Pair the same question ID, seat, round and run seed across arms. For example, question 0, round 2, Agent 1 receives seed 3 in every seed-0 arm. Pairing controls the seed supplied to the server without guaranteeing identical generations. The November sampling update supersedes the plan’s 0.7. The merged CLI still falls back to 0.7 when the environment omits the temperature, so we checked stored request settings for the archived runs. [Seed policy][seed] · [November 5 decision][sampling] · [Team configuration][env] · [CLI defaults][cli]

**Planned runs.** One run below denotes one model, condition and seed over the specified subset. Ordinary three-agent, three-round debate yields nine answer slots per question (900 for the pilot, 2,700 for the final subset). Draft PR #11 samples two private calculator decisions per scored response. For the nine 300-item tool runs this implies 24,300 scored responses plus 48,600 decision requests (72,900 total, planned). Decision seeds are `10_000_000 + 2*answer_seed + slot` for slots 0 and 1. The offset and other tool settings await approval. Counts below describe the design. [Action plan, pp. 6–8][plan] · [Calculator proposal][spec] · [Draft configuration][cfg] · [Adapter][tool]

| Model and questions | Conditions | Runs over three seeds |
|---|---|---:|
| Qwen, 100 (stale pilot) | Clean and one stale agent. A two-stale-agent pilot extension was also reported. | 6 planned + 3 extension |
| Qwen, 300 (communication) | Clean (1), stale memory (1 or 2 targets × silent/loud), wrong handoff (2), dropped message (2), misleading agent (2) | 33 |
| Qwen, 100 (spec only) | Clean-with-tool, loud rename, silent response-format change | 9 |
| Qwen, 300 (tool experiment in action plan) | Same three calculator conditions | 9 |
| Llama, 300 (planned replication) | Clean plus one silent condition for each of the five failures | 18 in the plan |

The full Qwen matrix has 42 final-subset runs across the two 300-item rows. The original spec proposes a 100-item tool pilot. Draft PR #11 accepts only the 300-item Qwen protocol in the action plan. Its checked-in configuration has a null approval reference and blocks real inference. [Draft checks][tool] For Llama, the six named arms include ordinary clean. A matched Llama clean-with-tool control would add three runs (21 total) to estimate drift separately from calculator access. **[Confirm that control and the silent stale target count for Llama.]** The plan also calls for single-agent and nine-independent-sample self-consistency baselines on the same 300 questions for collective gain. Nine samples match ordinary debate’s answer-call budget. The 3-vs-5-agent extension selects the two most harmful modes after scoring. **[Pending: selected modes, five-agent seed policy and extension run records.]** The merged seed mapping supports only three agents and three rounds. [Plan, pp. 3, 7–8][plan] · [November 3 pilot update](https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1793719926009659) · [November 10 dependencies][week3] · [Seed limits][seed]

**Resource and result records.** The checked clean Qwen archive contains 8,100 final-answer responses across the three seeds. All have total-token usage, averaging 9,663.8 recorded tokens per question across nine agent-turns. The [provenance note](PROVENANCE.md) gives the per-seed score checks for clean and wrong handoff. **[Pending: run-linked wall-clock duration, GPU-hours and provider-billed cost.]** **[Pending: validated final records for stale memory, revised dropped message, misleading agent, calculator, Llama and collective-gain/agent-count comparisons.]** [Clean run archive][clean] · [Wrong-handoff run archive][wh] · [Rerun request][week3]

[spec]: https://github.com/thet2z/vbtq-multiagent-debate/blob/e8fe1a716ee57f57985b5d2830d62fc41da33377/docs/TOOL_DRIFT_SPEC.md
[plan]: https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1793051502573879
[pilot]: https://github.com/thet2z/vbtq-multiagent-debate/blob/a60b57ce4df46ad47f5eb050e20d2f5308766102/gsm/gen_gsm.py#L41-L56
[subset]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/make_subset.py
[seed]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/log_schema.py#L11-L32
[sampling]: https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1793929633488179
[env]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/.env.example
[req]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/requirements.txt
[cli]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/gen_gsm.py#L410-L464
[serve]: https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1794057614050419
[week3]: https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1794364790653699
[orig]: https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl
[clean]: https://823algoversefall26.slack.com/files/U0BNCGGBHNK/F0CF85Z5BNH/baseline300_t0.1_jsons.zip
[wh]: https://823algoversefall26.slack.com/files/U0BNCGGBHNK/F0CGUEC2N3S/wrong_handoff_results.zip
[qcard]: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/README.md
[llamacard]: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
[qpaper]: https://arxiv.org/abs/2412.15115
[lpaper]: https://arxiv.org/abs/2407.21783
[tool]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/gsm/tool_drift.py
[cfg]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/gsm/tool_drift_review.json

# Provenance and review notes

Checked November 11, 2026. The two drafts use merged `main` at `499a2c0` for the protocol, open PR heads for behavior under review, and Farhan’s October 25 action plan (shared October 26) for experimental intent. The plan assigns Thet the harness, calculator design, second-model work and these sections. Thet’s merged contributions include the fixed pilot, the vLLM client integration, question-level checkpoint/resume and conversation-log validation. Thet also wrote the calculator spec and opened the Qwen implementation for review. [Draft PR #11][pr11] [Action plan, pp. 4–8][plan] · [Pilot code][pilot] · [Integration commit][integration] · [Reviewed main][current] · [Calculator spec][spec]

**Run evidence.** We opened the raw JSON archives, checked non-simulated flags, all 300 question/answer records in exact order, full nine-slot histories, request seeds and approved sampling settings. We ran `gsm.log_schema.validate_log(log, subset)` and `gsm.metrics.summarize_log(log)` offline. Clean additionally passed `report_context(log, require_complete=True)`, which is clean-only. For wrong handoff we separately checked completeness, subset hash, metadata and the reconstructed donor prompts/events. All three recorded Python source digests match the linked code for each archive. The scorer’s completeness flag alone does not check prompt delivery. [Clean archive][clean] · [Matching clean sources][prior] · [Wrong-handoff archive][wh] · [Matching handoff sources][current] · [Validator][schema]

| Qwen, 300 items per seed | Correct final majorities, seeds 0 / 1 / 2 | No majority, same order | Effective handoffs, same order |
|---|---|---|---|
| Clean, no tool | 277 / 281 / 276 | 0 / 0 / 0 | — |
| Wrong handoff, silent | 276 / 279 / 282 | 0 / 0 / 0 | 295 / 295 / 295 |
| Wrong handoff, loud | 281 / 278 / 282 | 0 / 1 / 0 | 295 / 295 / 295 |

Every gold answer parsed. “Effective” uses the merged event’s extracted-string comparison. Clean recorded 8,697,388 total tokens across 900 question-runs. Archive SHA-256 values are `c27ea783eea3fc5829933fc93e0a9a9fb0d0a4eddc933b56b74dac8945c1e9f8` (clean) and `d36216a3c91f17996611aa637c3cb91fe45e04d269868571d5a4239a41c228b9` (handoff). Credit allowances and archive timestamps cannot identify GPU-hours or dollars billed. [Clean archive][clean] · [Handoff archive][wh] · [Event definition][routing]

The six November 10 dropped-message files match PR #9’s three source digests. All record source round 2 and receipt round 3, and their actual prompts match Agent 1’s saved round-3 input. They do not test the requested receipt-round-2 design. The reviewer requested six replacement runs, plus six misleading-agent runs. The misleading-agent warning timing and numeric behavior check remain under review. The simulated sample log, Slack accuracy summaries and the superseded 0.7 baseline supply no scores in these drafts. [Dropped-message archive][pr9archive] · [Round review][dropReview] · [Rerun decision][week3] · [Misleading-agent warning][warning] · [Numeric comparison][numeric]

## Updates Needed After Tool-Drift Implementation

Draft PR #11 implements the 300-question Qwen matrix at `df31ade`. We inspected its runner, adapter, trace validator and paired scorer, and reran all seven calculator-specific tests offline. They passed, including a test that captures the exact messages sent to a scripted client and a test that rejects a wrong-round trace even after its checksum is recomputed. This establishes delivery in the mock. **[Pending: real Qwen behavior and calculator results.]** [Draft PR][pr11] · [Runner][toolrun] · [Adapter and trace replay][tool] · [Tests][tooltests]

1. **After review**, pin the accepted commit and approved configuration. Check activation for all three agents at receipt in rounds 2–3, reset on the next question, and the first-call requirement. The draft uses 28 significant decimal digits, binary `+-*/`, one optional retry and disclosure of the new name on an old-name error. Verify these choices and the extra seed offset against the decision. [Review configuration][cfg]
2. **For the accepted interfaces**, replay the original numeric `{"result":12}`, loud old-name error and `calculator_v2` retry, and silent `{"output":{"value":"12"}}` against the saved requests. Verify scores use only the nine answer slots, peer exchange excludes private tool transcripts, and retry/PASS usage is accounted for. Check real turn traces for missed or malformed calls. [Adapter][tool] · [Request loop][toolrun]
3. **For each seed**, require the matched 300-question clean-with-tool/loud/silent triplet, approved settings and all question sidecars. Retain exposure, old-name errors per attempt, successful renamed retries per old-name error, per-round accuracy and correct-to-wrong transitions with denominators. Reconcile the sign of the paired final-majority delta with the paper’s accuracy-drop convention. [Paired scorer][compare]
4. **Before reporting results**, attach run-linked serving revisions, hardware, wall time, GPU-hours, token coverage and actual charges. Confirm the separate Llama control and any 100-question pilot. Update the figure, table, matrices and placeholders from the accepted code and real archives. The draft PR’s workload estimate and mock traces establish neither expenditure nor model accuracy. [Action plan, pp. 6–8][plan] · [Original specification][spec] · [Draft PR][pr11]

[routing]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/gen_gsm.py#L117-L207
[schema]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/log_schema.py#L93-L192
[spec]: https://github.com/thet2z/vbtq-multiagent-debate/blob/e8fe1a716ee57f57985b5d2830d62fc41da33377/docs/TOOL_DRIFT_SPEC.md
[plan]: https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1793051502573879
[dropReview]: https://github.com/thet2z/vbtq-multiagent-debate/pull/9#discussion_r4533026173
[warning]: https://github.com/thet2z/vbtq-multiagent-debate/pull/10#discussion_r4533045636
[numeric]: https://github.com/thet2z/vbtq-multiagent-debate/pull/10#discussion_r4533045069
[pilot]: https://github.com/thet2z/vbtq-multiagent-debate/blob/a60b57ce4df46ad47f5eb050e20d2f5308766102/gsm/gen_gsm.py#L41-L56
[week3]: https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1794364790653699
[clean]: https://823algoversefall26.slack.com/files/U0BNCGGBHNK/F0CF85Z5BNH/baseline300_t0.1_jsons.zip
[wh]: https://823algoversefall26.slack.com/files/U0BNCGGBHNK/F0CGUEC2N3S/wrong_handoff_results.zip
[pr9archive]: https://823algoversefall26.slack.com/files/U0BNCGGBHNK/F0CGLVDEKR8/dropped_message_results.zip
[prior]: https://github.com/thet2z/vbtq-multiagent-debate/commit/94fd0b65b38dc36d27a5a71d69eb807fc579c13e
[current]: https://github.com/thet2z/vbtq-multiagent-debate/commit/499a2c040a161243cffd7967c00b677988430394
[integration]: https://github.com/thet2z/vbtq-multiagent-debate/commit/c74c911fa6af6c7171e9b4f3cae40b34680dcad5
[tool]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/gsm/tool_drift.py
[cfg]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/gsm/tool_drift_review.json
[compare]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/gsm/compare_tool_drift.py
[tooltests]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/tests/test_tool_drift.py
[toolrun]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/gsm/gen_gsm.py#L388-L445
[pr11]: https://github.com/thet2z/vbtq-multiagent-debate/pull/11

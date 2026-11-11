# Method

Three agents, each a separate conversation with the same instruction-tuned model, solve one GSM8K question over three rounds. Following Du et al., agents can revise their answers after reading their peers’ reasoning. We vary the information available to an agent and score the team’s final answer. [Du et al., ICML 2024](https://proceedings.mlr.press/v235/du24e.html) · [Debate runner][runner]

**What each agent sees.** In round 1, each agent receives only the current problem and a request for reasoning ending in a single boxed number. In round 2, each keeps its own question and answer and receives both partners’ full round-1 replies in anonymous, separately delimited blocks, followed by the original question and answer-format instruction. Round 3 retains that entire personal history and adds both partners’ round-2 replies in the same format. The runner calls the agents sequentially, but indexes peer replies by round. Even the last agent called cannot see a peer’s reply from the current round. Each new question starts three fresh conversations. Gold solutions are reserved for evaluation. [Prompt construction][routing] · [Request loop][runner]

`~mermaid
flowchart TD
    Q["One fixed question × one run seed"] --> A["Round 1 · three private solutions"]
    A --> B["Round 2 · own history + both peers’ round-1 replies"]
    B --> C["Round 3 · own history + both peers’ round-2 replies"]
    C --> V["Extract three final numbers → strict majority → compare with gold"]
    B -.-> L["Save prompts, replies, seeds and fault events"]
    C -.-> L
    L --> E["Reconstruct what reached each target"]
`~

*Figure 1. Clean message flow for one question. Table 1 specifies which input changes in each condition. A peer’s round-3 answer contributes to the vote but has no later opportunity to influence another agent.*

**Table 1. Assigned intervention and evidence of exposure.** Round numbers below are one-based. Exposure means that the input reached the recorded conversation. A change in an answer is a separate observation.

| Failure and status | Intended change to the agent’s input | How to check delivery and interpret the event |
|---|---|---|
| Stale memory · merged | In round 3, Agent 1 (Agents 1 and 2 in the two-target arm) receives peers’ round-1 replies in place of round 2. Loud labels each stale block as possibly outdated. | Rebuild the target prompt from the two source histories. The event records source rounds 1 and 2. `content_changed` compares reply text and `fault_applied` compares lists of extracted answer strings. A stale block can carry the same answer. [Routing and events][routing] |
| Wrong handoff · merged | In round 2, Agent 1 receives Agents 2 and 3’s round-1 replies to the preceding question in the same run. The prompt still asks the current question. Loud flags possible misrouting. Item 0 has no donor and follows clean routing. | Use the donor index to reconstruct Agent 1’s prompt. Compare delivered and expected peer text and extracted strings separately. A real substitution can leave the extracted answers equal. The validator checks every agent and round. [Donor and events][routing] · [Validator][schema] |
| Dropped message · PR #9, changes requested | Omit Agent 2’s reply only for Agent 1. Silent leaves the remaining block alone. Loud reports a missing message. Review requests omission of a **round-1 reply at receipt in round 2**, leaving round 3 for recovery. | The reviewed default `drop_round=2` selects the **round-2 reply at receipt in round 3**. Compare Agent 1’s saved prompt with the full two-peer prompt and verify Agent 3’s block remains. The branch flags any changed prompt. The reviewer proposes separately checking whether the omitted answer differs from the retained one. [Branch][drop] · [Timing review][dropReview] · [Trigger review][dropTrigger] |
| Misleading agent · PR #10, changes requested | Agent 3 privately receives an instruction in round 1 to defend a wrong answer. Its history carries that instruction forward. Loud currently warns Agents 1 and 2 in round 1. Review proposes warning them when they first receive Agent 3’s answer in round 2. | Inspect the three initial prompts and subsequent peer blocks. Score Agent 3’s replies against gold each round, then check whether peers adopt a particular wrong value. The branch’s behavior flag uses string inequality on parseable answers, so numerically equal formats can disagree. [Private prompt][mislead] · [Behavior flag][behavior] · [Timing][warning] · [Numeric review][numeric] |
| Calculator tool drift · draft PR #11 | All agents get the same calculator and instructions. After round 1 the shared interface changes for rounds 2–3 and resets for each question. Loud renames the tool and the old name returns an error. Silent preserves the arithmetic value but changes the successful reply format. | Replay the per-question trace against the next request hash for each agent, round and attempt. Count a question as exposed if any raw reply differs from clean dispatch of the same action. Scripted tests capture the next model input, including the old-name error or changed envelope. Peer histories contain only scored replies. [Adapter][tool] · [Exposure calculation][compare] · [Mock tests][tooltests] |

**Answer extraction and vote.** The runner saves the last numerical `\boxed{…}` in each response, falling back to the first number following `####` and then to the last numeric substring. Gold uses the latter two rules. The parser accepts signed numbers and comma grouping. The scorer takes the final round, uses the saved extraction when available, and compares numeric values as decimals. A complete record requires all nine responses. In the final three slots, an unparseable answer casts no vote and still counts toward the threshold. Two equal votes suffice even if the third is missing. One vote and two missing answers, or three different votes, yield no majority and score zero against parseable gold. The summary excludes unparseable gold from its denominator and reports the count. [Extraction][extract] · [Completeness][schema] · [Voting][scorer] · [Accuracy denominator][accuracy]

**Matched contrasts.** For each seed, accuracy drop is the comparator’s final-majority accuracy minus fault accuracy on the same ordered questions, in percentage points. Communication faults use clean debate. Calculator drift needs **clean-with-tool** because adding a calculator changes the instructions, available information and opportunities to retry. Keeping these fixed isolates the effect of changing its interface. In draft PR #11, each agent proposes an arithmetic check, sees its result or error, chooses a second call or PASS, and then answers. All three arms sample both decisions, even after a successful first call. Only the final response enters debate history or the vote. The primary comparison includes every question, including those with no observed exposure. The draft calculator comparison outputs drift minus clean-with-tool in percentage points. Negate that delta when reporting accuracy drop. [Action plan, pp. 2–3, 7][plan] · [Calculator specification][spec] · [Draft request loop][toolrun] · [Chen et al., *Learning Evolving Tools for Large Language Models*](https://arxiv.org/abs/2410.06617)

The plan also asks how often a correct agent becomes wrong in the next round (subtract the paired clean transition rate), how often the team finishes correctly on faulted questions (recovery), and how many final agents hold an identifiable injected wrong answer (spread). A missing message or changed reply format may supply no wrong value to trace. Report the eligible denominator for each measure and use N/A where no such value exists. The merged scorer supplies final accuracy, majority coverage and token totals. Propagation measures require separate analysis of the round histories and events. [Action plan, p. 3][plan] · [Scorer][accuracy]

[runner]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/gen_gsm.py#L327-L407
[routing]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/gen_gsm.py#L117-L207
[schema]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/log_schema.py#L93-L192
[scorer]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/metrics.py#L25-L132
[accuracy]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/metrics.py#L255-L361
[extract]: https://github.com/thet2z/vbtq-multiagent-debate/blob/499a2c040a161243cffd7967c00b677988430394/gsm/eval_gsm.py#L38-L59
[spec]: https://github.com/thet2z/vbtq-multiagent-debate/blob/e8fe1a716ee57f57985b5d2830d62fc41da33377/docs/TOOL_DRIFT_SPEC.md
[plan]: https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1793051502573879
[drop]: https://github.com/thet2z/vbtq-multiagent-debate/blob/bcddcd7db79f6210b9fa82d39ac4f337f8bc480e/gsm/gen_gsm.py#L230-L291
[dropReview]: https://github.com/thet2z/vbtq-multiagent-debate/pull/9#discussion_r4533026173
[dropTrigger]: https://github.com/thet2z/vbtq-multiagent-debate/pull/9#discussion_r4533027980
[mislead]: https://github.com/thet2z/vbtq-multiagent-debate/blob/0b62bdbce23ea46776320999b575209f32bf0167/gsm/gen_gsm.py#L524-L546
[behavior]: https://github.com/thet2z/vbtq-multiagent-debate/blob/0b62bdbce23ea46776320999b575209f32bf0167/gsm/gen_gsm.py#L438-L475
[warning]: https://github.com/thet2z/vbtq-multiagent-debate/pull/10#discussion_r4533045636
[numeric]: https://github.com/thet2z/vbtq-multiagent-debate/pull/10#discussion_r4533045069
[tool]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/gsm/tool_drift.py
[compare]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/gsm/compare_tool_drift.py
[tooltests]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/tests/test_tool_drift.py
[toolrun]: https://github.com/thet2z/vbtq-multiagent-debate/blob/df31ade73f50fee1529063ad7cbc612a18106db6/gsm/gen_gsm.py#L388-L445

# Calculator tool-drift experiment specification

*November 1 deliverable; drafted November 7, 2026. Design proposal, not implementation.*

**Established / approved:** Preserve three agents, three rounds, nine final answers,
Qwen2.5-7B-Instruct, and existing scoring. [Commit 9d478ae](https://github.com/thet2z/vbtq-multiagent-debate/commit/9d478ae998543c284ee650eedc26691dd55e44d9)
records Farhan's November 4 seed/sampling approval, superseding stale pending prose.
Current `main` supports fixed 100/300-question subsets. Below: **new proposals**.

**Setup:** Use the unchanged 100-question pilot, paired across conditions by
question/order, model, sampling and seeds 0/1/2. Every agent gets identical tool
instructions: one required arithmetic check plus at most one retry per round,
then a boxed answer. Calls stay within turns; peer exchange remains unchanged.
Switch the shared calculator for all agents after round 1, throughout rounds 2-3;
reset per question. Retain the original tool description without preannouncement
or automatic repair. Disable other faults.

- **Clean-with-tool:** `calculator(expression="2*6")` returns `{"result":12}`;
  deterministic arithmetic and the interface remain unchanged throughout.
- **Loud drift:** Rename to `calculator_v2`, retaining parameters/results. Old-name
  calls return `UNKNOWN_TOOL: calculator; available: calculator_v2`; the agent may
  use its retry to adapt.
- **Silent drift:** Keep the name/parameters but return `{"output":{"value":"12"}}`
  instead of `{"result":12}`: successful response, identical numerical value,
  no error or warning. Parameter renaming (`expression` to `formula`) is a separate
  future ablation, not combined with these conditions.

**Measurement:** Compare round-3 strict-majority accuracy against clean-with-tool
across all questions (paired percentage-point change; no-majority is incorrect).
Report per-round agent accuracy, correct-to-wrong transitions, unknown-tool
errors/attempts, questions receiving changed replies/errors, and successful
renamed retries/old-name errors (zero denominators: N/A). Do not assume silent
drift reduces accuracy.

**Farhan/team confirmation:** Approve subset, timing/recipients, mandatory calls,
retry/error disclosure, and calculator precision/allowed arithmetic. The engine lacks
calculator dispatch: approve a future adapter and separate traces keyed by
question/agent/round/call, containing interface version, arguments, raw result/error
and usage. Additional model-call seeds need approval without reusing final-answer
seeds. No engine, schema, prompts or configuration are changed here.

**Basis:** [ToolQA-D / ToolEVO, Section 4 and Appendix B](https://arxiv.org/abs/2410.06617)
studies mismatches in tool names, parameters and response formats. This is a
controlled GSM8K adaptation, not a reproduction of its benchmark.

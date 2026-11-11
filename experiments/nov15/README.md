# November 15 · Llama on GSM8K

Three copies of the same model solve a question independently in round 1. In rounds 2 and 3 each gets its own conversation and selected partner replies. The merged evaluator takes a strict numerical majority of the three final answers. Each faulty run is paired with clean on question, run seed, round and agent seat. The grant of Hugging Face access is user-reported. No deployment, model download, Llama generation or experimental score was part of preparation.

## Readiness on November 11

The November 15 assignment is clean plus five silent failures. The November 8 Qwen calculator experiment separately called for a clean-with-tool control. The later sampling decision supersedes the plan PDF's temperature 0.7. Use temperature 0.1, top_p 1, max_tokens 2048 and n=1. [Action plan, pp. 2–4 and 7](https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1793051502573879) · [Qasim's sampling confirmation](https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1793929633488179)

| Condition | Implementation and review | Exposure to verify |
| --- | --- | --- |
| Clean | Ready on pinned main | Ordinary two-peer prompts, all rounds |
| Silent stale memory | Ready on pinned main | Agent 1 receives partners' R1 replies in R3. Other agents receive R2. |
| Silent dropped message | Blocked. Qasim requested changes on [#9](https://github.com/thet2z/vbtq-multiagent-debate/pull/9), head `bcddcd7`. Retain config 1.1.0 and wrong-handoff validation, remove formatting churn, correct the receiving round and update events/tests. | Requested R2: agent 1 sees agent 3 alone. Old logs omit agent 2 in R3. Confirm final convention and loud wording with Farhan. |
| Silent misleading agent | Blocked. Qasim requested changes on [#10](https://github.com/thet2z/vbtq-multiagent-debate/pull/10), head `0b62bdb`. Restack after #9, confirm private prompt, use numeric comparisons and move loud warning to partner exposure. | Proposed instruction to agent 3 in R1, first peer exposure in R2. Inspect agent 3's answers in all rounds of a smoke. A correct response after injection is a valid observation. |
| Silent wrong handoff | Ready on pinned main through [#8](https://github.com/thet2z/vbtq-multiagent-debate/pull/8) | In R2 agent 1 receives the prior question's R1 peer replies. Q0 is the expected no-donor case. Up to 299/300 deliveries can differ numerically. |
| Silent tool drift | Requires integration. [#11](https://github.com/thet2z/vbtq-multiagent-debate/pull/11) is an open Qwen draft, head `df31ade`, with offline mocks and no submitted approval. Its review config blocks real runs. | Proposed shared calculator returns the ordinary envelope in R1 and a nested string value in R2–3. Verify the numeric result, actual reply delivered to the model, optional retry, peers' scored messages, and reset on the next question. |

**Archive evidence.** Bedanta's November 10 ZIP (SHA-256 `2d6bb16702a49a62e962353acb6dd9f0a3d79f5430fc90f5f22a6a749eb74fe2`) contains exactly six Qwen dropped-message JSONs, silent/loud × seeds 0/1/2. Across all 1,800 records we checked the fixed questions, labels, request seeds, target's ordinary R2 prompt and one-peer R3 delivery. The metadata says drop_round=2, but the logged receiving round is 3. No per-run metrics or misleading-agent logs are in that ZIP. Bedanta's earlier validation and scores describe those earlier files. Qasim requested six **post-fix** reruns and the full twelve Qwen JSONs, one metrics file per run, per-seed and mean accuracies, and trigger rates. Latest reply acknowledged the work. No corrected ZIP located. This gates the Week 3 handoff. [Original ZIP](https://823algoversefall26.slack.com/files/U0BNCGGBHNK/F0CGLVDEKR8/dropped_message_results.zip) · [Requested contents](https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1794253592886439) · [Rerun request](https://823algoversefall26.slack.com/archives/C0C0FMRTTGA/p1794364790653699)

**Decision for Farhan.** Ordinary clean vs silent tool drift changes both tool availability and its response format. Keep the six cells per seed. Recommend a separately labeled, paired clean-with-tool calibration **only if approved**, with extra compute budget. Alternatively report the combined difference descriptively and withhold drift-specific attribution. Replacing ordinary clean would also affect the four communication-fault comparisons. No comparator change has been made.

## Reproduce the plan offline

From the repository root in the project Python environment:

```bash
python -m experiments.nov15.run plan
python -m unittest discover -s tests -v
python -m unittest discover -s gsm -p 'test_metrics.py' -v
```

The JSON plan expands the six definitions into exactly 18 cells. Each row has an accepted implementation SHA (null for blocked modes), validation procedure, activation timing, unrun status and exact wrapper command where supported. All rows inherit the top-level data/model pins. The fixed file SHA-256 is over raw bytes. The order fingerprint hashes UTF-8 question IDs in file order, one per line including the final newline. Request seeds use zero-based indices: `1_000_000 * run_seed + 9 * question_index + 3 * round_index + agent_index`. This pairs randomness across conditions without requiring identical outputs. All supported runs use the GSM tree from merged main `499a2c040a161243cffd7967c00b677988430394`.

## Verify the serving environment before a real smoke

The canonical HF identifier is `meta-llama/Llama-3.1-8B-Instruct`. Pin model **and tokenizer** to `0e9e39f249a16976918f6564b8830bc894c89659`. The pinned repository metadata identifies LlamaForCausalLM, 8,030,261,248 BF16 parameters, and a native Jinja chat template. The SHA-256 of the decoded template string's UTF-8 bytes is `e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65`. The template supplies Llama headers, end-of-turn markers and an assistant-generation header. Send ordinary chat messages as the runner does. Leave token insertion to that tokenizer. Review Meta's Community License and Acceptable Use Policy. Use the authorized account's read token privately on the server. Redistribution of model materials carries license-copy, notice and attribution obligations. [Pinned model card](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659) · [HF metadata](https://huggingface.co/api/models/meta-llama/Llama-3.1-8B-Instruct) · [License and use policy](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct#llama-31-community-license-agreement)

Qasim's reference pins vLLM 0.21.0, BF16, neutral vLLM generation defaults and 32,768 context tokens. That vLLM version explicitly lists Llama 3.1 support. Proposed hardware is one BF16-capable A100 40 GB (about 15 GiB for weights alone, plus KV cache, activations and runtime). Run one serial client. Confirm measured KV capacity for the context on the actual GPU. Reuse the reference's server protocol, while changing the model, both revisions, endpoint identity and gated HF secret. Check the actual image, driver and CUDA compatibility at startup. [Qasim's script](https://823algoversefall26.slack.com/files/U0BNCGGBHNK/F0CFSE04AD8/serve_qwen.py) · [vLLM 0.21 supported models](https://docs.vllm.ai/en/v0.21.0/models/supported_models/) · [Server flags](https://docs.vllm.ai/en/v0.21.0/cli/serve/)

On an **approved** server, verify the resolved snapshot and runtime flags against the following configuration. Verify the tokenizer actually loaded on that server with `hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()` and render a user/assistant/user history with `apply_chat_template(..., add_generation_prompt=True)`. Check the response's stop behavior, context length, native assistant prefix, token usage and latency on the smoke. An offline render of the published template with Jinja2 3.1.6 produced four completed message boundaries (including the native system message) and the expected assistant header. GPU serving, tokenizer IDs, actual throughput and stop behavior remain untested.

Record the observed deployment in private `runs/nov15-server.json`. Replace the angle-bracket entries using the startup record. The example describes the proposed environment. A URL alias or the response's model name alone cannot establish the revision. Retain the private startup record and correlate the receipt's ordered completion IDs with server logs before publication.

```json
{
  "model": "meta-llama/Llama-3.1-8B-Instruct",
  "model_revision": "0e9e39f249a16976918f6564b8830bc894c89659",
  "tokenizer_revision": "0e9e39f249a16976918f6564b8830bc894c89659",
  "chat_template_sha256": "e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65",
  "vllm": "0.21.0", "dtype": "bfloat16", "generation_config": "vllm",
  "max_model_len": 32768, "tensor_parallel_size": 1,
  "deployment_id": "<observed deployment ID>", "image_digest": "<sha256:...>",
  "endpoint_sha256": "<hash of VLLM_BASE_URL with trailing slash removed>",
  "gpu": "<observed GPU model>", "gpu_count": 1, "gpu_memory_gib": 40,
  "cuda": "<runtime version>", "driver": "<driver version>", "torch": "<version>",
  "server_python": "<version>", "transformers": "<version>",
  "startup_evidence": "<private startup log reference, containing effective arguments and template check>"
}
```

## Real commands · after team and spend approval

Export VLLM_BASE_URL (ending in /v1) and VLLM_API_KEY privately. The wrapper sets the model, seeds and sampling in API requests regardless of the Qwen defaults in .env.example. Use a clean committed checkout and the same accepted harness for the whole matrix. Keep inputs, outputs and credentials outside version control.

```bash
# Inspect and time nine real completions on one question, in a separate smoke directory.
time python -m experiments.nov15.run run clean 0 --server runs/nov15-server.json --smoke

# Full commands for the three implemented conditions, only after smoke review.
set -e
for seed in 0 1 2; do
  for mode in clean stale_memory wrong_handoff; do
    python -m experiments.nov15.run run "$mode" "$seed" --server runs/nov15-server.json
    python -m experiments.nov15.run validate "$mode" "$seed"
  done
done

# Full-matrix admission; currently exits with a blocker before scoring.
python -m experiments.nov15.run final-metrics
```

The wrapper records the actual Git SHA, accepted implementation SHA, hardware/software snapshot, completion IDs, expected activation, log digest and validation status next to each log. The log includes all prompts, responses, seeds, fault evidence and data checksum. Fresh attempt directories prevent accidental partial reuse. After interruption retain the partial attempt for audit; for a separately authorized retry use a fresh `--root`. Only one validated attempt per planned cell belongs in the final archive.

## Validation checklist

- Compare the remote main, code review decisions and archive against this snapshot before running. When a fault merges, pin a common accepted revision, wire its exact settings and mode-specific validator, and rerun offline tests across all six conditions. A merged flag without semantic replay is insufficient.
- Confirm the exact dataset bytes, order fingerprint, paired 3×3 seed grid, model/tokenizer, effective sampling, image, software versions, GPU and template for every run.
- Check log and receipt integrity, all 300 questions/labels, 2,700 response slots, actual completion model, distinct request IDs, rebuilt delivered prompts and events. Raw metrics.py accepts more inputs than this study. Use the experiment's final-metrics entry point for the final archive.
- Count configured targets, actual delivered fault content, and behavioral changes separately. An unchanged answer can be a genuine exposed case. Report denominators and compare answers, propagation and recovery only after admission; retain no-donor and no-change cases.
- Final-metrics returns the existing per-run strict-majority and token summaries only after all 18 cells pass. It does not calculate a tool-specific effect or invent infection/recovery/spread definitions. Trusted deployment evidence is necessary to distinguish actual inference from deliberately fabricated logs.

## Workload and tentative budget

Each real GSM turn makes one chat request, n=1. Six conditions × 3 seeds × 300 questions × 3 rounds × 3 agents = **48,600 scored generations**, 5,400 votes and 16,200 final-round agent answers. The three supported conditions cover 9 runs, 2,700 question-runs and 24,300 generations. The calculator draft uses two additional decision calls per scored turn, including a retry decision even when the model passes. If accepted for Llama, 8,100 tool turns add 16,200 requests, for **64,800 total**. Calculator executions themselves are local arithmetic. A separate three-seed tool control under that design would add 24,300 more requests, outside the six-condition budget.

Assume one A100 40 GB, serial inference, 4–10 seconds per scored completion and 0.5–1 second per tool decision. Then (48,600 × 4–10 s + 16,200 × 0.5–1 s) gives **56.25–139.5 GPU-hours**. At $0.000583/s this consumes **$118.06–$292.78 in GPU credits** before CPU, RAM, startup, checkpoint writes, retries, scale-down and storage. Without extra tool decisions the base is 54–135 hours. A $30 balance, if actually available, would cover only part of that range. Measure elapsed time over full question cycles on the approved smoke, include later-round prompt lengths, then revise the estimate and seek a spending cap. No throughput or credit balance has been measured here. [Modal resource prices](https://modal.com/pricing)

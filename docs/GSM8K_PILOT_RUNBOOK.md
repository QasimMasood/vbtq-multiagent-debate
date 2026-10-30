# Clean GSM8K pilot runbook

Prepared for code review on `codex/gsm8k-pilot-integration`, based on
`schema-v1-handoff` at `4b69fb0cf178fc5fd01e9d0623f8e1aa8f95a83f`.
No merge or real inference is included. See `GSM8K_INTEGRATION_STATUS.md` for
verification and review scope.

## Before real inference

1. Review the integration branch and run the offline tests in your checkout.
   Existing checkpoints produced by different source hashes intentionally cannot
   resume under changed code.
2. Obtain team approval for the proposed request-seed formula. The new
   `--seed-policy-approved` flag is the operator's attestation of that approval;
   it does not grant approval. Do not use it before the team approves. The JSON
   retains configuration 1.1.0 and `seed_status=pending_team_confirmation` to
   preserve the current contract. Keep the approval record outside the run JSON.
3. Confirm the server's complete sampling configuration. The client still sends
   temperature 0.7, top_p 1.0, max_tokens 2048, n=1, and the proposed request seed.
   No prompt, scoring rule, or sampling default was changed. As the existing
   schema document notes, top_p and max_tokens are retained implementation
   defaults rather than independently approved protocol requirements.
4. Record the server version, model and tokenizer revisions, chat-template hash,
   dtype, GPU/CUDA/driver, parallelism, context length, startup arguments, and
   effective generation config. Preserve that server environment for any resume.
   Request seeds alone do not guarantee identical outputs on different servers.

**Server-side sampling issue:** vLLM can load `generation_config.json` from the
model. This can supply top_k, repetition_penalty, min_p, or output limits that are
not included in schema 1.0.0. `--generation-config vllm` instead selects vLLM's
neutral defaults. Selecting between these can change the experiment; the team
must settle and record it before running. Do not silently adopt Qwen example
settings (top_p 0.8, repetition_penalty 1.05) in place of this repository's settings.

## Local setup and offline verification

Run these commands from the repository root:

```bash
python3.12 -m venv .venv312
. .venv312/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Installing the requirements is a future user action that accesses the package
index. No installation or model download was performed for this handoff. The
existing Python 3.12.16 environment was read without modification to test all
pinned packages, including OpenAI 3.41.0 and httpx2 2.16.0.

A standard-library-only run is also supported, but skips two SDK transport tests:

```bash
python3 -m unittest discover -s tests -v
```

## Configure an existing remote vLLM endpoint

Replace the endpoint and, if required, its API key. The URL includes `/v1` and
must point to the approved Qwen server. These commands do not start a server.

```bash
export VLLM_BASE_URL='https://YOUR-VLLM-HOST/v1'
export VLLM_API_KEY='EMPTY'
export VLLM_MODEL='Qwen/Qwen2.5-7B-Instruct'
export GSM_RUN_SEED=0
export GSM_TEMPERATURE=0.7
export GSM_TOP_P=1.0
export GSM_MAX_TOKENS=2048
unset GSM_SEED_BASE
```

`EMPTY` works only for a server that does not require authentication. Set the
server's actual key privately when needed. The pilot uses `gsm/gen_gsm.py` directly;
`src/model_client.py` and `src/agents.py` are generic helpers and are not used.

After permission to access the endpoint, verify its advertised model without
requesting a completion:

```bash
python - <<'PY'
import os
from gsm.gen_gsm import create_client
with create_client() as client:
    models = [model.id for model in client.models.list().data]
assert os.environ['VLLM_MODEL'] in models, models
print('Configured model is advertised:', os.environ['VLLM_MODEL'])
PY
```

This cannot verify actual weights, tokenizer revision, or hidden sampling
settings; obtain the server configuration from its operator.

## Optional server startup template (GPU host only)

Use only on an already authorized GPU host after the protocol choices above.
The exact vLLM/CUDA installation and model revision must be supplied by the
server operator; they cannot be inferred from this client repository. This is a
command template, not an instruction to provision resources or incur costs.

Set `VLLM_MODEL_REVISION` to the approved model commit and
`VLLM_GENERATION_CONFIG` to the approved `auto`, `vllm`, or config-directory value.
Use the corresponding pinned tokenizer revision; the example uses the same
commit. Do not enable a custom system prompt or custom chat template.

```bash
: "${VLLM_MODEL_REVISION:?Set the approved model commit first}"
: "${VLLM_GENERATION_CONFIG:?Set the approved generation configuration first}"
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --served-model-name Qwen/Qwen2.5-7B-Instruct \
  --revision "$VLLM_MODEL_REVISION" \
  --tokenizer-revision "$VLLM_MODEL_REVISION" \
  --generation-config "$VLLM_GENERATION_CONFIG" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768
```

Use your approved network access method to reach the server. For SSH access,
run in a separate local terminal (replace `USER@GPU-HOST`):

```bash
ssh -N -L 8000:127.0.0.1:8000 USER@GPU-HOST
```

Then set `VLLM_BASE_URL=http://127.0.0.1:8000/v1` locally. No system prompt is added
by this client; retain the pinned Qwen tokenizer's chat template. Later-round
histories can be long. A server context error should be resolved with the server
operator, without shortening prompts or changing max_tokens to force a run.

## One-question smoke test (nine requests)

Only after seed approval and endpoint readiness. The unique directory prevents
mixing smoke output with the full pilot. Keep these shell variables for later
commands; `mktemp` creates a fresh directory without overwriting existing data.

```bash
mkdir -p runs
export GSM_RUN_ROOT="$(mktemp -d "$PWD/runs/clean-pilot.XXXXXX")"
printf 'Save this run directory: %s\n' "$GSM_RUN_ROOT"
export GSM_OUTPUT_PATH="$GSM_RUN_ROOT/smoke/clean_none_Qwen2.5-7B-Instruct_0.json"
python -m gsm.gen_gsm --seed-policy-approved --stop-after 1
python -m gsm.eval_gsm "$GSM_OUTPUT_PATH"
python -m gsm.analyze_gsm "$GSM_OUTPUT_PATH"
```

This deliberately produces a **1/100 partial checkpoint**, with all nine responses
for the first fixed question. Its accuracy is diagnostic only. Inspect all nine
responses, history lengths, seeds 0 through 8, and available token counts. It is
not a one-question substitute for the pilot and must not enter pilot metrics.

## Complete 100-question clean pilot (900 requests)

Use a separate directory after reviewing the smoke output. Retain the same model,
server configuration, sampling values, and run seed. This command is one pilot
replicate (run seed 0), not all three planned seed replicates.

```bash
export GSM_OUTPUT_PATH="$GSM_RUN_ROOT/pilot/clean_none_Qwen2.5-7B-Instruct_0.json"
```

Before inference, record client provenance in the fresh run directory:

```bash
python - <<'PY'
import hashlib, json, os, platform, subprocess
from pathlib import Path
root = Path(os.environ['GSM_RUN_ROOT'])
files = ['requirements.txt', 'gsm/gen_gsm.py', 'gsm/eval_gsm.py',
         'gsm/analyze_gsm.py', 'gsm/log_schema.py',
         'gsm/fixed_gsm8k_test_100_seed0.json']
record = {
    'python': platform.python_version(),
    'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'git_status': subprocess.check_output(['git', 'status', '--short'], text=True),
    'sha256': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
    'packages': subprocess.check_output(
        [os.sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines(),
}
with (root / 'client-environment.json').open('x') as stream:
    json.dump(record, stream, indent=2)
PY
```

This provenance file supplements the run's embedded metadata without changing
schema 1.0.0. Inspect it before sharing: dependency URLs and local environment
information may contain private data. Store the operator's server manifest and team
approval record alongside it. The run JSON's source hashes intentionally retain
exactly the existing three source keys; the supplemental manifest also covers
analysis and dependencies. Now start the pilot:

```bash
python -m gsm.gen_gsm --seed-policy-approved
```

## Evaluate and analyze the completed pilot

```bash
python -m gsm.eval_gsm "$GSM_OUTPUT_PATH" --require-complete
python -m gsm.analyze_gsm "$GSM_OUTPUT_PATH" --require-complete
```

Both commands validate all 100 fixed questions and reject simulated, empty,
partial, or incompatible records in this mode. Accuracy uses the unchanged
final-round strict majority of all three agents. Analysis reports per-round
accuracy, agreement, formatting failures, and answer transitions. Analysis JSON
includes the source-file SHA-256 and diagnostic/provenance status.

An existing `.analysis.json` is never overwritten. To recompute into a new file:

```bash
python -m gsm.analyze_gsm "$GSM_OUTPUT_PATH" --require-complete \
  --output "$GSM_RUN_ROOT/pilot/review-2.analysis.json"
```

## Interruption and resume

Rerun the same generator command with the **same output path**, source files,
metadata, dataset, and server environment. To resume after reopening a shell,
restore all endpoint/settings exports and set `GSM_RUN_ROOT` to the saved directory
instead of running `mktemp` again.

```bash
export GSM_OUTPUT_PATH="$GSM_RUN_ROOT/pilot/clean_none_Qwen2.5-7B-Instruct_0.json"
python -m gsm.gen_gsm --seed-policy-approved
```

Completed questions are preserved. An interrupted question restarts all nine slots
with the same seeds. No partial-question responses are checkpointed under the
existing schema; abandoned request tokens are therefore outside the saved usage.
The SDK has a 600-second timeout and zero automatic retries, so failures surface
without invisible duplicate attempts. A timeout can still leave work running on
the server. Confirm server readiness before resuming.

The `.json.lock` file is an operational lock, not a metadata sidecar. It remains
on disk; the OS releases its lock after normal exit, Ctrl-C, or process death.
Do not delete it while any writer is running. Use local macOS/Linux storage with
reliable `flock`/atomic rename semantics; distributed filesystem behavior has not
been validated. Unreferenced `.tmp` files after a hard kill are never used as
checkpoints. Metadata/source changes require a new run directory; do not hand-edit
hashes to force resume.

## Limits and research boundaries

- No actual server or Qwen inference has been tested. A real smoke test remains.
- Missing usage remains null; costs cover retained responses only, not retries,
  abandoned questions, or server billing. No cost or real accuracy is asserted.
- Schema 1.0.0 does not retain finish_reason or server-side generation settings.
  Truncation may therefore require server logs to diagnose. No schema extension
  was introduced; do not alter max_tokens or prompts based on smoke accuracy.
- Clean-only transitions are not adjusted infection/recovery/spread measures.
  Fault modules, tool comparisons, independent baselines, and a 300-question
  extension remain out of scope.
- Legacy records remain readable for diagnostics; they cannot pass strict pilot
  reporting. Historical source hashes are accepted for evaluation but not resume
  under different code.

## Official references reviewed

- OpenAI Python SDK: https://developers.openai.com/api/reference/python
- vLLM OpenAI-compatible server: https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/
- Qwen2.5 deployment: https://qwen.readthedocs.io/en/v2.5/deployment/vllm.html

These support the client API shape, retry/timeout configuration, vLLM generation
config behavior, and tokenizer chat-template handling. They do not establish the
actual configuration of your remote endpoint.

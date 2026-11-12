"""Single-agent and 9-sample self-consistency baselines (owner: Vaishnavi).

One run per seed gives both baselines. For every question it draws 9 independent answers with
exactly the debate's round-1 prompt, using the debate's own 9 request-seed slots
(sample k uses round_index = k // 3, agent_index = k % 3 in the team seed rule):

- Single agent       = sample 0 (same prompt and seed as clean-debate agent 1, round 1).
- Self-consistency   = most common answer among the 9 samples (Wang et al., 2023).

9 samples match the debate's 9 model calls (3 agents x 3 rounds), so the comparison is
call-matched. Scoring lives in gsm/collective_gain.py; this file only generates and validates.

Usage (repo root, .env loaded):
    GSM_RUN_SEED=0 python -m gsm.gen_baselines --seed-policy-approved --subset 300
    # writes self_consistency_k9_Qwen2.5-7B-Instruct_0.json (resumes if it exists)
"""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    from .gen_gsm import initial_message, create_client
    from .log_schema import (FIXED_SUBSETS, SEED_RULE, SEED_STATUS, extract_answer,
                             question_id, request_seed, run_name)
except ImportError:
    from gen_gsm import initial_message, create_client
    from log_schema import (FIXED_SUBSETS, SEED_RULE, SEED_STATUS, extract_answer,
                            question_id, request_seed, run_name)

SCHEMA = "vbtq-baseline-v1"
MODE, VARIANT = "self_consistency", "k9"
SAMPLES = 9
SINGLE_AGENT_SAMPLE = 0
HERE = Path(__file__).resolve().parent


def sample_seed(run_seed, question_index, sample_index):
    """Sample k reuses the debate's seed slot (round k // 3, agent k % 3)."""
    return request_seed(run_seed, question_index, sample_index // 3, sample_index % 3)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_metadata(subset_path, *, model, temperature, top_p, max_tokens, run_seed,
                   question_limit, simulated=False):
    return {
        "schema": SCHEMA,
        "run_id": run_name(MODE, VARIANT, model, run_seed),
        "mode": MODE,
        "variant": VARIANT,
        "model": model,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "run_seed": run_seed,
        "samples_per_question": SAMPLES,
        "single_agent_sample_index": SINGLE_AGENT_SAMPLE,
        "prompt": "debate round-1 prompt (gen_gsm.initial_message)",
        "seed_rule": SEED_RULE + "; sample k uses round_index = k // 3, agent_index = k % 3",
        "seed_status": SEED_STATUS,
        "subset_file": Path(subset_path).name,
        "subset_sha256": _sha256(subset_path),
        "question_limit": question_limit,
        "simulated": simulated,
        "code_sha256": {name: _sha256(HERE / name)
                        for name in ("gen_baselines.py", "gen_gsm.py", "log_schema.py")},
    }


def _ask(client, metadata, question, question_index, sample_index):
    seed = sample_seed(metadata["run_seed"], question_index, sample_index)
    completion = client.chat.completions.create(
        model=metadata["model"], messages=[initial_message(question)], n=1,
        temperature=metadata["temperature"], top_p=metadata["top_p"],
        max_tokens=metadata["max_tokens"], seed=seed,
    )
    if len(completion.choices) != 1:
        raise ValueError("Expected exactly one completion choice.")
    content = completion.choices[0].message.content or ""
    usage = getattr(completion, "usage", None)
    return {
        "sample_index": sample_index,
        "agent_id": sample_index + 1,  # lets metrics.py read this log as 9 voters
        "round": 1,
        "response": content,
        "final_answer": extract_answer(content),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "request_seed": seed,
    }


def _atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_baselines(client, subset_path, output_path, metadata, *, stop_after=None, workers=SAMPLES):
    """Generate (or resume) a baseline log. The 9 samples of a question run in parallel;
    fixed seeds make the result independent of request order."""
    questions = json.loads(Path(subset_path).read_text(encoding="utf-8"))[:metadata["question_limit"]]
    if len(questions) != metadata["question_limit"]:
        raise ValueError("Subset has fewer questions than question_limit.")
    output_path = Path(output_path)
    if not metadata["simulated"] and output_path.name != metadata["run_id"] + ".json":
        raise ValueError("Output file must be named <run_id>.json.")
    if output_path.exists():
        log = json.loads(output_path.read_text(encoding="utf-8"))
        if log.get("metadata") != metadata:
            raise ValueError("Existing log was made with different settings or code; "
                             "refusing to mix them. Use a new output file.")
        validate_baseline_log(log, questions, require_complete=False)
    else:
        log = {"metadata": metadata, "questions": []}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for question_index in range(len(log["questions"]), len(questions)):
            if stop_after is not None and len(log["questions"]) >= stop_after:
                break
            data = questions[question_index]
            futures = [pool.submit(_ask, client, metadata, data["question"], question_index, k)
                       for k in range(SAMPLES)]
            responses = [f.result() for f in futures]
            log["questions"].append({
                "question_id": question_id(data["question"]),
                "question_index": question_index,
                "question": data["question"],
                "prompt": initial_message(data["question"])["content"],
                "ground_truth": data["answer"],
                "ground_truth_answer": extract_answer(data["answer"], ground_truth=True),
                "responses": responses,
            })
            validate_baseline_log(log, questions, require_complete=False)
            _atomic_json(output_path, log)
            print(f"Saved {len(log['questions'])}/{metadata['question_limit']} questions.", flush=True)
    return log


def validate_baseline_log(log, questions=None, *, require_complete=True):
    """Raise ValueError if a baseline log is malformed or was edited."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(isinstance(log, dict) and set(log) == {"metadata", "questions"}, "Bad top-level keys")
    meta, records = log["metadata"], log["questions"]
    require(meta.get("schema") == SCHEMA and meta.get("mode") == MODE and meta.get("variant") == VARIANT,
            "Not a baseline log")
    require(meta["samples_per_question"] == SAMPLES, "Wrong sample count")
    require(meta["run_id"] == run_name(MODE, VARIANT, meta["model"], meta["run_seed"]), "Run ID mismatch")
    require(len(records) <= meta["question_limit"], "Too many questions")
    if require_complete:
        require(len(records) == meta["question_limit"], "Log is incomplete")
    for index, record in enumerate(records):
        require(record["question_index"] == index, "Question order mismatch")
        if questions is not None:
            require(record["question"] == questions[index]["question"], "Question text mismatch")
            require(record["ground_truth"] == questions[index]["answer"], "Ground truth mismatch")
        require(record["question_id"] == question_id(record["question"]), "Question ID mismatch")
        require(record["prompt"] == initial_message(record["question"])["content"], "Prompt mismatch")
        require(record["ground_truth_answer"] == extract_answer(record["ground_truth"], ground_truth=True),
                "Ground-truth answer mismatch")
        responses = record["responses"]
        require(len(responses) == SAMPLES, "Each question needs 9 samples")
        for k, item in enumerate(responses):
            require(item["sample_index"] == k and item["agent_id"] == k + 1 and item["round"] == 1,
                    "Sample numbering mismatch")
            require(item["request_seed"] == sample_seed(meta["run_seed"], index, k), "Request seed mismatch")
            require(item["final_answer"] == extract_answer(item["response"]), "Parsed answer mismatch")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Single-agent and 9-sample self-consistency baselines.")
    parser.add_argument("--seed-policy-approved", action="store_true",
                        help="Same attestation as gen_gsm: the team approved the request-seed formula.")
    parser.add_argument("--subset", type=int, choices=sorted(FIXED_SUBSETS), default=300)
    parser.add_argument("--stop-after", type=int, help="Stop after this many questions (smoke test).")
    args = parser.parse_args(argv)
    if not args.seed_policy_approved:
        parser.error("Pass --seed-policy-approved (same seed policy as the debate runs).")
    subset_name, digest = FIXED_SUBSETS[args.subset]
    subset_path = HERE / subset_name
    if not subset_path.exists() or _sha256(subset_path) != digest:
        raise ValueError("Fixed subset missing or checksum mismatch.")
    metadata = build_metadata(
        subset_path,
        model=os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        temperature=float(os.environ["GSM_TEMPERATURE"]),  # no silent default: must match the debates
        top_p=float(os.getenv("GSM_TOP_P", "1.0")),
        max_tokens=int(os.getenv("GSM_MAX_TOKENS", "2048")),
        run_seed=int(os.getenv("GSM_RUN_SEED", "0")),
        question_limit=args.subset,
    )
    with create_client() as client:
        run_baselines(client, subset_path, os.getenv("GSM_OUTPUT_PATH", metadata["run_id"] + ".json"),
                      metadata, stop_after=args.stop_after)


if __name__ == "__main__":
    main()

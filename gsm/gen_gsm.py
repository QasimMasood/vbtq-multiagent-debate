import os
import hashlib
import json
from pathlib import Path

try:
    from .log_schema import SCHEMA_VERSION, CONFIG_VERSION, SEED_RULE, SEED_STATUS, question_id, extract_answer, validate_log, request_seed, run_name
except ImportError:
    from log_schema import SCHEMA_VERSION, CONFIG_VERSION, SEED_RULE, SEED_STATUS, question_id, extract_answer, validate_log, request_seed, run_name

def construct_message(agents, question, idx):
    if len(agents) == 0:
        return {"role": "user", "content": "Can you double check that your answer is correct. Please reiterate your answer, with your final answer a single numerical number, in the form \\boxed{{answer}}."}

    prefix_string = "These are the solutions to the problem from other agents: "

    for agent in agents:
        agent_response = agent[idx]["content"]
        response = "\n\n One agent solution: ```{}```".format(agent_response)

        prefix_string = prefix_string + response

    prefix_string = prefix_string + """\n\n Using the solutions from other agents as additional information, can you provide your answer to the math problem? \n The original math problem is {}. Your final answer should be a single numerical number, in the form \\boxed{{answer}}, at the end of your response.""".format(question)
    return {"role": "user", "content": prefix_string}


def construct_assistant_message(completion):
    content = completion.choices[0].message.content or ""
    return {"role": "assistant", "content": content}


def read_jsonl(path: str):
    with open(path) as fh:
        return [json.loads(line) for line in fh.readlines() if line]

def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def build_metadata(subset_path, *, model="Qwen/Qwen2.5-7B-Instruct", agents=3,
                   rounds=3, temperature=0.7, top_p=1.0, max_tokens=2048,
                   run_seed=0, simulated=False):
    if (agents, rounds) != (3, 3):
        raise ValueError("This seed policy is defined for 3 agents and 3 rounds only.")
    return {
        "schema_version": SCHEMA_VERSION,
        "configuration_version": CONFIG_VERSION,
        "model": model,
        "dataset": "openai/gsm8k",
        "dataset_config": "main",
        "dataset_split": "test",
        "subset_id": Path(subset_path).name,
        "dataset_sha256": hashlib.sha256(Path(subset_path).read_bytes()).hexdigest(),
        "question_limit": 100,
        "agents": agents,
        "rounds": rounds,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "mode": "clean",
        "variant": "none",
        "run_id": run_name("clean", "none", model, run_seed),
        "run_seed": run_seed,
        "seed_rule": SEED_RULE,
        "seed_status": SEED_STATUS,
        "subset_selection_seed": 0,
        "question_id_rule": "gsm8k-test-sha256: + sha256(exact question UTF-8)",
        "code_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("gen_gsm.py", "eval_gsm.py", "log_schema.py")
        },
        "simulated": simulated,
    }


def run_generation(client, subset_path, output_path, metadata):
    """Checkpoint only complete questions; restart an interrupted question on resume."""
    subset_path, output_path = Path(subset_path), Path(output_path)
    if hashlib.sha256(subset_path.read_bytes()).hexdigest() != metadata["dataset_sha256"]:
        raise RuntimeError("Subset changed after metadata construction.")
    questions = json.loads(subset_path.read_text(encoding="utf-8"))[:metadata["question_limit"]]
    ids = [question_id(q["question"]) for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question text in subset.")
    if output_path.exists():
        log = json.loads(output_path.read_text(encoding="utf-8"))
        if log.get("metadata") != metadata:
            raise RuntimeError("Incompatible or legacy results. Use a new output name.")
        validate_log(log, questions)
    else:
        log = {"metadata": metadata, "questions": []}
    validate_log(log, questions)
    if (metadata["mode"], metadata["variant"]) != ("clean", "none"):
        raise ValueError("Only clean/none generation is implemented; do not label clean responses as faults.")
    if not metadata["simulated"] and output_path.name != metadata["run_id"] + ".json":
        raise ValueError("Run filename must be mode_variant_model_seed.json, matching metadata.run_id.")
    if not output_path.exists():
        atomic_json(output_path, log)
    completed = {q["question_id"] for q in log["questions"]}
    agents, rounds = metadata["agents"], metadata["rounds"]
    for question_index, data in enumerate(questions):
        question = data["question"]
        if ids[question_index] in completed:
            continue
        agent_contexts = [[{"role": "user", "content": """Can you solve the following math problem? {} Explain your reasoning. Your final answer should be a single numerical number, in the form \\boxed{{answer}}, at the end of your response. """.format(question)}] for _ in range(agents)]
        responses = []
        for round_index in range(rounds):
            for agent_index, context in enumerate(agent_contexts):
                if round_index != 0:
                    others = agent_contexts[:agent_index] + agent_contexts[agent_index + 1:]
                    context.append(construct_message(others, question, 2 * round_index - 1))
                seed = request_seed(metadata["run_seed"], question_index, round_index, agent_index)
                completion = client.chat.completions.create(
                    model=metadata["model"], messages=context, n=1,
                    temperature=metadata["temperature"], top_p=metadata["top_p"],
                    max_tokens=metadata["max_tokens"], seed=seed,
                )
                message = construct_assistant_message(completion)
                context.append(message)
                usage = getattr(completion, "usage", None)
                responses.append({
                    "agent_id": agent_index + 1,
                    "round": round_index + 1,
                    "response": message["content"],
                    "final_answer": extract_answer(message["content"]),
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                    "request_seed": seed,
                })
        log["questions"].append({
            "question_id": ids[question_index],
            "question_index": question_index,
            "question": question,
            "ground_truth": data["answer"],
            "ground_truth_answer": extract_answer(data["answer"], ground_truth=True),
            "responses": responses,
            "conversations": agent_contexts,
        })
        validate_log(log, questions)
        atomic_json(output_path, log)
        print(f"Saved {len(log['questions'])} questions.")
    return log


def main():
    # Import the API client only for a real run; offline tests need no SDK or GPU.
    from openai import OpenAI
    subset_path = Path(__file__).with_name("fixed_gsm8k_test_100_seed0.json")
    if not subset_path.exists():
        raise FileNotFoundError("The fixed subset is required; refusing to generate or replace it.")
    if "GSM_SEED_BASE" in os.environ:
        raise ValueError("GSM_SEED_BASE is retired; use GSM_RUN_SEED=0, 1, or 2. See LOG_SCHEMA.md.")
    metadata = build_metadata(
        subset_path,
        model=os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        temperature=float(os.getenv("GSM_TEMPERATURE", "0.7")),
        top_p=float(os.getenv("GSM_TOP_P", "1.0")),
        max_tokens=int(os.getenv("GSM_MAX_TOKENS", "2048")),
        run_seed=int(os.getenv("GSM_RUN_SEED", "0")),
    )
    client = OpenAI(base_url=os.environ["VLLM_BASE_URL"], api_key=os.getenv("VLLM_API_KEY", "EMPTY"))
    run_generation(client, subset_path, os.getenv("GSM_OUTPUT_PATH", metadata["run_id"] + ".json"), metadata)


if __name__ == "__main__":
    main()

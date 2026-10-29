"""Versioned logging contract and legacy evaluator adapter (standard library only)."""
import hashlib
import re

try:
    from .eval_gsm import parse_answer, solve_math_problems
except ImportError:
    from eval_gsm import parse_answer, solve_math_problems

SCHEMA_VERSION = "1.0.0"
CONFIG_VERSION = "1.1.0"
SEED_RULE = "run_seed * 1_000_000 + question_index * 9 + round_index * 3 + agent_index"
SEED_STATUS = "pending_team_confirmation"


def request_seed(run_seed, question_index, round_index, agent_index):
    """Proposed 3-by-3 protocol mapping; independent of failure condition."""
    if type(run_seed) is not int or run_seed not in (0, 1, 2):
        raise ValueError("run_seed must be 0, 1, or 2")
    if type(question_index) is not int or not 0 <= question_index < 300:
        raise ValueError("question_index must be in [0, 299]")
    if any(type(index) is not int or not 0 <= index < 3 for index in (round_index, agent_index)):
        raise ValueError("round_index and agent_index must be in [0, 2]")
    return run_seed * 1_000_000 + question_index * 9 + round_index * 3 + agent_index


def run_name(mode, variant, model, run_seed):
    # Keep the API identifier separately; only its basename goes in a filename.
    model_slug = re.sub(r"[^A-Za-z0-9.-]+", "-", model.rsplit("/", 1)[-1]).strip("-")
    if not model_slug or any(not re.fullmatch(r"[a-z][a-z0-9_]*", part) for part in (mode, variant)):
        raise ValueError("Invalid run filename components")
    request_seed(run_seed, 0, 0, 0)
    return f"{mode}_{variant}_{model_slug}_{run_seed}"



def question_id(question):
    return "gsm8k-test-sha256:" + hashlib.sha256(question.encode("utf-8")).hexdigest()


def extract_answer(text, ground_truth=False):
    if ground_truth:
        return solve_math_problems(text)
    answer = parse_answer(text)
    return answer if answer is not None else solve_math_problems(text)


def validate_log(log, subset=None):
    """Reject incompatible, partial, duplicated or internally inconsistent records."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    meta = log["metadata"]
    require(meta["schema_version"] == SCHEMA_VERSION, "Unsupported schema version")
    require(meta["configuration_version"] == CONFIG_VERSION, "Unsupported configuration version")
    require(meta["seed_rule"] == SEED_RULE and meta["seed_status"] == SEED_STATUS, "Unknown seed policy")
    require(meta["run_id"] == run_name(meta["mode"], meta["variant"], meta["model"], meta["run_seed"]),
            "Run ID mismatch")
    agents, rounds = meta["agents"], meta["rounds"]
    require((agents, rounds) == (3, 3), "Seed policy currently supports only 3 agents and 3 rounds")
    require(type(agents) is int and agents > 0 and type(rounds) is int and rounds > 0,
            "Invalid agents/rounds")
    require(isinstance(log["questions"], list), "questions must be a list")
    seen_ids, seen_indices = set(), set()
    for q in log["questions"]:
        index = q["question_index"]
        require(type(index) is int and 0 <= index < meta["question_limit"], "Invalid question index")
        require(q["question_id"] == question_id(q["question"]), "Question ID mismatch")
        require(q["question_id"] not in seen_ids and index not in seen_indices, "Duplicate question")
        seen_ids.add(q["question_id"])
        seen_indices.add(index)
        if subset is not None:
            require(index < len(subset), "Question outside subset")
            require(q["question"] == subset[index]["question"] and q["ground_truth"] == subset[index]["answer"],
                    "Question does not match fixed subset")
        require(q["ground_truth_answer"] == extract_answer(q["ground_truth"], ground_truth=True),
                "Ground truth extraction mismatch")
        require(len(q["responses"]) == agents * rounds, "Incomplete question responses")
        histories = q["conversations"]
        require(len(histories) == agents and all(len(h) == rounds * 2 for h in histories),
                "Incomplete conversation histories")
        for position, response in enumerate(q["responses"]):
            r, a = divmod(position, agents)
            require(type(response["round"]) is int and type(response["agent_id"]) is int and
                    (response["round"], response["agent_id"]) == (r + 1, a + 1),
                    "Responses must be ordered by round then agent")
            require(isinstance(response["response"], str), "Response must be text")
            require(response["final_answer"] == extract_answer(response["response"]), "Answer extraction mismatch")
            require(type(response["request_seed"]) is int and response["request_seed"] ==
                    request_seed(meta["run_seed"], index, r, a), "Request seed mismatch")
            require(histories[a][2 * r + 1] == {"role": "assistant", "content": response["response"]},
                    "History mismatch")
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = response[field]
                require(value is None or (type(value) is int and value >= 0), "Invalid token usage")
        for history in histories:
            for position, message in enumerate(history):
                require(message["role"] == ("user" if position % 2 == 0 else "assistant") and
                        isinstance(message["content"], str), "Invalid conversation message")


def legacy_records(data):
    """Expose old evaluator input without changing its scoring or voting rules."""
    if not isinstance(data.get("metadata"), dict) or "schema_version" not in data["metadata"]:
        return data
    validate_log(data)
    agents, rounds = data["metadata"]["agents"], data["metadata"]["rounds"]
    return {
        q["question_id"]: {
            "ground_truth": q["ground_truth"],
            "conversations": q["conversations"],
            "answers_by_round": [
                {f"agent_{a + 1}": q["responses"][r * agents + a]["response"] for a in range(agents)}
                for r in range(rounds)
            ],
        }
        for q in data["questions"]
    }

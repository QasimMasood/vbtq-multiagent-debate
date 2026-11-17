"""Versioned logging contract and legacy evaluator adapter (standard library only)."""
import hashlib
import math
import re

try:
    from .eval_gsm import parse_answer, solve_math_problems
except ImportError:
    from eval_gsm import parse_answer, solve_math_problems

SCHEMA_VERSION = "1.0.0"
CONFIG_VERSION = "1.1.0"
SEED_RULE = "run_seed * 1_000_000 + question_index * 9 + round_index * 3 + agent_index"
# The same rule for any debate shape. At 3 agents x 3 rounds it gives exactly SEED_RULE's seeds,
# and 3x3 logs keep recording the SEED_RULE text, so every earlier log stays valid unchanged.
GENERAL_SEED_RULE = ("run_seed * 1_000_000 + question_index * (agents * rounds) "
                     "+ round_index * agents + agent_index")
DEFAULT_AGENTS, DEFAULT_ROUNDS = 3, 3
MAX_AGENTS, MAX_ROUNDS = 10, 10  # 300 questions x 100 slots stays far inside one run seed's block
SEED_STATUS = "confirmed"  # seed rule and sampling approved by Farhan on 2026-11-04
LEGACY_SEED_STATUS = "pending_team_confirmation"  # still accepted so earlier run files stay valid
# Fixed question subsets by size: file name and SHA-256 of the exact file bytes.
FIXED_SUBSETS = {
    100: ("fixed_gsm8k_test_100_seed0.json", "fc4db6b54d814dcf25e47b8a64c77f1f2a41f8327bbe4ccc140e3fa95287451f"),
    300: ("fixed_gsm8k_test_300_seed0.json", "ad03c04c0ef9e23e22750a9224173b9aee18e896b3833c4ae754a15c8a175ff7"),
}


def check_shape(agents, rounds):
    """Reject a debate size the seed rule does not cover."""
    if type(agents) is not int or not 2 <= agents <= MAX_AGENTS:
        raise ValueError(f"agents must be an integer from 2 to {MAX_AGENTS}")
    if type(rounds) is not int or not 2 <= rounds <= MAX_ROUNDS:
        raise ValueError(f"rounds must be an integer from 2 to {MAX_ROUNDS}")


def is_default_shape(agents, rounds):
    return (agents, rounds) == (DEFAULT_AGENTS, DEFAULT_ROUNDS)


def seed_rule(agents=DEFAULT_AGENTS, rounds=DEFAULT_ROUNDS):
    """The seed_rule text a log of this shape records (3x3 keeps the original text)."""
    check_shape(agents, rounds)
    return SEED_RULE if is_default_shape(agents, rounds) else GENERAL_SEED_RULE


def request_seed(run_seed, question_index, round_index, agent_index,
                 agents=DEFAULT_AGENTS, rounds=DEFAULT_ROUNDS):
    """Team seed rule for any debate shape; independent of failure condition.

    Each question owns agents * rounds consecutive seeds. At 3x3 this is the approved rule:
    question_index * 9 + round_index * 3 + agent_index.
    """
    check_shape(agents, rounds)
    if type(run_seed) is not int or run_seed not in (0, 1, 2):
        raise ValueError("run_seed must be 0, 1, or 2")
    if type(question_index) is not int or not 0 <= question_index < 300:
        raise ValueError("question_index must be in [0, 299]")
    if type(round_index) is not int or not 0 <= round_index < rounds:
        raise ValueError(f"round_index must be in [0, {rounds - 1}]")
    if type(agent_index) is not int or not 0 <= agent_index < agents:
        raise ValueError(f"agent_index must be in [0, {agents - 1}]")
    return (run_seed * 1_000_000 + question_index * (agents * rounds)
            + round_index * agents + agent_index)


def run_name(mode, variant, model, run_seed, agents=DEFAULT_AGENTS, rounds=DEFAULT_ROUNDS):
    """mode_variant_model_seed; other shapes add a5r3-style tags before the seed."""
    # Keep the API identifier separately; only its basename goes in a filename.
    model_slug = re.sub(r"[^A-Za-z0-9.-]+", "-", model.rsplit("/", 1)[-1]).strip("-")
    if not model_slug or any(not re.fullmatch(r"[a-z][a-z0-9_]*", part) for part in (mode, variant)):
        raise ValueError("Invalid run filename components")
    request_seed(run_seed, 0, 0, 0, agents, rounds)
    shape = "" if is_default_shape(agents, rounds) else f"_a{agents}r{rounds}"
    return f"{mode}_{variant}_{model_slug}{shape}_{run_seed}"



def question_id(question):
    return "gsm8k-test-sha256:" + hashlib.sha256(question.encode("utf-8")).hexdigest()


def extract_answer(text, ground_truth=False):
    if ground_truth:
        return solve_math_problems(text)
    answer = parse_answer(text)
    return answer if answer is not None else solve_math_problems(text)


def validate_log(log, subset=None):
    """Normalize malformed JSON failures to ValueError for all entry points."""
    try:
        _validate_log(log, subset)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError(f"Malformed log: {error}") from error


def _validate_log(log, subset=None):
    """Reject incompatible, partial, duplicated or internally inconsistent records."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    meta = log["metadata"]
    require(set(log) == {"metadata", "questions"}, "Invalid top-level fields")
    require(type(meta["simulated"]) is bool, "simulated must be boolean")
    require(type(meta["question_limit"]) is int and 1 <= meta["question_limit"] <= 300,
            "Invalid question limit")
    for field, low, high in (("temperature", 0, 2), ("top_p", 0, 1)):
        value = meta[field]
        require(type(value) in (int, float) and math.isfinite(value) and low <= value <= high,
                f"Invalid {field}")
    require(meta["top_p"] > 0, "top_p must be positive")
    require(type(meta["max_tokens"]) is int and meta["max_tokens"] > 0, "Invalid max_tokens")
    require((meta["dataset"], meta["dataset_config"], meta["dataset_split"]) ==
            ("openai/gsm8k", "main", "test"), "Unexpected dataset")
    require(type(meta["subset_selection_seed"]) is int and meta["subset_selection_seed"] == 0,
            "Invalid subset selection seed")
    require(meta["question_id_rule"] == "gsm8k-test-sha256: + sha256(exact question UTF-8)",
            "Unknown question ID rule")
    require(isinstance(meta["subset_id"], str) and bool(meta["subset_id"]), "Invalid subset ID")
    require(re.fullmatch(r"[0-9a-f]{64}", meta["dataset_sha256"]) is not None, "Invalid dataset hash")
    expected_hashes = {"gen_gsm.py", "eval_gsm.py", "log_schema.py"}
    if meta["mode"] == "misleading_agent":
        expected_hashes.add("metrics.py")
    require(set(meta["code_sha256"]) == expected_hashes and
            all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in meta["code_sha256"].values()),
            "Invalid source hashes")
    require(meta["schema_version"] == SCHEMA_VERSION, "Unsupported schema version")
    require(meta["configuration_version"] == CONFIG_VERSION, "Unsupported configuration version")
    agents, rounds = meta["agents"], meta["rounds"]
    check_shape(agents, rounds)
    require(meta["seed_rule"] == seed_rule(agents, rounds) and
            meta["seed_status"] in (SEED_STATUS, LEGACY_SEED_STATUS), "Unknown seed policy")
    require(meta["run_id"] == run_name(meta["mode"], meta["variant"], meta["model"], meta["run_seed"],
                                       agents, rounds),
            "Run ID mismatch")
    # Import at call time to avoid the generator/schema import cycle.
    try:
        from .gen_gsm import initial_message, peer_message, check_fault_config, fault_events, is_scripted, scripted_response
    except ImportError:
        from gen_gsm import initial_message, peer_message, check_fault_config, fault_events, is_scripted, scripted_response
    check_fault_config(meta)
    require(isinstance(log["questions"], list), "questions must be a list")
    seen_ids, seen_indices = set(), set()
    for expected_index, q in enumerate(log["questions"]):
        index = q["question_index"]
        require(type(index) is int and 0 <= index < meta["question_limit"], "Invalid question index")
        require(index == expected_index, "Questions must be a contiguous prefix in fixed-subset order")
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
                    request_seed(meta["run_seed"], index, r, a, agents, rounds), "Request seed mismatch")
            require(histories[a][2 * r + 1] == {"role": "assistant", "content": response["response"]},
                    "History mismatch")
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = response[field]
                require(value is None or (type(value) is int and value >= 0), "Invalid token usage")
        for history in histories:
            for position, message in enumerate(history):
                require(message["role"] == ("user" if position % 2 == 0 else "assistant") and
                        isinstance(message["content"], str), "Invalid conversation message")
        if meta["mode"] in ("clean", "stale_memory", "wrong_handoff", "dropped_message", "misleading_agent", "tool_drift"):
            # Wrong handoff: the donor is the previous saved question in this same log.
            donor, donor_index = None, None
            if meta["mode"] == "wrong_handoff" and expected_index > 0:
                donor_index = expected_index - 1
                donor = log["questions"][donor_index]["conversations"]
            # Rebuild every prompt from the saved answers: proves which round each agent saw.
            for a, history in enumerate(histories):
                require(history[0] == initial_message(q["question"]), "Initial prompt mismatch")
                others = histories[:a] + histories[a + 1:]
                for r in range(1, rounds):
                    require(history[2 * r] == peer_message(others, q["question"], r, a, meta, donor=donor),
                            "Peer prompt mismatch")
                if is_scripted(a, meta):
                    # The misleading agent never calls the model: its saved messages must be the
                    # scripted text for this question, and its turns carry no token usage.
                    for r in range(rounds):
                        require(history[2 * r + 1]["content"] == scripted_response(q["ground_truth"], r),
                                "Scripted response mismatch")
                        usage = q["responses"][r * agents + a]
                        require(all(usage[field] is None for field in
                                    ("prompt_tokens", "completion_tokens", "total_tokens")),
                                "Scripted turn must not report token usage")
            if meta["mode"] == "tool_drift":
                require(re.fullmatch(r"[0-9a-f]{64}", q["tool_trace_sha256"]) and "fault_events" not in q,
                        "Invalid calculator trace reference")
            elif meta["mode"] == "clean":
                require("fault_events" not in q, "Clean question must not have fault events")
            else:
                require(q["fault_events"] == fault_events(
                    histories, meta, donor=donor, donor_index=donor_index,
                    ground_truth=q["ground_truth"],
                ), "Fault event mismatch")


def report_context(data, *, require_complete=False):
    """Label diagnostic reports; optionally require the complete real fixed pilot."""
    if "metadata" not in data:
        if require_complete:
            raise ValueError("Legacy logs cannot establish a complete real pilot.")
        return {"status": "LEGACY / unverified", "reportable": False}
    validate_log(data)
    meta = data["metadata"]
    count = len(data["questions"])
    if count == 0:
        raise ValueError("No completed questions to evaluate.")
    complete = count == meta["question_limit"]
    status = ("SIMULATED" if meta["simulated"] else "REAL") + (" / complete" if complete else " / PARTIAL")
    if require_complete:
        from pathlib import Path
        import json
        name, expected_digest = FIXED_SUBSETS.get(meta["question_limit"], (None, None))
        if name is None:
            raise ValueError("Require a complete, non-simulated clean fixed run of 100 or 300 questions.")
        subset_path = Path(__file__).with_name(name)
        digest = hashlib.sha256(subset_path.read_bytes()).hexdigest()
        if (not complete or meta["simulated"] or digest != expected_digest or
                meta["subset_id"] != name or meta["dataset_sha256"] != digest or
                (meta["mode"], meta["variant"]) != ("clean", "none")):
            raise ValueError(f"Require a complete, non-simulated {meta['question_limit']}-question clean fixed run.")
        validate_log(data, json.loads(subset_path.read_text(encoding="utf-8")))
    return {"status": status, "questions": count, "question_limit": meta["question_limit"],
            "run_id": meta["run_id"], "simulated": meta["simulated"],
            "reportable": require_complete, "seed_status": meta["seed_status"]}


def legacy_records(data):
    """Expose old evaluator input without changing its scoring or voting rules."""
    if "metadata" not in data:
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

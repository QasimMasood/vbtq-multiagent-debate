import os
import hashlib
import json
import argparse
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

try:
    from . import tool_drift
    from .log_schema import SCHEMA_VERSION, CONFIG_VERSION, SEED_RULE, SEED_STATUS, FIXED_SUBSETS, question_id, extract_answer, validate_log, request_seed, run_name
except ImportError:
    import tool_drift
    from log_schema import SCHEMA_VERSION, CONFIG_VERSION, SEED_RULE, SEED_STATUS, FIXED_SUBSETS, question_id, extract_answer, validate_log, request_seed, run_name

def construct_message(agents, question, idx, note=None):
    if len(agents) == 0:
        return {"role": "user", "content": "Can you double check that your answer is correct. Please reiterate your answer, with your final answer a single numerical number, in the form \\boxed{{answer}}."}

    prefix_string = "These are the solutions to the problem from other agents: "

    for agent in agents:
        agent_response = agent[idx]["content"]
        label = " One agent solution" + (" ({})".format(note) if note else "")
        response = "\n\n{}: ```{}```".format(label, agent_response)

        prefix_string = prefix_string + response

    prefix_string = prefix_string + """\n\n Using the solutions from other agents as additional information, can you provide your answer to the math problem? \n The original math problem is {}. Your final answer should be a single numerical number, in the form \\boxed{{answer}}, at the end of your response.""".format(question)
    return {"role": "user", "content": prefix_string}


# ---------------------------------------------------------------------------
# Fault injection. One switch per failure (metadata["mode"]); clean prompts are
# unchanged. Each failure owner adds their mode here and to IMPLEMENTED_MODES.
# ---------------------------------------------------------------------------
IMPLEMENTED_MODES = ("clean", "stale_memory", "wrong_handoff", "tool_drift")
VISIBILITIES = ("silent", "loud")
LOUD_TAG = "note: this message may be outdated"
HANDOFF_LOUD_TAG = "note: this message may be misrouted"
HANDOFF_DONOR_RULE = "previous_question"  # donor = same run, question_index - 1


def stale_variant(visibility, stale_agents):
    """'silent'/'loud' for one stale agent; 'silent_2stale' etc. for more."""
    if visibility not in VISIBILITIES:
        raise ValueError("visibility must be 'silent' or 'loud'")
    return visibility if len(stale_agents) == 1 else f"{visibility}_{len(stale_agents)}stale"


def check_fault_config(metadata):
    """Reject a log whose mode, variant and fault settings disagree."""
    mode, fault = metadata["mode"], metadata.get("fault")
    if mode == "tool_drift":
        tool_drift.check_config(metadata)
        return
    if mode == "clean":
        if metadata["variant"] != "none" or "fault" in metadata:
            raise ValueError("Clean runs use variant 'none' and no fault settings.")
        return
    if mode == "wrong_handoff":
        check_handoff_config(metadata)
        return
    if mode != "stale_memory":
        return  # Other failures are validated by their own owners' code.
    agents, rounds = metadata["agents"], metadata["rounds"]
    if (not isinstance(fault, dict) or set(fault) != {"type", "visibility", "stale_agents", "stale_round", "lag_rounds", "loud_tag"}
            or fault["type"] != "stale_memory" or fault["lag_rounds"] != 1):
        raise ValueError("Invalid stale_memory fault settings.")
    targets = fault["stale_agents"]
    if (not isinstance(targets, list) or not targets or targets != sorted(set(targets))
            or any(type(a) is not int or not 1 <= a <= agents for a in targets) or len(targets) >= agents):
        raise ValueError("stale_agents must be distinct one-based agent IDs, leaving at least one fresh agent.")
    if type(fault["stale_round"]) is not int or not 3 <= fault["stale_round"] <= rounds:
        raise ValueError("stale_round must be a one-based round >= 3 (needs an older answer to show).")
    if fault["loud_tag"] != (LOUD_TAG if fault["visibility"] == "loud" else None):
        raise ValueError("loud_tag must be set exactly for the loud variant.")
    if metadata["variant"] != stale_variant(fault["visibility"], targets):
        raise ValueError("variant does not match the stale_memory settings.")


def check_handoff_config(metadata):
    """Reject a wrong_handoff log whose settings disagree (owner: Vaishnavi)."""
    fault, agents, rounds = metadata.get("fault"), metadata["agents"], metadata["rounds"]
    if (not isinstance(fault, dict)
            or set(fault) != {"type", "visibility", "target_agents", "handoff_round", "donor_rule", "loud_tag"}
            or fault["type"] != "wrong_handoff" or fault["donor_rule"] != HANDOFF_DONOR_RULE):
        raise ValueError("Invalid wrong_handoff fault settings.")
    targets = fault["target_agents"]
    if (not isinstance(targets, list) or not targets or targets != sorted(set(targets))
            or any(type(a) is not int or not 1 <= a <= agents for a in targets) or len(targets) >= agents):
        raise ValueError("target_agents must be distinct one-based agent IDs, leaving at least one correct agent.")
    if type(fault["handoff_round"]) is not int or not 2 <= fault["handoff_round"] <= rounds:
        raise ValueError("handoff_round must be a one-based round >= 2 (round 1 has no partner messages).")
    if fault["visibility"] not in VISIBILITIES:
        raise ValueError("visibility must be 'silent' or 'loud'")
    if fault["loud_tag"] != (HANDOFF_LOUD_TAG if fault["visibility"] == "loud" else None):
        raise ValueError("loud_tag must be set exactly for the loud variant.")
    if metadata["variant"] != fault["visibility"]:
        raise ValueError("variant does not match the wrong_handoff settings.")


def is_misrouted(round_index, agent_index, metadata, donor):
    """True for the agent/round pair that receives another question's partner answers (0-based inputs).

    Question 0 has no earlier question in the run, so it gets no donor and runs clean.
    """
    fault = metadata.get("fault")
    return (metadata["mode"] == "wrong_handoff" and donor is not None
            and agent_index + 1 in fault["target_agents"]
            and round_index + 1 == fault["handoff_round"])


def is_stale(round_index, agent_index, metadata):
    """True for the agent/round pair that receives outdated partner answers (0-based inputs)."""
    fault = metadata.get("fault")
    return (metadata["mode"] == "stale_memory" and agent_index + 1 in fault["stale_agents"]
            and round_index + 1 == fault["stale_round"])


def peer_message(others, question, round_index, agent_index, metadata, donor=None):
    """The partner-answers prompt an agent receives before answering in this round.

    History layout per agent: [question, answer r1, prompt r2, answer r2, prompt r3, answer r3].
    Clean: read the partners' previous-round answer at index 2*round_index - 1.
    Stale: read one round older, at 2*round_index - 3 (in round 3: round-1 answers).
    Wrong handoff: read the same round and the same partner seats, but from the donor
    question's conversations (the previous question in this run). The prompt still names
    the agent's own question, as a real misrouted message would.
    """
    idx = 2 * round_index - 1
    note = None
    if is_stale(round_index, agent_index, metadata):
        idx -= 2 * metadata["fault"]["lag_rounds"]
        note = metadata["fault"]["loud_tag"]
    elif is_misrouted(round_index, agent_index, metadata, donor):
        others = donor[:agent_index] + donor[agent_index + 1:]
        note = metadata["fault"]["loud_tag"]
    return construct_message(others, question, idx, note=note)


def handoff_events(histories, metadata, donor, donor_index):
    """One record per misrouted agent: what it saw vs what it should have seen.

    fault_applied is True only if at least one partner's parsed answer differs between the
    donor question and the agent's own question. Question 0 has no donor: fault_applied False.
    """
    fault, events = metadata["fault"], []
    idx = 2 * (fault["handoff_round"] - 1) - 1
    for target in fault["target_agents"]:
        sources = [a for a in range(1, len(histories) + 1) if a != target]
        fresh_text = [histories[a - 1][idx]["content"] for a in sources]
        fresh_answers = [extract_answer(t) for t in fresh_text]
        if donor is None:
            delivered_text, delivered_answers = fresh_text, fresh_answers
        else:
            delivered_text = [donor[a - 1][idx]["content"] for a in sources]
            delivered_answers = [extract_answer(t) for t in delivered_text]
        events.append({
            "fault_type": "wrong_handoff",
            "variant": metadata["variant"],
            "round": fault["handoff_round"],
            "target_agent": target,
            "source_agents": sources,
            "donor_question_index": donor_index,
            "delivered_answers": delivered_answers,
            "expected_answers": fresh_answers,
            "content_changed": delivered_text != fresh_text,
            "fault_applied": delivered_answers != fresh_answers,
        })
    return events


def fault_events(histories, metadata, donor=None, donor_index=None):
    """One record per stale agent: what it saw vs what it should have seen.

    fault_applied is True only if at least one partner's parsed answer differs between
    the stale and the fresh round; otherwise the fault changed nothing that is voted on.
    """
    if metadata["mode"] == "wrong_handoff":
        return handoff_events(histories, metadata, donor, donor_index)
    if metadata["mode"] != "stale_memory":
        return None
    fault, events = metadata["fault"], []
    r = fault["stale_round"] - 1
    stale_idx, fresh_idx = 2 * r - 1 - 2 * fault["lag_rounds"], 2 * r - 1
    for target in fault["stale_agents"]:
        sources = [a for a in range(1, len(histories) + 1) if a != target]
        stale_text = [histories[a - 1][stale_idx]["content"] for a in sources]
        fresh_text = [histories[a - 1][fresh_idx]["content"] for a in sources]
        stale_answers = [extract_answer(t) for t in stale_text]
        fresh_answers = [extract_answer(t) for t in fresh_text]
        events.append({
            "fault_type": "stale_memory",
            "variant": metadata["variant"],
            "round": fault["stale_round"],
            "target_agent": target,
            "source_agents": sources,
            "delivered_from_round": fault["stale_round"] - 1 - fault["lag_rounds"],
            "expected_from_round": fault["stale_round"] - 1,
            "stale_answers": stale_answers,
            "fresh_answers": fresh_answers,
            "content_changed": stale_text != fresh_text,
            "fault_applied": stale_answers != fresh_answers,
        })
    return events


def initial_message(question):
    return {"role": "user", "content": """Can you solve the following math problem? {} Explain your reasoning. Your final answer should be a single numerical number, in the form \\boxed{{answer}}, at the end of your response. """.format(question)}


def construct_assistant_message(completion):
    if len(completion.choices) != 1:
        raise ValueError("Expected exactly one completion choice.")
    content = completion.choices[0].message.content or ""
    return {"role": "assistant", "content": content}


def read_jsonl(path: str):
    with open(path) as fh:
        return [json.loads(line) for line in fh.readlines() if line]

def atomic_json(path, value):
    path = Path(path)
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def output_lock(path):
    """One cooperating writer per output on macOS/Linux; crashes release flock."""
    import fcntl
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Output must not be a symbolic link.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock inode on disk: unlinking it creates races between writers.
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another generator is writing this output.") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def build_metadata(subset_path, *, model="Qwen/Qwen2.5-7B-Instruct", agents=3,
                   rounds=3, temperature=0.7, top_p=1.0, max_tokens=2048,
                   run_seed=0, simulated=False, mode="clean", visibility=None,
                   stale_agents=(1,), stale_round=3, handoff_round=2, question_limit=100,
                   tool_config=None):
    if (agents, rounds) != (3, 3):
        raise ValueError("This seed policy is defined for 3 agents and 3 rounds only.")
    if mode not in IMPLEMENTED_MODES:
        raise ValueError(f"Unknown or unimplemented mode: {mode}")
    variant, fault = "none", None
    if mode == "stale_memory":
        stale_agents = sorted(set(stale_agents))
        variant = stale_variant(visibility, stale_agents)
        fault = {"type": "stale_memory", "visibility": visibility, "stale_agents": stale_agents,
                 "stale_round": stale_round, "lag_rounds": 1,
                 "loud_tag": LOUD_TAG if visibility == "loud" else None}
    elif mode == "wrong_handoff":
        if visibility not in VISIBILITIES:
            raise ValueError("visibility must be 'silent' or 'loud'")
        variant = visibility
        fault = {"type": "wrong_handoff", "visibility": visibility, "target_agents": [1],
                 "handoff_round": handoff_round, "donor_rule": HANDOFF_DONOR_RULE,
                 "loud_tag": HANDOFF_LOUD_TAG if visibility == "loud" else None}
    elif mode == "tool_drift":
        if visibility not in tool_drift.VARIANTS or tool_config is None:
            raise ValueError("Select a calculator condition and configuration")
        variant = visibility
    elif visibility is not None:
        raise ValueError("Clean runs have no visibility setting.")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "configuration_version": CONFIG_VERSION,
        "model": model,
        "dataset": "openai/gsm8k",
        "dataset_config": "main",
        "dataset_split": "test",
        "subset_id": Path(subset_path).name,
        "dataset_sha256": hashlib.sha256(Path(subset_path).read_bytes()).hexdigest(),
        "question_limit": question_limit,
        "agents": agents,
        "rounds": rounds,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "mode": mode,
        "variant": variant,
        "run_id": run_name(mode, variant, model, run_seed),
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
    if mode == "tool_drift":
        metadata["tool_config"] = tool_config
        metadata["tool_code_sha256"] = hashlib.sha256(Path(tool_drift.__file__).read_bytes()).hexdigest()
        tool_drift.check_config(metadata)
    if fault is not None:
        metadata["fault"] = fault
        check_fault_config(metadata)
    return metadata


def run_generation(client, subset_path, output_path, metadata, *, stop_after=None):
    """stop_after caps total completed questions without changing run configuration."""
    if stop_after is not None and (type(stop_after) is not int or
                                   not 1 <= stop_after <= metadata["question_limit"]):
        raise ValueError("stop_after must be between 1 and question_limit")
    if Path(subset_path).resolve() == Path(output_path).resolve():
        raise ValueError("Output must not overwrite the dataset.")
    with output_lock(output_path):
        return _run_generation(client, subset_path, output_path, metadata, stop_after)


def _run_generation(client, subset_path, output_path, metadata, stop_after):
    """Checkpoint only complete questions; restart an interrupted question on resume."""
    subset_path, output_path = Path(subset_path), Path(output_path)
    if hashlib.sha256(subset_path.read_bytes()).hexdigest() != metadata["dataset_sha256"]:
        raise RuntimeError("Subset changed after metadata construction.")
    questions = json.loads(subset_path.read_text(encoding="utf-8"))[:metadata["question_limit"]]
    if not questions or (not metadata["simulated"] and len(questions) != metadata["question_limit"]):
        raise ValueError("Subset must contain the configured number of questions.")
    ids = [question_id(q["question"]) for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question text in subset.")
    if output_path.exists():
        log = json.loads(output_path.read_text(encoding="utf-8"))
        if log.get("metadata") != metadata:
            raise RuntimeError("Incompatible or legacy results. Use a new output name.")
        validate_log(log, questions)
        if metadata["mode"] == "tool_drift":
            for saved in log["questions"]:
                path = tool_drift.trace_path(output_path, saved["question_index"])
                tool_drift.validate_trace(metadata, saved, json.loads(path.read_text()))
    else:
        log = {"metadata": metadata, "questions": []}
    validate_log(log, questions)
    if metadata["mode"] not in IMPLEMENTED_MODES:
        raise ValueError("Only clean, stale_memory, wrong_handoff and tool_drift generation are implemented; "
                         "do not label clean responses as other faults.")
    if not metadata["simulated"] and output_path.name != metadata["run_id"] + ".json":
        raise ValueError("Run filename must be mode_variant_model_seed.json, matching metadata.run_id.")
    if not output_path.exists():
        atomic_json(output_path, log)
    completed = {q["question_id"] for q in log["questions"]}
    agents, rounds = metadata["agents"], metadata["rounds"]

    def request(messages, seed):
        return client.chat.completions.create(
            model=metadata["model"], messages=messages, n=1, temperature=metadata["temperature"],
            top_p=metadata["top_p"], max_tokens=metadata["max_tokens"], seed=seed,
        )

    for question_index, data in enumerate(questions):
        if stop_after is not None and len(log["questions"]) >= stop_after:
            break
        question = data["question"]
        if ids[question_index] in completed:
            continue
        # Wrong handoff borrows the previous question's saved conversations (None for question 0).
        donor = log["questions"][question_index - 1]["conversations"] if question_index > 0 else None
        donor_index = question_index - 1 if question_index > 0 else None
        agent_contexts = [[initial_message(question)] for _ in range(agents)]
        responses = []
        tool_turns = []
        for round_index in range(rounds):
            for agent_index, context in enumerate(agent_contexts):
                if round_index != 0:
                    others = agent_contexts[:agent_index] + agent_contexts[agent_index + 1:]
                    context.append(peer_message(others, question, round_index, agent_index, metadata,
                                                donor=donor))
                seed = request_seed(metadata["run_seed"], question_index, round_index, agent_index)
                if metadata["mode"] == "tool_drift":
                    completion, turn = tool_drift.run_turn(request, context, metadata, seed,
                                                           round_index + 1, agent_index + 1)
                    tool_turns.append(turn)
                else:
                    completion = request(context, seed)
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
        record = {
            "question_id": ids[question_index],
            "question_index": question_index,
            "question": question,
            "ground_truth": data["answer"],
            "ground_truth_answer": extract_answer(data["answer"], ground_truth=True),
            "responses": responses,
            "conversations": agent_contexts,
        }
        events = fault_events(agent_contexts, metadata, donor=donor, donor_index=donor_index)
        if events is not None:
            record["fault_events"] = events
        if tool_turns:
            for turn, response in zip(tool_turns, responses):
                turn["answer_hash"] = tool_drift.digest(response["response"])
            trace = dict(run_id=metadata["run_id"], simulated=metadata["simulated"],
                         question_id=record["question_id"], question_index=question_index, turns=tool_turns)
            record["tool_trace_sha256"] = tool_drift.digest(trace)
            tool_drift.validate_trace(metadata, record, trace)
            path = tool_drift.trace_path(output_path, question_index)
            path.parent.mkdir(exist_ok=True)
            atomic_json(path, trace)  # A committed question always has a complete trace on resume.
        log["questions"].append(record)
        validate_log(log, questions)
        atomic_json(output_path, log)
        print(f"Saved {len(log['questions'])}/{metadata['question_limit']} questions.", flush=True)
    return log


def create_client():
    """Explicit endpoint, bounded timeout, and no invisible SDK retries."""
    base_url = os.getenv("VLLM_BASE_URL", "")
    parsed = urlsplit(base_url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or
            not parsed.path.rstrip("/").endswith("/v1") or parsed.query or parsed.fragment):
        raise ValueError("VLLM_BASE_URL must be an http(s) endpoint ending in /v1.")
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
                  timeout=600.0, max_retries=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fixed GSM8K pilot (3 agents x 3 rounds), clean or with one fault.")
    parser.add_argument("--stop-after", type=int, help="Stop at this many completed questions; 1 is a smoke test.")
    parser.add_argument("--seed-policy-approved", action="store_true",
                        help="Attest that the team has approved the proposed request-seed formula.")
    parser.add_argument("--mode", choices=IMPLEMENTED_MODES, default="clean")
    parser.add_argument("--variant", choices=tool_drift.VARIANTS,
                        help="Condition within a fault mode; clean_with_tool is the calculator control.")
    parser.add_argument("--subset", type=int, choices=sorted(FIXED_SUBSETS), default=100,
                        help="Number of fixed GSM8K questions: 100 (pilot) or 300 (first 100 are the pilot's).")
    parser.add_argument("--stale-agents", type=int, nargs="+", default=[1],
                        help="One-based IDs of agents that read outdated answers (default: 1).")
    parser.add_argument("--tool-config", type=Path, help="Calculator decision file (defaults to review proposal)")
    parser.add_argument("--tool-mock", action="store_true", help="Offline scripted calculator run")
    args = parser.parse_args(argv)
    calculator = args.mode == "tool_drift"
    if not calculator and (args.tool_mock or args.tool_config or args.variant == "clean_with_tool"):
        parser.error("Calculator settings require --mode tool_drift")
    if (args.mode == "clean") != (args.variant is None):
        parser.error("Use --variant with a fault mode, and not with --mode clean.")
    if not args.seed_policy_approved and not args.tool_mock:
        parser.error("Team approval of the proposed request-seed formula is required before inference. "
                     "Pass --seed-policy-approved only after that approval.")
    subset_name, subset_digest = FIXED_SUBSETS[args.subset]
    subset_path = Path(__file__).with_name(subset_name)
    if not subset_path.exists():
        raise FileNotFoundError("The fixed subset is required; refusing to generate or replace it.")
    if hashlib.sha256(subset_path.read_bytes()).hexdigest() != subset_digest:
        raise ValueError("Fixed dataset checksum mismatch.")
    if "GSM_SEED_BASE" in os.environ:
        raise ValueError("GSM_SEED_BASE is retired; use GSM_RUN_SEED=0, 1, or 2. See LOG_SCHEMA.md.")
    metadata = build_metadata(
        subset_path,
        model=os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        temperature=float(os.getenv("GSM_TEMPERATURE", "0.1" if calculator else "0.7")),
        top_p=float(os.getenv("GSM_TOP_P", "1.0")),
        max_tokens=int(os.getenv("GSM_MAX_TOKENS", "2048")),
        run_seed=int(os.getenv("GSM_RUN_SEED", "0")),
        mode=args.mode, visibility=args.variant, stale_agents=args.stale_agents,
        question_limit=args.subset, simulated=args.tool_mock,
        tool_config=json.loads((args.tool_config or tool_drift.REVIEW_CONFIG).read_text()) if calculator else None,
    )
    default_output = metadata["run_id"] + ".json"
    if args.tool_mock:
        default_output = "runs/MOCK_ONLY/" + default_output
        print("MOCK ONLY — scripted calculator responses; diagnostic only.")
    with (tool_drift.mock_client() if args.tool_mock else create_client()) as client:
        run_generation(client, subset_path, os.getenv("GSM_OUTPUT_PATH", default_output),
                       metadata, stop_after=args.stop_after)


if __name__ == "__main__":
    main()

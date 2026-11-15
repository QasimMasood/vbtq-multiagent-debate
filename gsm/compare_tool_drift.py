"""Validate and compare one paired triplet. Run as python -m gsm.compare_tool_drift."""
import argparse
import hashlib
import json
from pathlib import Path

from . import tool_drift as tool
from .eval_gsm import compute_accuracy
from .log_schema import FIXED_SUBSETS, validate_log


def ratio(numerator, denominator):
    return {"count": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def score_questions(questions):
    correct = [[0] * 3 for _ in range(3)]
    losses, at_risk, votes = [0, 0], [0, 0], []
    for q in questions:
        truth = q["ground_truth"]
        previous = None
        for r in range(3):
            texts = [h[2*r + 1]["content"] for h in q["conversations"]]
            scores = [compute_accuracy(truth, text) for text in texts]
            if None in scores:
                raise ValueError("Unparseable fixed ground truth")
            for a, score in enumerate(scores):
                correct[r][a] += score
                if previous is not None and previous[a]:
                    at_risk[r - 1] += 1
                    losses[r - 1] += 1 - score
            previous = scores
        votes.append(compute_accuracy(truth, texts))
    return {"agent_accuracy_by_round": [[n / len(questions) for n in row] for row in correct],
            "correct_to_wrong": [ratio(n, d) for n, d in zip(losses, at_risk)],
            "round_3_majority": ratio(sum(votes), len(votes))}, votes


def inspect(path, subset, mock):
    log = json.loads(path.read_text())
    meta, questions = log["metadata"], log["questions"]
    validate_log(log, subset)
    if (meta["mode"] != "tool_drift" or meta["simulated"] != mock or not questions
            or (not mock and len(questions) != 300)):
        raise ValueError("Expected complete real calculator runs, or labeled mocks with --mock")
    attempts = unknown = old_errors = recovered = exposed = 0
    for q in questions:
        trace = json.loads(tool.trace_path(path, q["question_index"]).read_text())
        tool.validate_trace(meta, q, trace)
        changed = False
        for turn in trace["turns"]:
            first, retry = turn["calls"]
            for call in (first, retry):
                attempts += call["status"] != "pass"
                unknown += call["status"] == "unknown_tool"
                # Compare this exact action to how the unchanged calculator would reply.
                _, clean_reply = tool.dispatch(call["action"], "clean_with_tool", meta["tool_config"],
                                               call["call"] == 2 or not meta["tool_config"]["require_first_call"])
                changed |= call["reply"] != clean_reply
                if (call["interface"] == "loud" and call["status"] == "unknown_tool"
                        and json.loads(call["action"])["name"] == "calculator"):
                    old_errors += 1
                    recovered += call["call"] == 1 and retry["status"] == "success"
        exposed += changed
    stats = {"unknown_tool_per_attempt": ratio(unknown, attempts),
             "renamed_retry_per_old_name_error": ratio(recovered, old_errors),
             "questions_receiving_changed_reply_or_error": ratio(exposed, len(questions))}
    votes = []
    if not mock:
        scores, votes = score_questions(questions)
        stats.update(scores)
    return meta, [q["question_id"] for q in questions], stats, votes


def compare(paths, mock=False):
    name, checksum = FIXED_SUBSETS[300]
    data = Path(__file__).with_name(name).read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("Fixed subset mismatch")
    subset = json.loads(data)
    result = {"status": "MOCK ONLY / plumbing" if mock else "REAL / validated triplet", "conditions": {}}
    for expected, path in zip(tool.VARIANTS, paths, strict=True):
        meta, ids, stats, votes = inspect(path, subset, mock)
        if meta["variant"] != expected:
            raise ValueError(f"Expected {expected}")
        settings = {k: v for k, v in meta.items() if k not in ("variant", "run_id")}
        if expected == "clean_with_tool":
            base_settings, base_ids, base_votes = settings, ids, votes
            result.update(run_seed=meta["run_seed"], questions_per_condition=len(ids))
        elif settings != base_settings or ids != base_ids:
            raise ValueError("Unpaired configuration, question order, or seed")
        elif not mock:
            stats["majority_delta_pp_vs_clean_with_tool"] = (
                100 * sum(d - c for d, c in zip(votes, base_votes)) / len(votes))
        result["conditions"][expected] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs=3, type=Path, metavar="LOG", help="clean_with_tool, loud, silent in order")
    parser.add_argument("--mock", action="store_true", help="Check simulated plumbing only, suppress scores")
    args = parser.parse_args()
    print(json.dumps(compare(args.logs, args.mock), indent=2))

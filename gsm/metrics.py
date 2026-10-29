
"""
Metrics for VBTQ multi-agent debate experiments.

Supported inputs:
1. Structured logs with a top-level "questions" list.
2. Existing gsm/gen_gsm.py output, keyed by question text.

This module evaluates saved results; it does not run models or inject faults.
"""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


def extract_number(text: Any) -> Decimal | None:
    """Extract a numeric answer from a boxed answer, #### marker, or text."""
    if text is None:
        return None

    text = str(text)

    patterns = [
        r"\\boxed\s*\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}",
        r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text)
        if matches:
            try:
                return Decimal(matches[-1].replace(",", ""))
            except InvalidOperation:
                pass

    # Fallback: use the last number in the text.
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if matches:
        try:
            return Decimal(matches[-1].replace(",", ""))
        except InvalidOperation:
            pass

    return None


def is_correct(prediction: Any, ground_truth: Any) -> bool:
    """Return whether prediction and ground truth have equal numeric answers."""
    predicted_number = extract_number(prediction)
    expected_number = extract_number(ground_truth)

    return (
        predicted_number is not None
        and expected_number is not None
        and predicted_number == expected_number
    )


def majority_answer(answers: list[Any]) -> Decimal | None:
    """
    Return the answer held by a strict majority of all supplied answers.

    Unparseable answers remain in the denominator. A tie or lack of strict
    majority returns None.
    """
    if not answers:
        return None

    parsed = [extract_number(answer) for answer in answers]
    counts: dict[Decimal, int] = {}

    for answer in parsed:
        if answer is not None:
            counts[answer] = counts.get(answer, 0) + 1

    if not counts:
        return None

    winner, count = max(counts.items(), key=lambda item: item[1])

    if count > len(answers) / 2:
        return winner

    return None


def get_ground_truth(record: dict[str, Any]) -> Any:
    """Read ground truth from supported field names."""
    for key in ("ground_truth_answer", "ground_truth", "answer"):
        if key in record:
            return record[key]
    return None


def get_agent_answers(record: dict[str, Any]) -> list[Any]:
    """Extract final-round agent answers from supported record formats."""

    # Structured schema: one response object per agent and round.
    responses = record.get("responses")

    if isinstance(responses, list):
        valid_responses = [
            item for item in responses if isinstance(item, dict)
        ]

        if valid_responses:
            numbered_rounds = [
                item["round"]
                for item in valid_responses
                if isinstance(item.get("round"), int)
            ]

            if numbered_rounds:
                final_round = max(numbered_rounds)
                valid_responses = [
                    item for item in valid_responses
                    if item.get("round") == final_round
                ]

            # Sort by agent ID when available, for reproducible ordering.
            valid_responses.sort(
                key=lambda item: (
                    item.get("agent_id")
                    if isinstance(item.get("agent_id"), int)
                    else 999
                )
            )

            return [
                item.get("final_answer") or item.get("response")
                for item in valid_responses
            ]

    # Existing gsm/gen_gsm.py format.
    answers_by_round = record.get("answers_by_round")

    if isinstance(answers_by_round, list) and answers_by_round:
        final_round = answers_by_round[-1]

        if isinstance(final_round, dict):
            # Sort agent_1, agent_2, agent_3 in agent-number order.
            def agent_order(key: str) -> tuple[int, str]:
                match = re.search(r"agent_(\d+)", key)
                return (
                    int(match.group(1)) if match else 999,
                    key,
                )

            return [
                final_round[key]
                for key in sorted(final_round, key=agent_order)
            ]

    if isinstance(record.get("agent_answers"), list):
        return record["agent_answers"]

    return []


def normalize_log(data: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize supported log formats into records plus metadata."""

    if not isinstance(data, dict):
        raise ValueError("The JSON log must contain a top-level object.")

    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    questions = data.get("questions")

    if isinstance(questions, list):
        records = [
            record for record in questions
            if isinstance(record, dict)
        ]
        return records, metadata

    # The existing generator saves a dictionary keyed by question text.
    records = []

    for question, result in data.items():
        if question == "metadata" or not isinstance(result, dict):
            continue

        record = dict(result)
        record.setdefault("question", question)
        records.append(record)

    if not records:
        raise ValueError(
            'No question records found. Expected a "questions" list or '
            "the dictionary format produced by gsm/gen_gsm.py."
        )

    return records, metadata


def summarize_log(data: dict[str, Any]) -> dict[str, Any]:
    """Calculate aggregate accuracy and token-coverage metrics."""

    questions, metadata = normalize_log(data)
    total = len(questions)

    if total == 0:
        raise ValueError("The log contains no question records.")

    correct_count = 0
    questions_with_majority = 0
    unparseable_ground_truths = 0

    response_records = 0
    input_token_records = 0
    output_token_records = 0
    input_tokens_total = 0
    output_tokens_total = 0

    for record in questions:
        ground_truth = get_ground_truth(record)

        if extract_number(ground_truth) is None:
            unparseable_ground_truths += 1
            continue

        answers = get_agent_answers(record)
        voted_answer = majority_answer(answers)

        if voted_answer is not None:
            questions_with_majority += 1

            if is_correct(str(voted_answer), ground_truth):
                correct_count += 1

        # Count token coverage only for structured response records.
        responses = record.get("responses")

        if isinstance(responses, list):
            for response in responses:
                if not isinstance(response, dict):
                    continue

                response_records += 1

                prompt_tokens = response.get("prompt_tokens")
                completion_tokens = response.get("completion_tokens")

                if isinstance(prompt_tokens, (int, float)):
                    input_tokens_total += prompt_tokens
                    input_token_records += 1

                if isinstance(completion_tokens, (int, float)):
                    output_tokens_total += completion_tokens
                    output_token_records += 1

    expected_questions = metadata.get("question_limit")
    complete = (
        total == expected_questions
        if isinstance(expected_questions, int)
        else None
    )

    return {
        "run_id": metadata.get("run_id"),
        "mode": metadata.get("mode"),
        "variant": metadata.get("variant"),
        "questions_evaluated": total,
        "expected_questions": expected_questions,
        "question_count_complete": complete,
        "simulated": metadata.get("simulated"),
        "majority_answer_accuracy": correct_count / total,
        "correct_questions": correct_count,
        "questions_with_strict_majority": questions_with_majority,
        "questions_without_strict_majority": (
            total - unparseable_ground_truths - questions_with_majority
        ),
        "unparseable_ground_truths": unparseable_ground_truths,
        "response_records": response_records,
        "input_tokens_total_observed": input_tokens_total,
        "output_tokens_total_observed": output_tokens_total,
        "input_token_coverage": (
            input_token_records / response_records
            if response_records else None
        ),
        "output_token_coverage": (
            output_token_records / response_records
            if response_records else None
        ),
        "reportable_real_run": (
            metadata.get("simulated") is False
            and (complete is not False)
        ),
        "note": (
            "Accuracy uses strict majority among final-round agent answers. "
            "If no strict majority exists, that question is counted incorrect. "
            "The current generator format does not record token usage, so "
            "token coverage will be unavailable for those logs. Fault spread, "
            "infection, and recovery require explicit fault annotations."
        ),
    }


def compare_accuracy(
    baseline: dict[str, Any],
    fault: dict[str, Any],
) -> dict[str, float]:
    """Compare baseline and fault-condition accuracy summaries."""

    baseline_accuracy = baseline["majority_answer_accuracy"]
    fault_accuracy = fault["majority_answer_accuracy"]

    return {
        "baseline_accuracy": baseline_accuracy,
        "fault_accuracy": fault_accuracy,
        "accuracy_drop_absolute": baseline_accuracy - fault_accuracy,
    }


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON log from disk."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a top-level JSON object.")

    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate VBTQ multi-agent debate metrics."
    )
    parser.add_argument(
        "log",
        type=Path,
        help="Path to a generated JSON experiment log",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        help="Optional second log for accuracy comparison",
    )
    args = parser.parse_args()

    baseline_summary = summarize_log(load_json(args.log))

    if args.compare:
        comparison_summary = summarize_log(load_json(args.compare))
        baseline_summary["comparison"] = compare_accuracy(
            baseline_summary,
            comparison_summary,
        )

    print(json.dumps(baseline_summary, indent=2, default=str))


if __name__ == "__main__":
    main()

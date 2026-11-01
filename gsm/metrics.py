
"""
Metrics for VBTQ multi-agent debate experiments.

Supports:
1. Thet's structured JSON schema (LOG_SCHEMA.md v1.0.0).
2. Legacy gsm/gen_gsm.py output.

This module evaluates saved results; it does not run models or inject faults.
"""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


NUMBER_PATTERN = r"[-+]?\d[\d,]*(?:\.\d+)?"


def to_decimal(value: str) -> Decimal | None:
    """Convert a numeric string into Decimal."""
    try:
        return Decimal(value.replace(",", ""))
    except (InvalidOperation, AttributeError):
        return None


def extract_agent_answer(text: Any) -> Decimal | None:
    """
    Agent extraction rules:
    1. Last numerical boxed answer.
    2. Otherwise first numerical #### answer.
    3. Otherwise last numerical substring.
    """
    if text is None:
        return None

    text = str(text)

    boxed = re.findall(
        r"\\boxed\s*\{\s*(" + NUMBER_PATTERN + r")\s*\}",
        text,
    )
    if boxed:
        return to_decimal(boxed[-1])

    gsm_answers = re.findall(
        r"####\s*(" + NUMBER_PATTERN + r")",
        text,
    )
    if gsm_answers:
        return to_decimal(gsm_answers[0])

    numbers = re.findall(NUMBER_PATTERN, text)
    if numbers:
        return to_decimal(numbers[-1])

    return None


def extract_ground_truth(text: Any) -> Decimal | None:
    """
    Ground-truth extraction rules:
    1. First numerical #### answer.
    2. Otherwise last numerical substring.
    """
    if text is None:
        return None

    text = str(text)

    gsm_answers = re.findall(
        r"####\s*(" + NUMBER_PATTERN + r")",
        text,
    )
    if gsm_answers:
        return to_decimal(gsm_answers[0])

    numbers = re.findall(NUMBER_PATTERN, text)
    if numbers:
        return to_decimal(numbers[-1])

    return None


def extract_number(text: Any) -> Decimal | None:
    """Backward-compatible alias for agent-answer extraction."""
    return extract_agent_answer(text)


def is_correct(prediction: Any, ground_truth: Any) -> bool:
    """Compare a prediction with a ground truth."""
    predicted = extract_agent_answer(prediction)
    expected = extract_ground_truth(ground_truth)

    return (
        predicted is not None
        and expected is not None
        and predicted == expected
    )


def majority_answer(answers: list[Any]) -> Decimal | None:
    """
    Return a strict majority answer.

    The denominator includes every supplied agent response.
    Unparseable answers do not count as votes.
    """
    if not answers:
        return None

    parsed = [extract_agent_answer(answer) for answer in answers]
    counts: dict[Decimal, int] = {}

    for answer in parsed:
        if answer is not None:
            counts[answer] = counts.get(answer, 0) + 1

    if not counts:
        return None

    winner, count = max(counts.items(), key=lambda item: item[1])

    return winner if count > len(answers) / 2 else None


def get_ground_truth(record: dict[str, Any]) -> Any:
    """Read the ground truth from supported fields."""
    for key in ("ground_truth_answer", "ground_truth", "answer"):
        if key in record:
            return record[key]
    return None


def get_agent_answers(record: dict[str, Any]) -> list[Any]:
    """Extract final-round agent answers."""

    responses = record.get("responses")

    if isinstance(responses, list):
        valid = [
            item for item in responses
            if isinstance(item, dict)
        ]

        if valid:
            rounds = [
                item["round"]
                for item in valid
                if isinstance(item.get("round"), int)
            ]

            if rounds:
                final_round = max(rounds)
                valid = [
                    item for item in valid
                    if item.get("round") == final_round
                ]

            valid.sort(
                key=lambda item: (
                    item.get("agent_id")
                    if isinstance(item.get("agent_id"), int)
                    else 999
                )
            )

            answers = []
            for item in valid:
                answer = item.get("final_answer")
                if answer is None:
                    answer = item.get("response")
                answers.append(answer)

            return answers

    # Legacy generator format.
    answers_by_round = record.get("answers_by_round")

    if isinstance(answers_by_round, list) and answers_by_round:
        final_round = answers_by_round[-1]

        if isinstance(final_round, dict):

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


def normalize_log(
    data: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize structured and legacy logs."""

    if not isinstance(data, dict):
        raise ValueError("The JSON log must contain a top-level object.")

    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    questions = data.get("questions")

    if isinstance(questions, list):
        records = [
            item for item in questions
            if isinstance(item, dict)
        ]
        return records, metadata

    records = []

    for question, result in data.items():
        if question == "metadata" or not isinstance(result, dict):
            continue

        record = dict(result)
        record.setdefault("question", question)
        records.append(record)

    if not records:
        raise ValueError("No question records found in the JSON log.")

    return records, metadata


def valid_token_count(value: Any) -> bool:
    """Check whether a token count is a non-negative integer."""
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    )


def summarize_log(data: dict[str, Any]) -> dict[str, Any]:
    """Calculate accuracy, completeness and token metrics."""

    questions, metadata = normalize_log(data)
    total = len(questions)

    if total == 0:
        raise ValueError("The log contains no question records.")

    correct_count = 0
    questions_with_majority = 0
    unparseable_ground_truths = 0
    scored_questions = 0

    response_records = 0

    prompt_records = 0
    completion_records = 0
    total_token_records = 0

    prompt_total = 0
    completion_total = 0
    total_tokens_observed = 0

    for record in questions:

        # Evaluate answer accuracy.
        ground_truth = get_ground_truth(record)
        expected = extract_ground_truth(ground_truth)

        if expected is None:
            unparseable_ground_truths += 1
        else:
            scored_questions += 1

            answers = get_agent_answers(record)
            voted_answer = majority_answer(answers)

            if voted_answer is not None:
                questions_with_majority += 1

                if voted_answer == expected:
                    correct_count += 1

        # Token accounting is independent of ground-truth parsing.
        responses = record.get("responses")

        if isinstance(responses, list):
            for response in responses:
                if not isinstance(response, dict):
                    continue

                response_records += 1

                prompt = response.get("prompt_tokens")
                completion = response.get("completion_tokens")
                total_token_count = response.get("total_tokens")

                if valid_token_count(prompt):
                    prompt_total += prompt
                    prompt_records += 1

                if valid_token_count(completion):
                    completion_total += completion
                    completion_records += 1

                if valid_token_count(total_token_count):
                    total_tokens_observed += total_token_count
                    total_token_records += 1

    expected_questions = metadata.get("question_limit")

    complete = (
        total == expected_questions
        if isinstance(expected_questions, int)
        and not isinstance(expected_questions, bool)
        else None
    )

    simulated = metadata.get("simulated")

    reportable = (
        complete is True
        and simulated is False
    )

    accuracy = (
        correct_count / scored_questions
        if scored_questions else None
    )

    return {
        "run_id": metadata.get("run_id"),
        "model": metadata.get("model"),
        "mode": metadata.get("mode"),
        "variant": metadata.get("variant"),
        "run_seed": metadata.get("run_seed"),
        "questions_evaluated": total,
        "expected_questions": expected_questions,
        "question_count_complete": complete,
        "simulated": simulated,
        "scored_questions": scored_questions,
        "unparseable_ground_truths": unparseable_ground_truths,
        "majority_answer_accuracy": accuracy,
        "correct_questions": correct_count,
        "questions_with_strict_majority": questions_with_majority,
        "questions_without_strict_majority": (
            scored_questions - questions_with_majority
        ),
        "response_records": response_records,
        "prompt_tokens_total_observed": prompt_total,
        "completion_tokens_total_observed": completion_total,
        "total_tokens_observed": total_tokens_observed,
        "prompt_token_coverage": (
            prompt_records / response_records
            if response_records else None
        ),
        "completion_token_coverage": (
            completion_records / response_records
            if response_records else None
        ),
        "total_token_coverage": (
            total_token_records / response_records
            if response_records else None
        ),
        "reportable_real_run": reportable,
        "note": (
            "Accuracy uses strict majority among final-round agent answers. "
            "Unparseable ground truths are excluded from the accuracy "
            "denominator. Missing agent answers do not reduce the strict "
            "majority denominator. Token coverage is calculated independently "
            "of answer parseability. Simulated or incomplete runs are not "
            "reportable research experiments. Fault spread, infection and "
            "recovery require explicit fault annotations."
        ),
    }


def compare_accuracy(
    baseline: dict[str, Any],
    fault: dict[str, Any],
) -> dict[str, Any]:
    """Compare baseline and fault accuracy summaries."""

    baseline_accuracy = baseline["majority_answer_accuracy"]
    fault_accuracy = fault["majority_answer_accuracy"]

    return {
        "baseline_accuracy": baseline_accuracy,
        "fault_accuracy": fault_accuracy,
        "accuracy_drop_absolute": (
            baseline_accuracy - fault_accuracy
            if baseline_accuracy is not None
            and fault_accuracy is not None
            else None
        ),
    }


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON log."""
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

    summary = summarize_log(load_json(args.log))

    if args.compare:
        comparison = summarize_log(load_json(args.compare))
        summary["comparison"] = compare_accuracy(summary, comparison)

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

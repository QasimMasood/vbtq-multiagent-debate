import json
import re

def parse_bullets(sentence):
    bullets_preprocess = sentence.split("\n")
    bullets = []

    for bullet in bullets_preprocess:
        try:
            idx = bullet.find(next(filter(str.isalpha, bullet)))
        except:
            continue

        bullet = bullet[idx:]

        if len(bullet) != 0:
            bullets.append(bullet)

    return bullets


def parse_yes_no(string):
    """
    Parses a string containing "yes" or "no" and returns a boolean value.

    Args:
        string (str): The string to parse.

    Returns:
        bool: True if the string contains "yes", False if the string contains "no".

    Raises:
        ValueError: If the input string does not contain "yes" or "no".
    """
    if "yes" in string.lower():
        return True
    elif "no" in string.lower():
        return False
    else:
        return None


def solve_math_problems(input_str):
    match = re.search(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", input_str)

    if match:
        return match.group(1).replace(",", "")

    matches = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", input_str)

    return matches[-1].replace(",", "") if matches else None

def parse_answer(input_str):
    pattern = r"\\boxed\s*\{\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}"
    matches = re.findall(pattern, input_str)

    if not matches:
        return None

    return matches[-1].replace(",", "")


def compute_accuracy(gt, pred_solution):
    answers = solve_math_problems(gt)

    if answers is None:
        return None

    if type(pred_solution) == list:
        pred_answers = []

        for answer_text in pred_solution:
            pred_answer = parse_answer(answer_text)

            if pred_answer is None:
                pred_answer = solve_math_problems(answer_text)

            pred_answers.append(pred_answer)

        # print("pred_answers: ", pred_answers)
        pred_answer = most_frequent(pred_answers)
        # print("pred answer: ", pred_answer)
        # pred_answer = pred_answers[0]
    else:
        pred_answer = parse_answer(pred_solution)
        if pred_answer is None:
            pred_answer = solve_math_problems(pred_solution)

    if pred_answer is None:
        return 0

    # try:
    if float(answers) == float(pred_answer):
        return 1
    else:
        return 0
    # except:
    #     import pdb
    #     pdb.set_trace()
    #     print(pred_solution)


def most_frequent(values):
    from collections import Counter
    from decimal import Decimal, InvalidOperation

    numeric_votes = []

    for value in values:
        if value is None:
            continue

        try:
            numeric_votes.append(Decimal(str(value).replace(",", "")))
        except InvalidOperation:
            continue

    if not numeric_votes:
        return None

    winner, votes = Counter(numeric_votes).most_common(1)[0]

    # Require a majority of all agents
    if votes <= len(values) // 2:
        return None

    return str(winner)


def main(argv=None):
    import argparse
    try:
        from .log_schema import legacy_records, report_context
    except ImportError:
        from log_schema import legacy_records, report_context
    parser = argparse.ArgumentParser(description="Final-round strict-majority GSM8K accuracy.")
    parser.add_argument("source", nargs="?", default="clean_none_Qwen2.5-7B-Instruct_0.json")
    parser.add_argument("--require-complete", action="store_true", help="Require a real complete clean fixed run (100 or 300 questions).")
    args = parser.parse_args(argv)
    with open(args.source, encoding="utf-8") as source:
        data = json.load(source)
    context = report_context(data, require_complete=args.require_complete)
    response_dict = legacy_records(data)
    if not response_dict:
        raise ValueError("No completed questions to evaluate.")
    print("Run status:", context["status"])
    if not args.require_complete:
        print("Diagnostic only; use --require-complete for pilot reporting.")

    questions = list(response_dict.keys())

    accuracies = []

    for question in questions:
        responses = response_dict[question]["conversations"]
        gt = response_dict[question]["ground_truth"]

        pred_solutions = []
        for response in responses:
            pred_solution = response[-1]['content']

            pred_solutions.append(pred_solution)

        accurate = compute_accuracy(gt, pred_solutions)

        if accurate is not None:
            accuracies.append(float(accurate))
        else:
            raise ValueError(f"Could not parse ground-truth answer: {gt!r}")
    print(f"Final accuracy: {sum(accuracies)}/{len(accuracies)} = {sum(accuracies) / len(accuracies) if accuracies else 0:.1%}")


if __name__ == "__main__":
    main()


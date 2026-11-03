import json
import hashlib
from decimal import Decimal, InvalidOperation
from pathlib import Path
try:
    from .eval_gsm import compute_accuracy, most_frequent, parse_answer, solve_math_problems
    from .log_schema import legacy_records, report_context
except ImportError:
    from eval_gsm import compute_accuracy, most_frequent, parse_answer, solve_math_problems
    from log_schema import legacy_records, report_context


def number(text):
    value = parse_answer(text)
    if value is None:
        value = solve_math_problems(text)
    if value is None:
        return None
    try:
        result = Decimal(value.replace(',', ''))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def analyze(data):
    data = legacy_records(data)
    if not data:
        raise ValueError('No questions to analyze.')
    first = next(iter(data.values()))
    agents = len(first['conversations'])
    rounds = len(first['answers_by_round'])
    summary = [dict(round=r + 1, agent_correct=[0] * agents,
                    majority_correct=0, majority_found=0,
                    unanimous=0, missing_box=0) for r in range(rounds)]
    changes = [dict(from_round=r, to_round=r + 1, comparable=0,
                    changed=0, correct_to_wrong=0, wrong_to_correct=0)
               for r in range(1, rounds)]

    for question, record in data.items():
        rows = record['answers_by_round']
        histories = record['conversations']
        if len(rows) != rounds or len(histories) != agents:
            raise ValueError(f'Unexpected number of rounds/agents: {question}')
        previous_numbers = previous_scores = None
        for r, row in enumerate(rows):
            texts = [row[f'agent_{i + 1}'] for i in range(agents)]
            for i, text in enumerate(texts):
                if histories[i][2 * r + 1]['content'] != text:
                    raise ValueError(f'History mismatch in {question}, agent {i + 1}, round {r + 1}')
            nums = [number(text) for text in texts]
            scores = [compute_accuracy(record['ground_truth'], t) for t in texts]
            group_score = compute_accuracy(record['ground_truth'], texts)
            if group_score is None or any(s is None for s in scores):
                raise ValueError(f'Unparseable ground truth: {question}')
            stats = summary[r]
            stats['agent_correct'] = [x + y for x, y in zip(stats['agent_correct'], scores)]
            stats['majority_correct'] += group_score
            stats['majority_found'] += (most_frequent([str(n) if n is not None else None for n in nums]) is not None)
            stats['unanimous'] += (all(n is not None for n in nums) and len(set(nums)) == 1)
            stats['missing_box'] += sum(parse_answer(t) is None for t in texts)
            if r > 0:
                transition = changes[r - 1]
                for i in range(agents):
                    if previous_numbers[i] is None or nums[i] is None:
                        continue
                    transition['comparable'] += 1
                    transition['changed'] += (previous_numbers[i] != nums[i])
                    transition['correct_to_wrong'] += (previous_scores[i] == 1 and scores[i] == 0)
                    transition['wrong_to_correct'] += (previous_scores[i] == 0 and scores[i] == 1)
            previous_numbers, previous_scores = nums, scores

    return dict(questions=len(data), agents=agents, rounds=summary, transitions=changes)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Analyze GSM8K debate rounds and transitions.")
    parser.add_argument('source', nargs='?', default='clean_none_Qwen2.5-7B-Instruct_0.json')
    parser.add_argument('--require-complete', action='store_true', help='Require a real complete clean fixed run (100 or 300 questions).')
    parser.add_argument('--output', type=Path, help='New report path; existing files are never overwritten.')
    args = parser.parse_args(argv)
    source = Path(args.source)
    source_bytes = source.read_bytes()
    data = json.loads(source_bytes)
    context = report_context(data, require_complete=args.require_complete)
    report = analyze(data)
    report['provenance'] = dict(context, source_sha256=hashlib.sha256(source_bytes).hexdigest())
    print('Run status:', context['status'])
    if not args.require_complete:
        print('Diagnostic only; use --require-complete for pilot reporting.')
    n = report['questions']
    print(f'Analyzed {n} questions, {report["agents"]} agents.')
    for row in report['rounds']:
        individual = ', '.join(f'{100 * hits / n:.1f}%' for hits in row['agent_correct'])
        print(f'Round {row["round"]}: agent accuracies [{individual}], '
              f'majority accuracy {100 * row["majority_correct"] / n:.1f}%, '
              f'majority reached {row["majority_found"]}/{n}, '
              f'unanimous {row["unanimous"]}/{n}, '
              f'missing boxed answers {row["missing_box"]}')
    for row in report['transitions']:
        print(f'Round {row["from_round"]} -> {row["to_round"]}: '
              f'changed {row["changed"]}/{row["comparable"]} comparable agent answers, '
              f'correct->wrong {row["correct_to_wrong"]}, '
              f'wrong->correct {row["wrong_to_correct"]}')
    destination = args.output or source.with_suffix('.analysis.json')
    with destination.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Saved:', destination)


if __name__ == '__main__':
    main()

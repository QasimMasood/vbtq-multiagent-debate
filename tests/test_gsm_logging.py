import copy
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

from gsm.gen_gsm import build_metadata, run_generation
from gsm.log_schema import question_id, validate_log, legacy_records, request_seed, run_name
from gsm.eval_gsm import compute_accuracy, most_frequent
from gsm.analyze_gsm import analyze


class MockClient:
    def __init__(self, fail_at=None):
        self.calls = []
        self.fail_at = fail_at
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        if len(self.calls) == self.fail_at:
            raise RuntimeError('Simulated API interruption')
        self.calls.append(copy.deepcopy(kwargs))
        index = len(self.calls) - 1
        response = NS(choices=[NS(message=NS(content=f'Simulated reasoning {index}. \\boxed{{16}}'))])
        if index % 4 == 0:
            response.usage = NS(prompt_tokens=123 + index, completion_tokens=37, total_tokens=160 + index)
        elif index % 4 == 1:
            response.usage = None
        elif index % 4 == 2:
            response.usage = NS(prompt_tokens=50, completion_tokens=12)  # Do not infer total.
        return response


class LoggingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.subset = self.root / 'subset.json'
        self.data = [dict(question=f'Question {i}: How many?', answer='Full solution. #### 16') for i in range(2)]
        self.subset.write_text(json.dumps(self.data))
        self.output = self.root / 'results.json'
        self.meta = build_metadata(self.subset, simulated=True)

    def run_mock(self, client=None, output=None, metadata=None):
        return run_generation(client or MockClient(), self.subset, output or self.output, metadata or self.meta)

    def test_all_responses_usage_seeds_and_protocol(self):
        client = MockClient()
        log = self.run_mock(client)
        self.assertEqual(json.loads(self.output.read_text()), log)
        self.assertEqual(len(client.calls), 18)
        for qi, q in enumerate(log['questions']):
            self.assertEqual(q['ground_truth_answer'], '16')
            self.assertEqual(len(q['responses']), 9)
            for pos, response in enumerate(q['responses']):
                call = client.calls[qi * 9 + pos]
                self.assertEqual((response['round'], response['agent_id']), (pos // 3 + 1, pos % 3 + 1))
                self.assertEqual(response['request_seed'], qi * 9 + pos)
                self.assertEqual(call['seed'], response['request_seed'])
                self.assertEqual((call['temperature'], call['top_p'], call['max_tokens'], call['n']), (0.7, 1.0, 2048, 1))
                self.assertIn('\\boxed{answer}', call['messages'][0]['content'])
                self.assertEqual(len(call['messages']), (pos // 3) * 2 + 1)
                self.assertEqual(response['final_answer'], '16')
        rows = log['questions'][0]['responses']
        self.assertEqual([rows[0][k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')], [123, 37, 160])
        for pos in (1, 3):
            self.assertTrue(all(rows[pos][k] is None for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')))
        self.assertEqual(rows[2]['prompt_tokens'], 50)
        self.assertIsNone(rows[2]['total_tokens'])
        # Round two sees each peer's round-one answer, even as agents update sequentially.
        for a in range(3):
            prompt = client.calls[3 + a]['messages'][-1]['content']
            for peer in range(3):
                if peer != a:
                    self.assertIn(rows[peer]['response'], prompt)

    def test_stable_ids_across_runs_and_order(self):
        a = self.run_mock()
        b = self.run_mock(output=self.root / 'second.json')
        self.assertEqual([q['question_id'] for q in a['questions']], [q['question_id'] for q in b['questions']])
        self.subset.write_text(json.dumps(list(reversed(self.data))))
        c = self.run_mock(output=self.root / 'reordered.json', metadata=build_metadata(self.subset, simulated=True))
        self.assertEqual(a['questions'][0]['question_id'], c['questions'][1]['question_id'])
        self.assertEqual(question_id(self.data[0]['question']), a['questions'][0]['question_id'])

    def test_checkpoint_resume(self):
        with self.assertRaisesRegex(RuntimeError, 'interruption'):
            self.run_mock(MockClient(fail_at=12))
        checkpoint = json.loads(self.output.read_text())
        self.assertEqual(len(checkpoint['questions']), 1)
        client = MockClient()
        log = self.run_mock(client)
        self.assertEqual(len(client.calls), 9)
        self.assertEqual(client.calls[0]['seed'], 9)
        self.assertEqual(log['questions'][0], checkpoint['questions'][0])
        no_calls = MockClient(fail_at=0)
        self.assertEqual(self.run_mock(no_calls), log)

    def test_failure_before_first_checkpoint(self):
        with self.assertRaises(RuntimeError):
            self.run_mock(MockClient(fail_at=2))
        self.assertEqual(json.loads(self.output.read_text())["questions"], [])
        self.assertEqual(len(self.run_mock()['questions']), 2)

    def test_incompatible_metadata_and_legacy_rejected(self):
        self.run_mock()
        original = self.output.read_bytes()
        for field, value in [('temperature', 0.8), ('model', 'other'), ('schema_version', '2.0.0'),
                             ('run_seed', 42), ('dataset_sha256', 'bad'), ('configuration_version', '2.0.0'),
                             ('code_sha256', {})]:
            changed = dict(self.meta, **{field: value})
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                self.run_mock(MockClient(fail_at=0), metadata=changed)
            self.assertEqual(self.output.read_bytes(), original)
        self.assertFalse(self.output.with_suffix('.meta.json').exists())
        self.output.write_text(json.dumps({'old question': {'ground_truth': '#### 16'}}))
        with self.assertRaisesRegex(RuntimeError, 'legacy'):
            self.run_mock()

    def test_corrupt_records_rejected_before_requests(self):
        log = self.run_mock()
        mutations = [lambda d: d['questions'][0]['responses'].pop(),
                     lambda d: d['questions'].append(copy.deepcopy(d['questions'][0])),
                     lambda d: d['questions'][0].update(question_id='bad'),
                     lambda d: d['questions'][0]['responses'][0].update(request_seed=99),
                     lambda d: d['questions'][0]['responses'][0].update(round=2),
                     lambda d: d['questions'][0]['responses'][0].update(total_tokens=-1),
                     lambda d: d['questions'][0].update(ground_truth='#### 99')]
        for mutation in mutations:
            corrupted = copy.deepcopy(log)
            mutation(corrupted)
            self.output.write_text(json.dumps(corrupted))
            with self.assertRaises(ValueError):
                self.run_mock(MockClient(fail_at=0))

    def test_evaluation_analysis_and_cli_compatibility(self):
        log = self.run_mock()
        legacy = legacy_records(log)
        self.assertEqual(analyze(log), analyze(legacy))
        self.assertEqual(analyze(log)['rounds'][-1]['majority_correct'], 2)
        for q in log['questions']:
            self.assertEqual(compute_accuracy(q['ground_truth'], [r['response'] for r in q['responses'][-3:]]), 1)
        legacy_path = self.root / 'legacy.json'
        legacy_path.write_text(json.dumps(legacy))
        for source in (self.output, legacy_path):
            for script in ('gsm/eval_gsm.py', 'gsm/analyze_gsm.py'):
                result = subprocess.run([sys.executable, script, str(source)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_scoring_rules_unchanged(self):
        self.assertEqual(compute_accuracy('#### 1,000', ['\\boxed{1000}', '1000.0', 'No answer']), 1)
        self.assertIsNone(most_frequent(['1', '2', None]))
        self.assertIsNone(most_frequent(['1', None, None]))
        self.assertEqual(compute_accuracy('#### 16', 'No number'), 0)
        self.assertEqual(compute_accuracy('#### 16', 'Work 10, final 16'), 1)

    def test_empty_content_and_zero_usage(self):
        client = NS(chat=NS(completions=NS(create=lambda **kwargs: NS(
            choices=[NS(message=NS(content=None))],
            usage=NS(prompt_tokens=0, completion_tokens=0, total_tokens=0)))))
        log = self.run_mock(client)
        for q in log['questions']:
            for response in q['responses']:
                self.assertEqual(response['response'], '')
                self.assertIsNone(response['final_answer'])
                self.assertEqual(response['total_tokens'], 0)

    def test_simulated_sample_transitions(self):
        log = json.loads(Path('gsm/sample_log.json').read_text())
        self.assertTrue(log['metadata']['simulated'])
        report = analyze(log)
        self.assertEqual(report['rounds'][0]['agent_correct'], [1, 0, 1])
        self.assertEqual(report['rounds'][1]['agent_correct'], [1, 1, 1])
        self.assertEqual(report['transitions'][0]['changed'], 1)
        self.assertEqual(report['transitions'][0]['wrong_to_correct'], 1)
        self.assertEqual(report['transitions'][1]['changed'], 0)

    def test_proposed_seed_ranges_unique_and_condition_independent(self):
        seed_sets = []
        for seed in (0, 1, 2):
            values = {request_seed(seed, q, r, a) for q in range(300) for r in range(3) for a in range(3)}
            self.assertEqual(len(values), 2700)
            self.assertEqual(min(values), seed * 1_000_000)
            self.assertEqual(max(values), seed * 1_000_000 + 2699)
            seed_sets.append(values)
            for mode in ('clean', 'stale_memory', 'dropped_message', 'misleading_agent', 'wrong_handoff', 'tool_drift'):
                # Mode/variant are intentionally not seed inputs; future injectors must retain slot indices.
                condition = dict(self.meta, mode=mode, variant='silent', run_seed=seed)
                self.assertEqual(request_seed(condition['run_seed'], 7, 2, 1), seed * 1_000_000 + 70)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(seed_sets[i] & seed_sets[j])

    def test_api_receives_each_run_seed_mapping(self):
        for seed in (0, 1, 2):
            client = MockClient()
            metadata = build_metadata(self.subset, run_seed=seed, simulated=True)
            log = self.run_mock(client, self.root / f'run{seed}.json', metadata)
            self.assertEqual(log['metadata']['run_seed'], seed)
            self.assertEqual([call['seed'] for call in client.calls], list(range(seed * 1_000_000, seed * 1_000_000 + 18)))
            self.assertEqual([r['request_seed'] for q in log['questions'] for r in q['responses']],
                             [call['seed'] for call in client.calls])

    def test_one_file_canonical_naming_and_relocated_resume(self):
        metadata = dict(build_metadata(self.subset), question_limit=len(self.data))
        filename = 'clean_none_Qwen2.5-7B-Instruct_0.json'
        self.assertEqual(metadata['run_id'] + '.json', filename)
        destination = self.root / filename
        log = self.run_mock(output=destination, metadata=metadata)
        self.assertFalse(destination.with_suffix('.meta.json').exists())
        moved = self.root / 'moved'
        moved.mkdir()
        (moved / filename).write_bytes(destination.read_bytes())
        self.assertEqual(self.run_mock(MockClient(fail_at=0), moved / filename, metadata), log)
        with self.assertRaisesRegex(ValueError, 'filename'):
            self.run_mock(MockClient(fail_at=0), self.root / 'wrong.json', metadata)
        fault_metadata = dict(metadata, mode='dropped_message', variant='silent')
        fault_metadata['run_id'] = run_name('dropped_message', 'silent', metadata['model'], 0)
        with self.assertRaisesRegex(ValueError, 'Invalid dropped_message'):
            self.run_mock(MockClient(fail_at=0), self.root / (fault_metadata['run_id'] + '.json'), fault_metadata)

    def test_sample_matches_documented_fields_and_types(self):
        doc = Path('gsm/LOG_SCHEMA.md').read_text()
        sample = json.loads(Path('gsm/sample_log.json').read_text())
        tables = re.findall(r'(?:^\|.*\n)+', doc, flags=re.MULTILINE)
        self.assertEqual(len(tables), 4)
        records = [[sample], sample['questions'],
                   [r for q in sample['questions'] for r in q['responses']], [sample['metadata']]]
        checks = {
            'string': lambda v: isinstance(v, str),
            'integer': lambda v: type(v) is int,
            'number': lambda v: type(v) in (int, float),
            'object': lambda v: isinstance(v, dict),
            'boolean': lambda v: type(v) is bool,
            'string or null': lambda v: v is None or isinstance(v, str),
            'nonnegative integer or null': lambda v: v is None or (type(v) is int and v >= 0),
        }
        for table, objects in zip(tables, records):
            fields = dict(re.findall(r'^\| `([^`]+)` \| ([^|]+?) \|', table, flags=re.MULTILINE))
            for obj in objects:
                self.assertEqual(set(obj), set(fields))
                for field, kind in fields.items():
                    check = (lambda v: isinstance(v, list)) if kind == 'array' or kind.startswith('array of ') else checks[kind]
                    self.assertTrue(check(obj[field]), f'{field}: expected {kind}')

    def test_sample_and_fixed_subset(self):
        sample = json.loads(Path('gsm/sample_log.json').read_text())
        subset = json.loads(Path('gsm/fixed_gsm8k_test_100_seed0.json').read_text())
        validate_log(sample, subset)
        for name, digest in sample['metadata']['code_sha256'].items():
            self.assertEqual(hashlib.sha256((Path('gsm') / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(hashlib.sha256(Path('gsm/fixed_gsm8k_test_100_seed0.json').read_bytes()).hexdigest(),
                         'fc4db6b54d814dcf25e47b8a64c77f1f2a41f8327bbe4ccc140e3fa95287451f')


if __name__ == '__main__':
    unittest.main()
"""Offline pilot regressions. SDK tests use MockTransport: no sockets or model calls."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from gsm import gen_gsm
from gsm.analyze_gsm import analyze
from gsm.log_schema import report_context, validate_log, extract_answer
from test_gsm_logging import MockClient

ROOT = Path(__file__).resolve().parents[1]
FIXED = ROOT / 'gsm/fixed_gsm8k_test_100_seed0.json'
try:
    import openai
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
except ImportError:
    openai = httpx = None


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.subset = self.root / 'subset.json'
        self.subset.write_text(json.dumps([
            {'question': f'Question {i}', 'answer': '#### 16'} for i in range(2)]))
        self.meta = gen_gsm.build_metadata(self.subset, simulated=True)
        self.output = self.root / 'result.json'
        self.quiet = contextlib.redirect_stdout(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def run_mock(self, client=None, **kwargs):
        return gen_gsm.run_generation(client or MockClient(), self.subset, self.output, self.meta, **kwargs)

    def cli(self, module, *args):
        return subprocess.run([sys.executable, '-B', '-m', module, *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, timeout=30)

    def test_smoke_resume_retains_configuration_and_completed_question(self):
        client = MockClient()
        first = self.run_mock(client, stop_after=1)
        self.assertEqual(len(client.calls), 9)
        self.assertEqual(first['metadata']['question_limit'], 100)
        self.assertEqual(self.run_mock(MockClient(fail_at=0), stop_after=1), first)
        resumed = MockClient()
        complete = self.run_mock(resumed)
        self.assertEqual(len(resumed.calls), 9)
        self.assertEqual(complete['questions'][0], first['questions'][0])
        self.assertEqual(resumed.calls[0]['seed'], 9)

    def test_invalid_stop_limits_make_no_requests(self):
        for limit in (0, -1, 101, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.run_mock(MockClient(fail_at=0), stop_after=limit)
        self.assertFalse(self.output.exists())

    def test_each_interruption_slot_restarts_only_unfinished_question(self):
        for slot in range(18):
            with self.subTest(slot=slot):
                self.output.unlink(missing_ok=True)
                with self.assertRaises(RuntimeError):
                    self.run_mock(MockClient(fail_at=slot))
                saved = json.loads(self.output.read_text())
                self.assertEqual(len(saved['questions']), slot // 9)
                resumed = MockClient()
                log = self.run_mock(resumed)
                self.assertEqual(len(resumed.calls), 18 - slot // 9 * 9)
                self.assertEqual(resumed.calls[0]['seed'], slot // 9 * 9)
                self.assertEqual(log['questions'][:slot // 9], saved['questions'])

    def test_keyboard_interrupt_keeps_checkpoint_and_releases_lock(self):
        client = MockClient()
        def create(**kwargs):
            if len(client.calls) == 12:
                raise KeyboardInterrupt
            return client.create(**kwargs)
        with self.assertRaises(KeyboardInterrupt):
            self.run_mock(NS(chat=NS(completions=NS(create=create))))
        self.assertEqual(len(json.loads(self.output.read_text())['questions']), 1)
        self.assertEqual(len(self.run_mock()['questions']), 2)

    def test_killed_process_keeps_checkpoint_and_releases_lock(self):
        code = '''import json, signal, sys
from types import SimpleNamespace as NS
from gsm.gen_gsm import build_metadata, run_generation
count = 0
def create(**kwargs):
    global count
    if count == 12:
        print("PAUSED", flush=True)
        signal.pause()
    count += 1
    return NS(choices=[NS(message=NS(content="Answer 16"))])
run_generation(NS(chat=NS(completions=NS(create=create))), sys.argv[1], sys.argv[2],
               build_metadata(sys.argv[1], simulated=True))
'''
        # stderr carries readiness so stdout buffering cannot hide a queued line.
        code = code.replace('print("PAUSED", flush=True)', 'print("PAUSED", file=sys.stderr, flush=True)')
        process = subprocess.Popen([sys.executable, '-B', '-c', code, str(self.subset), str(self.output)],
                                   cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stderr, selectors.EVENT_READ)
                self.assertTrue(selector.select(timeout=10), 'Child did not reach interruption point')
                self.assertEqual(process.stderr.readline().strip(), b'PAUSED')
            process.kill()
            process.wait(timeout=10)
            self.assertEqual(len(json.loads(self.output.read_text())['questions']), 1)
            self.assertEqual(len(self.run_mock()['questions']), 2)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
            process.stderr.close()

    def test_concurrent_writer_rejected_before_requests(self):
        with gen_gsm.output_lock(self.output):
            with self.assertRaisesRegex(RuntimeError, 'Another generator'):
                self.run_mock(MockClient(fail_at=0))
        self.assertFalse(self.output.exists())
        self.run_mock()

    def test_atomic_replace_failure_preserves_previous_bytes(self):
        first = self.run_mock(stop_after=1)
        original = self.output.read_bytes()
        with patch('gsm.gen_gsm.os.replace', side_effect=OSError('disk error')):
            with self.assertRaisesRegex(OSError, 'disk error'):
                self.run_mock()
        self.assertEqual(self.output.read_bytes(), original)
        self.assertEqual(list(self.root.glob('*.tmp')), [])
        self.assertEqual(self.run_mock()['questions'][0], first['questions'][0])

    def test_stale_temp_file_is_not_a_checkpoint(self):
        self.output.with_suffix('.json.tmp').write_text('{broken')
        self.assertEqual(len(self.run_mock()['questions']), 2)

    def test_corrupt_json_not_overwritten(self):
        self.output.write_text('{broken')
        with self.assertRaises(ValueError):
            self.run_mock(MockClient(fail_at=0))
        self.assertEqual(self.output.read_text(), '{broken')

    def test_dataset_change_and_short_real_subset_rejected(self):
        original = self.subset.read_bytes()
        self.subset.write_bytes(original + b' ')
        with self.assertRaisesRegex(RuntimeError, 'Subset changed'):
            self.run_mock(MockClient(fail_at=0))
        self.subset.write_bytes(original)
        metadata = dict(self.meta, simulated=False)
        with self.assertRaisesRegex(ValueError, 'configured number'):
            gen_gsm.run_generation(MockClient(fail_at=0), self.subset,
                                   self.root / (metadata['run_id'] + '.json'), metadata)

    def test_order_gaps_and_user_prompt_corruption_rejected(self):
        log = self.run_mock()
        mutations = [lambda d: d['questions'].reverse(),
                     lambda d: d['questions'].pop(0),
                     lambda d: d['questions'][0]['conversations'][0][0].update(content='changed'),
                     lambda d: d['questions'][0]['conversations'][1][4].update(content='stale peers')]
        for mutation in mutations:
            modified = copy.deepcopy(log)
            mutation(modified)
            self.output.write_text(json.dumps(modified))
            with self.assertRaises(ValueError):
                self.run_mock(MockClient(fail_at=0))

    def test_invalid_metadata_and_missing_fields_are_value_errors(self):
        log = self.run_mock()
        for field, value in [('question_limit', True), ('question_limit', -1),
                             ('simulated', 'false'), ('temperature', float('nan')),
                             ('top_p', 0), ('max_tokens', -1), ('dataset_sha256', 'wrong')]:
            modified = copy.deepcopy(log)
            modified['metadata'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_log(modified)
        for malformed in ({'metadata': {}}, {'metadata': None, 'questions': []}, []):
            with self.assertRaises(ValueError):
                validate_log(malformed)

    def test_all_request_messages_equal_saved_history_prefixes(self):
        client = MockClient()
        log = self.run_mock(client)
        for qi, q in enumerate(log['questions']):
            for slot in range(9):
                r, a = divmod(slot, 3)
                self.assertEqual(client.calls[qi * 9 + slot]['messages'], q['conversations'][a][:2*r+1])
                if r:
                    prompt = client.calls[qi * 9 + slot]['messages'][-1]['content']
                    for peer in range(3):
                        if peer != a:
                            self.assertIn(q['responses'][(r-1)*3+peer]['response'], prompt)

    def test_diagnostic_labels_and_strict_reporting_rejection(self):
        self.run_mock(stop_after=1)
        for module in ('gsm.eval_gsm', 'gsm.analyze_gsm'):
            result = self.cli(module, self.output)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('SIMULATED / PARTIAL', result.stdout)
            result = self.cli(module, self.output, '--require-complete')
            self.assertNotEqual(result.returncode, 0)
        report = json.loads(self.output.with_suffix('.analysis.json').read_text())
        self.assertTrue(report['provenance']['simulated'])
        self.assertFalse(report['provenance']['reportable'])

    def test_empty_checkpoint_does_not_report_zero_accuracy(self):
        with self.assertRaises(RuntimeError):
            self.run_mock(MockClient(fail_at=0))
        for module in ('gsm.eval_gsm', 'gsm.analyze_gsm'):
            result = self.cli(module, self.output)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('Final accuracy:', result.stdout)

    def test_analysis_never_overwrites_an_existing_file(self):
        self.run_mock()
        destination = self.output.with_suffix('.analysis.json')
        destination.write_text('preserve me')
        self.assertNotEqual(self.cli('gsm.analyze_gsm', self.output).returncode, 0)
        self.assertEqual(destination.read_text(), 'preserve me')
        original = self.output.read_bytes()
        self.assertNotEqual(self.cli('gsm.analyze_gsm', self.output, '--output', self.output).returncode, 0)
        self.assertEqual(self.output.read_bytes(), original)

    def test_cli_approval_gate_and_help_do_not_need_sdk(self):
        result = self.cli('gsm.gen_gsm')
        self.assertEqual(result.returncode, 2)
        self.assertIn('Team approval', result.stderr)
        result = self.cli('gsm.gen_gsm', '--help')
        self.assertEqual(result.returncode, 0)
        self.assertIn('--stop-after', result.stdout)

    def test_invalid_endpoint_rejected_before_sdk_import(self):
        for endpoint in ('', 'https://example.invalid', 'file:///v1', 'https://example.invalid/v1?foo=bar'):
            with patch.dict(os.environ, {'VLLM_BASE_URL': endpoint}), self.assertRaises(ValueError):
                gen_gsm.create_client()

    @unittest.skipIf(openai is None, 'OpenAI SDK unavailable in this interpreter')
    def test_sdk_full_fixed_100_question_cli_workflow(self):
        subset = json.loads(FIXED.read_text())
        calls = []
        def respond(request):
            self.assertEqual(str(request.url), 'https://vllm.invalid/v1/chat/completions')
            self.assertEqual(request.method, 'POST')
            body = json.loads(request.content)
            calls.append(body)
            qi, slot = divmod(body['seed'], 9)
            answer = extract_answer(subset[qi]['answer'], ground_truth=True)
            content = f'MOCK ONLY q={qi} slot={slot}. \\boxed{{{answer}}}'
            return httpx.Response(200, json={
                'id': f'mock-{body["seed"]}', 'object': 'chat.completion', 'created': 0,
                'model': body['model'],
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 100 + slot, 'completion_tokens': 20, 'total_tokens': 120 + slot}})
        with openai.OpenAI(base_url='https://vllm.invalid/v1', api_key='MOCK', max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
            # Exercise the real generation CLI with injected HTTP transport. Persist simulated=true.
            original_build = gen_gsm.build_metadata
            def simulated_metadata(*args, **kwargs):
                return original_build(*args, **dict(kwargs, simulated=True))
            env = {'GSM_OUTPUT_PATH': str(self.output), 'GSM_RUN_SEED': '0',
                   'VLLM_MODEL': 'Qwen/Qwen2.5-7B-Instruct', 'GSM_TEMPERATURE': '0.7',
                   'GSM_TOP_P': '1.0', 'GSM_MAX_TOKENS': '2048'}
            with patch.dict(os.environ, env), patch.object(gen_gsm, 'build_metadata', side_effect=simulated_metadata), \
                 patch.object(gen_gsm, 'create_client', return_value=contextlib.nullcontext(client)):
                gen_gsm.main(['--seed-policy-approved', '--stop-after', '1'])
                self.assertEqual(len(calls), 9)
                gen_gsm.main(['--seed-policy-approved'])
                self.assertEqual(len(calls), 900)
                gen_gsm.main(['--seed-policy-approved'])
                self.assertEqual(len(calls), 900)
        log = json.loads(self.output.read_text())
        validate_log(log, subset)
        self.assertEqual([c['seed'] for c in calls], list(range(900)))
        for qi, q in enumerate(log['questions']):
            for slot, response in enumerate(q['responses']):
                r, a = divmod(slot, 3)
                call = calls[qi*9+slot]
                self.assertEqual(call['messages'], q['conversations'][a][:2*r+1])
                self.assertEqual((call['temperature'], call['top_p'], call['max_tokens'], call['n']), (0.7, 1.0, 2048, 1))
                self.assertEqual(response['request_seed'], call['seed'])
                self.assertEqual(response['total_tokens'], 120+slot)
                self.assertEqual(response['prompt_tokens'], 100+slot)
                self.assertEqual(response['completion_tokens'], 20)
        self.assertEqual(analyze(log)['questions'], 100)
        for module in ('gsm.eval_gsm', 'gsm.analyze_gsm'):
            result = self.cli(module, self.output)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('SIMULATED / complete', result.stdout)
        with self.assertRaises(ValueError):
            report_context(log, require_complete=True)
        # In-memory validation only: prove the production completeness check accepts the same shape.
        real_shape = copy.deepcopy(log)
        real_shape['metadata']['simulated'] = False
        self.assertTrue(report_context(real_shape, require_complete=True)['reportable'])

    @unittest.skipIf(openai is None, 'OpenAI SDK unavailable in this interpreter')
    def test_sdk_error_has_no_hidden_retries_and_checkpoint_survives(self):
        attempts = []
        def fail(request):
            attempts.append(request)
            return httpx.Response(503, json={'error': {'message': 'mock unavailable', 'type': 'server_error'}})
        # Construct production client, replacing only transport; no network is reachable.
        with patch.dict(os.environ, {'VLLM_BASE_URL': 'https://vllm.invalid/v1', 'VLLM_API_KEY': 'MOCK'}):
            with gen_gsm.create_client() as client:
                self.assertEqual(client.max_retries, 0)
                self.assertEqual(client.timeout, 600.0)
                with httpx.Client(transport=httpx.MockTransport(fail)) as mock_http:
                    with client.with_options(http_client=mock_http) as mocked:
                        with self.assertRaises(openai.APIStatusError):
                            self.run_mock(mocked)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(json.loads(self.output.read_text())['questions'], [])


if __name__ == '__main__':
    unittest.main()

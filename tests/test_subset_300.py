"""Offline tests for the fixed 300-question subset and the --subset option (no GPU, no API calls)."""
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gsm import gen_gsm
from gsm.gen_gsm import build_metadata, run_generation
from gsm.log_schema import FIXED_SUBSETS, extract_answer, question_id, report_context
from test_gsm_logging import MockClient

GSM = Path(__file__).resolve().parents[1] / 'gsm'


class Subset300Tests(unittest.TestCase):
    def test_files_match_registered_hashes_and_sizes(self):
        for size, (name, digest) in FIXED_SUBSETS.items():
            data = (GSM / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            self.assertEqual(len(json.loads(data)), size)

    def test_300_extends_the_pilot_100_in_order(self):
        pilot = json.loads((GSM / FIXED_SUBSETS[100][0]).read_text())
        full = json.loads((GSM / FIXED_SUBSETS[300][0]).read_text())
        self.assertEqual(full[:100], pilot)
        self.assertEqual(len({question_id(q['question']) for q in full}), 300)
        for q in full:
            self.assertEqual(set(q), {'question', 'answer'})
            self.assertIsNotNone(extract_answer(q['answer'], ground_truth=True))

    def test_build_metadata_records_the_subset_size(self):
        meta = build_metadata(GSM / FIXED_SUBSETS[300][0], question_limit=300)
        self.assertEqual((meta['question_limit'], meta['subset_id']), (300, FIXED_SUBSETS[300][0]))
        self.assertEqual(meta['dataset_sha256'], FIXED_SUBSETS[300][1])
        self.assertEqual(build_metadata(GSM / FIXED_SUBSETS[100][0])['question_limit'], 100)  # default unchanged

    def test_unsupported_subset_size_is_rejected(self):
        with self.assertRaises(SystemExit):
            gen_gsm.main(['--subset', '200', '--seed-policy-approved'])

    def test_strict_report_accepts_a_complete_300_clean_run_only(self):
        path = GSM / FIXED_SUBSETS[300][0]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'clean_none_Qwen2.5-7B-Instruct_0.json'
            log = run_generation(MockClient(), path, output, build_metadata(path, question_limit=300))
        self.assertEqual(len(log['questions']), 300)
        self.assertTrue(report_context(log, require_complete=True)['reportable'])
        partial = copy.deepcopy(log)
        partial['questions'] = partial['questions'][:299]
        with self.assertRaises(ValueError):
            report_context(partial, require_complete=True)

    def test_cli_smoke_with_subset_300_writes_a_300_question_log(self):
        @contextlib.contextmanager
        def fake_client():
            yield MockClient()

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'clean_none_Qwen2.5-7B-Instruct_0.json'
            env = {'GSM_OUTPUT_PATH': str(output), 'GSM_RUN_SEED': '0'}
            with patch.dict(os.environ, env), patch.object(gen_gsm, 'create_client', fake_client):
                gen_gsm.main(['--subset', '300', '--seed-policy-approved', '--stop-after', '1'])
            log = json.loads(output.read_text())
        self.assertEqual(log['metadata']['question_limit'], 300)
        self.assertEqual(log['metadata']['subset_id'], FIXED_SUBSETS[300][0])
        self.assertEqual(log['metadata']['dataset_sha256'], FIXED_SUBSETS[300][1])
        self.assertEqual(len(log['questions']), 1)
        self.assertEqual(len(log['questions'][0]['responses']), 9)


if __name__ == '__main__':
    unittest.main()

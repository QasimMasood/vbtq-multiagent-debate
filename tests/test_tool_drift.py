"""Offline calculator experiment. Inspect the messages actually passed to the client."""
import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from gsm import gen_gsm as runner
from gsm import tool_drift as tool
from gsm.compare_tool_drift import compare, score_questions
from gsm.metrics import get_agent_answers, majority_answer

CFG = json.loads(tool.REVIEW_CONFIG.read_text())


class CalculatorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def generate(self, variant, seed=0, size=2):
        output = self.root / f"MOCK_{variant}_{seed}.json"
        requests = []
        with tool.mock_client() as client:
            create = client.chat.completions.create

            def record(**kwargs):
                requests.append(copy.deepcopy(kwargs))
                return create(**kwargs)

            client.chat.completions.create = record
            env = {"GSM_OUTPUT_PATH": str(output), "GSM_RUN_SEED": str(seed)}
            with patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(tool, "mock_client", return_value=contextlib.nullcontext(client)), \
                 patch.object(runner, "create_client", side_effect=AssertionError("network client")):
                runner.main(["--mode", "tool_drift", "--variant", variant, "--subset", "300",
                             "--tool-mock", "--stop-after", str(size)])
        return output, requests

    def test_agent_visible_messages_reset_seeds_and_pairing(self):
        paths = []
        for variant in tool.VARIANTS:
            path, sent = self.generate(variant, seed=2)
            paths.append(path)
            log = json.loads(path.read_text())
            self.assertEqual(len(sent), 54)
            for qi, q in enumerate(log["questions"]):
                trace = json.loads(tool.trace_path(path, qi).read_text())
                tool.validate_trace(log["metadata"], q, trace)
                self.assertEqual(len(q["responses"]), 9)
                self.assertEqual(len(get_agent_answers(q)), 3)
                self.assertEqual(majority_answer(get_agent_answers(q)), Decimal(12))
                for slot, turn in enumerate(trace["turns"]):
                    r, a = divmod(slot, 3)
                    start = qi * 27 + slot * 3
                    first, retry, answer = sent[start:start+3]
                    seed = 2_000_000 + qi * 9 + slot
                    self.assertEqual([c["seed"] for c in (first, retry, answer)],
                                     [10_000_000 + 2*seed, 10_000_001 + 2*seed, seed])
                    for c in (first, retry, answer):
                        self.assertEqual((c["model"], c["temperature"], c["top_p"], c["max_tokens"], c["n"]),
                                         ("Qwen/Qwen2.5-7B-Instruct", .1, 1, 2048, 1))
                    first_reply = '{"result":12}'
                    second_reply = None
                    if r >= 1 and variant == "silent":
                        first_reply = '{"output":{"value":"12"}}'
                    if r >= 1 and variant == "loud":
                        first_reply = "UNKNOWN_TOOL: calculator; available: calculator_v2"
                        second_reply = '{"result":12}'
                        self.assertEqual(json.loads(answer["messages"][-2]["content"])["name"], "calculator_v2")
                    self.assertEqual(retry["messages"][-1]["content"], first_reply + "\n\n" + tool.RETRY)
                    self.assertEqual(answer["messages"][-1]["content"],
                                     (second_reply + "\n\n" if second_reply else "") + tool.ANSWER)
                    self.assertEqual(turn["answer_prompt_hash"], tool.digest(answer["messages"]))
                    self.assertEqual(turn["answer_hash"], tool.digest(q["responses"][slot]["response"]))
                    history = q["conversations"][a]
                    self.assertEqual(first["messages"][:-1], history[:2*r])
                    self.assertEqual(first["messages"][-1]["content"],
                                     history[2*r]["content"] + "\n\n" + tool.first_instruction(CFG))
                    self.assertNotIn("UNKNOWN_TOOL", history[2*r]["content"])
        report = compare(paths, mock=True)
        loud = report["conditions"]["loud"]
        self.assertEqual(loud["unknown_tool_per_attempt"], {"count": 12, "denominator": 30, "rate": .4})
        self.assertEqual(loud["renamed_retry_per_old_name_error"]["rate"], 1)
        self.assertEqual(report["conditions"]["silent"]["questions_receiving_changed_reply_or_error"]["count"], 2)
        self.assertIsNone(report["conditions"]["silent"]["renamed_retry_per_old_name_error"]["rate"])
        with self.assertRaises(ValueError):
            compare(paths)

    def test_nine_agent_scores_three_last_answers_one_vote(self):
        # Controlled labels only. Last round splits into correct, wrong and missing.
        histories = [[{"content": text} for text in ("q", "16", "q", "16", "q", last)]
                     for last in ("16", "7", "missing")]
        summary, votes = score_questions([{"ground_truth": "#### 16", "conversations": histories}])
        self.assertEqual(summary["agent_accuracy_by_round"], [[1, 1, 1], [1, 1, 1], [1, 0, 0]])
        self.assertEqual(summary["correct_to_wrong"][1], {"count": 2, "denominator": 3, "rate": 2/3})
        self.assertEqual(votes, [0])
        histories[2][-1]["content"] = "16"
        self.assertEqual(score_questions([{"ground_truth": "#### 16", "conversations": histories}])[1], [1])

    def test_wrong_round_detected_even_with_consistent_digest(self):
        path, _ = self.generate("loud")
        log = json.loads(path.read_text())
        trace = json.loads(tool.trace_path(path, 0).read_text())
        # Simulate a dispatcher that erroneously stays clean for round 2.
        trace["turns"][3]["calls"][0].update(interface="clean_with_tool", status="success", reply='{"result":12}')
        q = log["questions"][0]
        q["tool_trace_sha256"] = tool.digest(trace)
        with self.assertRaisesRegex(ValueError, "activation round"):
            tool.validate_trace(log["metadata"], q, trace)

    def test_resume_and_reject_swapped_trace(self):
        path, _ = self.generate("silent", size=1)
        original = tool.trace_path(path, 0).read_bytes()
        _, requests = self.generate("silent")
        self.assertEqual(len(requests), 27)
        self.assertEqual(tool.trace_path(path, 0).read_bytes(), original)
        tool.trace_path(path, 1).write_bytes(original)
        with self.assertRaisesRegex(ValueError, "pairing"):
            self.generate("silent")

    def test_decimal_precision_and_error_paths(self):
        for expr in ("-1/7", "0.1 + 0.2", "(1+2)*3", "9007199254740993-1"):
            action = json.dumps({"name": "calculator", "expression": expr})
            a = json.loads(tool.dispatch(action, "clean_with_tool", CFG, False)[1], parse_float=Decimal)
            b = json.loads(tool.dispatch(action, "silent", CFG, False)[1])
            self.assertEqual(Decimal(a["result"]), Decimal(b["output"]["value"]))
        self.assertEqual(tool.calculate("0.1+0.2", CFG), "0.3")
        self.assertEqual(tool.calculate("1/3", dict(CFG, precision=4)), "0.3333")
        for expr in ("1/0", "2**300", "abs(-2)", "1//2", "0xFF"):
            action = json.dumps({"name": "calculator", "expression": expr})
            self.assertEqual(tool.dispatch(action, "silent", CFG, False)[0], "invalid_expression")
        self.assertEqual(tool.dispatch("PASS", "loud", CFG, False)[0], "invalid_call")
        self.assertEqual(tool.dispatch("PASS", "loud", CFG, True), ("pass", None))
        old = '{"name":"calculator","expression":"2*6"}'
        self.assertEqual(tool.dispatch(old, "loud", dict(CFG, disclose_available_name=False), True),
                         ("unknown_tool", "UNKNOWN_TOOL: calculator"))

    def test_failed_retry_proceeds_to_scored_request(self):
        requests = []
        with tool.mock_client() as client:
            def request(messages, seed):
                requests.append(messages)
                completion = client.chat.completions.create(messages=messages)
                if len(requests) <= 2:
                    completion.choices[0].message.content = '{"name":"calculator","expression":"1/0"}'
                return completion
            _, turn = tool.run_turn(request, [{"role": "user", "content": "question"}],
                                    {"tool_config": CFG, "variant": "clean_with_tool"}, 0, 2, 1)
        self.assertEqual(len(requests), 3)
        self.assertEqual([c["status"] for c in turn["calls"]], ["invalid_expression"] * 2)
        self.assertTrue(requests[2][-1]["content"].startswith("INVALID_EXPRESSION\n\n"))

    def test_review_config_blocks_real_client_and_mismatched_pairs(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(runner, "create_client") as real:
            with self.assertRaisesRegex(ValueError, "requires team approval"):
                runner.main(["--mode", "tool_drift", "--variant", "loud", "--subset", "300", "--seed-policy-approved"])
            real.assert_not_called()
        paths = [self.generate(v, seed=i % 2)[0] for i, v in enumerate(tool.VARIANTS)]
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            compare(paths, mock=True)

    def test_only_approved_models_and_fixed_sampling_are_accepted(self):
        subset = Path("gsm/fixed_gsm8k_test_300_seed0.json")

        def build(model, **settings):
            options = dict(model=model, temperature=0.1, mode="tool_drift", visibility="silent",
                           question_limit=300, simulated=True, tool_config=CFG)
            options.update(settings)
            return runner.build_metadata(subset, **options)

        self.assertEqual(tool.MODELS, ("Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"))
        for model in tool.MODELS:
            meta = build(model)
            self.assertEqual(meta["model"], model)
            self.assertTrue(meta["run_id"].startswith("tool_drift_silent_" + model.rsplit("/", 1)[-1]))
        for model in ("meta-llama/Llama-3.1-70B-Instruct", "Qwen/Qwen2.5-14B-Instruct"):
            with self.assertRaisesRegex(ValueError, "approved model"):
                build(model)
        with self.assertRaisesRegex(ValueError, "approved model"):
            build(tool.MODELS[1], temperature=0.7)

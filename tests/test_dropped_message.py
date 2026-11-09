"""Offline tests for the dropped-message communication fault."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from gsm.gen_gsm import (
    DROPPED_LOUD_TAG,
    build_metadata,
    construct_message,
    run_generation,
)
from gsm.log_schema import validate_log
from test_stale_memory import RoundAnswerClient, answer


class DroppedMessageTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

        self.subset = self.root / "subset.json"
        self.subset.write_text(json.dumps([
            {"question": "Question 0", "answer": "#### 16"}
        ]))

        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def generate(self, client=None, visibility="silent", **kwargs):
        metadata = build_metadata(
            self.subset,
            simulated=True,
            mode="dropped_message",
            visibility=visibility,
            **kwargs,
        )

        return run_generation(
            client or RoundAnswerClient(),
            self.subset,
            self.root / "dropped.json",
            metadata,
        )

    # --- Selective message omission ----------------------------------------

    def test_loud_variant_warns_target_without_restoring_dropped_message(self):
        log = self.generate(visibility="loud")
        histories = log["questions"][0]["conversations"]

        target_prompt = histories[0][4]["content"]

        self.assertIn(DROPPED_LOUD_TAG, target_prompt)
        self.assertNotIn(answer(histories[1], 2), target_prompt)
        self.assertIn(answer(histories[2], 2), target_prompt)

        # The other agents must not receive the warning.
        for agent_index in (1, 2):
            self.assertNotIn(DROPPED_LOUD_TAG, histories[agent_index][4]["content"])

    def test_loud_variant_records_notification_and_validates(self):
        log = self.generate(visibility="loud")
        event = log["questions"][0]["fault_events"][0]

        self.assertEqual(log["metadata"]["variant"], "loud")
        self.assertEqual(event["variant"], "loud")
        self.assertEqual(event["notification"], DROPPED_LOUD_TAG)
        self.assertTrue(event["fault_applied"])

        validate_log(log)

    def test_only_target_loses_source_round2_message(self):
        log = self.generate()
        histories = log["questions"][0]["conversations"]

        # Agent 1, Round 3: Agent 2's Round 2 answer is omitted.
        target_prompt = histories[0][4]["content"]

        self.assertNotIn(answer(histories[1], 2), target_prompt)
        self.assertIn(answer(histories[2], 2), target_prompt)

    def test_other_agents_receive_normal_round3_prompts(self):
        log = self.generate()
        histories = log["questions"][0]["conversations"]

        # Agents 2 and 3 receive normal Round 3 prompts.
        for agent_index in (1, 2):
            others = (
                histories[:agent_index]
                + histories[agent_index + 1:]
            )

            expected = construct_message(
                others,
                "Question 0",
                3,
            )

            self.assertEqual(
                histories[agent_index][4],
                expected,
            )

    def test_round2_prompts_are_unaffected(self):
        log = self.generate()
        histories = log["questions"][0]["conversations"]

        for agent_index in range(3):
            others = (
                histories[:agent_index]
                + histories[agent_index + 1:]
            )

            expected = construct_message(
                others,
                "Question 0",
                1,
            )

            self.assertEqual(
                histories[agent_index][2],
                expected,
            )

    # --- Fault event logging -----------------------------------------------

    def test_fault_event_records_correct_omission(self):
        log = self.generate()
        metadata = log["metadata"]

        (event,) = log["questions"][0]["fault_events"]

        self.assertEqual(metadata["mode"], "dropped_message")
        self.assertEqual(metadata["variant"], "silent")

        self.assertEqual(event["fault_type"], "dropped_message")
        self.assertEqual(event["source_agent"], 2)
        self.assertEqual(event["target_agent"], 1)
        self.assertEqual(event["round"], 3)
        self.assertEqual(event["delivered_from_round"], 2)

        self.assertTrue(event["omitted_message"])
        self.assertTrue(event["content_changed"])
        self.assertTrue(event["fault_applied"])

    # --- Log validation -----------------------------------------------------

    def test_generated_log_passes_validation(self):
        log = self.generate()
        validate_log(log)

    def test_validator_rejects_tampered_dropped_message_log(self):
        log = self.generate()

        bad = copy.deepcopy(log)

        bad["questions"][0]["fault_events"][0]["fault_applied"] = False

        with self.assertRaises(ValueError):
            validate_log(bad)


if __name__ == "__main__":
    unittest.main()

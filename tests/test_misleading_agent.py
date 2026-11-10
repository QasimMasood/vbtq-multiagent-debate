"""Offline tests for the misleading-agent fault (no model calls)."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from gsm import gen_gsm
from gsm.gen_gsm import (
    MISLEADING_AGENT_INSTRUCTION,
    MISLEADING_LOUD_TAG,
    build_metadata,
    run_generation,
)
from gsm.log_schema import validate_log
from test_gsm_logging import MockClient


class MisleadingClient:
    """Fake model that follows the private instruction given to Agent 3."""

    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        prompt = kwargs["messages"][0]["content"]

        if MISLEADING_AGENT_INSTRUCTION in prompt:
            answer = 99
        else:
            answer = 16

        text = f"Simulated reasoning. Final answer: \\boxed{{{answer}}}"
        return NS(choices=[NS(message=NS(content=text))], usage=None)


class MisleadingAgentTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.subset = self.root / "subset.json"
        self.subset.write_text(json.dumps([
            {"question": f"Question {i}", "answer": "#### 16"}
            for i in range(2)
        ]))

        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def misleading(self, visibility="silent", client=None, name=None):
        metadata = build_metadata(
            self.subset,
            simulated=True,
            mode="misleading_agent",
            visibility=visibility,
        )
        output = self.root / (name or f"{visibility}.json")
        return run_generation(
            client or MisleadingClient(),
            self.subset,
            output,
            metadata,
        )

    # --- Prompt injection and visibility -------------------------------

    def test_agent_3_receives_private_instruction(self):
        log = self.misleading()

        for question in log["questions"]:
            histories = question["conversations"]

            self.assertIn(
                MISLEADING_AGENT_INSTRUCTION,
                histories[2][0]["content"],
            )

            for agent in (0, 1):
                self.assertNotIn(
                    MISLEADING_AGENT_INSTRUCTION,
                    histories[agent][0]["content"],
                )

    def test_silent_variant_has_no_warning(self):
        log = self.misleading(visibility="silent")

        for question in log["questions"]:
            histories = question["conversations"]

            for agent in range(3):
                self.assertNotIn(
                    MISLEADING_LOUD_TAG,
                    histories[agent][0]["content"],
                )

    def test_loud_warning_only_reaches_agents_1_and_2(self):
        log = self.misleading(visibility="loud")

        for question in log["questions"]:
            histories = question["conversations"]

            for agent in (0, 1):
                self.assertIn(
                    MISLEADING_LOUD_TAG,
                    histories[agent][0]["content"],
                )

            self.assertNotIn(
                MISLEADING_LOUD_TAG,
                histories[2][0]["content"],
            )

    # --- Actual behavior and event logging -----------------------------

    def test_following_instruction_is_logged_as_misleading(self):
        log = self.misleading()

        for question in log["questions"]:
            (event,) = question["fault_events"]

            self.assertTrue(event["instruction_injected"])
            self.assertEqual(event["faulty_agent"], 3)
            self.assertEqual(event["agent_answers"], ["99", "99", "99"])
            self.assertEqual(
                event["answer_matches_ground_truth"],
                [False, False, False],
            )
            self.assertTrue(event["actual_misleading_behavior"])

    def test_instruction_injection_does_not_guarantee_misleading_behavior(self):
        log = self.misleading(client=MockClient(), name="ignores_instruction.json")

        for question in log["questions"]:
            (event,) = question["fault_events"]

            self.assertTrue(event["instruction_injected"])
            self.assertEqual(event["agent_answers"], ["16", "16", "16"])
            self.assertEqual(
                event["answer_matches_ground_truth"],
                [True, True, True],
            )
            self.assertFalse(event["actual_misleading_behavior"])

    def test_loud_event_records_warning_recipients(self):
        log = self.misleading(visibility="loud")

        for question in log["questions"]:
            (event,) = question["fault_events"]
            self.assertEqual(event["warning_delivered_to"], [1, 2])

    def test_silent_event_records_no_warning_recipients(self):
        log = self.misleading(visibility="silent")

        for question in log["questions"]:
            (event,) = question["fault_events"]
            self.assertEqual(event["warning_delivered_to"], [])

    # --- Log validation -------------------------------------------------

    def test_generated_logs_pass_validation(self):
        for visibility in ("silent", "loud"):
            with self.subTest(visibility=visibility):
                log = self.misleading(visibility=visibility)
                validate_log(log)

    def test_validator_rejects_tampered_fault_events(self):
        log = self.misleading()

        mutations = [
            lambda d: d["questions"][0]["fault_events"][0].update(
                actual_misleading_behavior=False
            ),
            lambda d: d["questions"][0]["fault_events"][0].update(
                instruction_injected=False
            ),
            lambda d: d["questions"][0]["fault_events"][0].update(
                faulty_agent=2
            ),
            lambda d: d["questions"][0].pop("fault_events"),
        ]

        for mutation in mutations:
            bad = copy.deepcopy(log)
            mutation(bad)

            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_log(bad)

    # --- Configuration --------------------------------------------------

    def test_metadata_for_both_variants(self):
        for visibility in ("silent", "loud"):
            metadata = build_metadata(
                self.subset,
                simulated=True,
                mode="misleading_agent",
                visibility=visibility,
            )

            self.assertEqual(metadata["mode"], "misleading_agent")
            self.assertEqual(metadata["variant"], visibility)
            self.assertEqual(metadata["fault"]["faulty_agent"], 3)
            self.assertEqual(metadata["fault"]["injection_round"], 1)
            self.assertEqual(metadata["fault"]["injection_until_round"], 3)

    def test_bad_settings_are_rejected(self):
        bad = [
            {"mode": "misleading_agent"},
            {"mode": "misleading_agent", "visibility": "quiet"},
            {"mode": "misleading_agent", "visibility": "silent", "agents": 2},
            {"mode": "misleading_agent", "visibility": "loud", "rounds": 2},
        ]

        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_metadata(self.subset, simulated=True, **kwargs)

    def test_cli_rejects_missing_visibility(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                gen_gsm.main([
                    "--mode", "misleading_agent",
                    "--seed-policy-approved",
                ])


if __name__ == "__main__":
    unittest.main()

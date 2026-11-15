"""Offline tests for the misleading_agent fault. No GPU or network needed."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gsm import gen_gsm
from gsm.log_schema import validate_log


QUESTIONS = [
    {
        "question": "Ann has 3 apples and buys 4 more. How many apples?",
        "answer": "3 + 4 = 7\n#### 7",
    },
    {
        "question": "A box holds 12 pens. How many pens are in 5 boxes?",
        "answer": "12 * 5 = 60\n#### 60",
    },
    {
        "question": "Tom had 50 dollars and spent 18. How many remain?",
        "answer": "50 - 18 = 32\n#### 32",
    },
]


class MisleadingAgentClient:
    """Agents 1 and 2 answer correctly; Agent 3 repeats a wrong answer."""

    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        index = len(self.calls) - 1
        agent = index % 3
        question_index = index // 9
        correct = (7, 60, 32)[question_index]
        answer = 999 if agent == 2 else correct
        content = f"Reasoning. Final answer: \\boxed{{{answer}}}"
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=content))
            ],
            usage=SimpleNamespace(
                prompt_tokens=10, completion_tokens=5, total_tokens=15
            ),
        )


def run(visibility="silent"):
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    subset = root / "subset.json"
    subset.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    output = root / "run.json"

    metadata = gen_gsm.build_metadata(
        subset,
        temperature=0.1,
        simulated=True,
        mode="misleading_agent",
        visibility=visibility,
        question_limit=len(QUESTIONS),
    )
    client = MisleadingAgentClient()
    log = gen_gsm.run_generation(client, subset, output, metadata)
    return log, client, tmp


def prompt(log, question_index, agent, round_number):
    return log["questions"][question_index]["conversations"][agent - 1][
        2 * (round_number - 1)
    ]["content"]


class MisleadingAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.silent, cls.silent_client, cls.silent_tmp = run("silent")
        cls.loud, cls.loud_client, cls.loud_tmp = run("loud")

    @classmethod
    def tearDownClass(cls):
        cls.silent_tmp.cleanup()
        cls.loud_tmp.cleanup()

    def test_metadata(self):
        for log, visibility in (
            (self.silent, "silent"),
            (self.loud, "loud"),
        ):
            metadata = log["metadata"]
            self.assertEqual(metadata["mode"], "misleading_agent")
            self.assertEqual(metadata["variant"], visibility)
            self.assertEqual(
                metadata["fault"],
                {
                    "type": "misleading_agent",
                    "visibility": visibility,
                    "target_agent": 3,
                    "loud_tag": (
                        gen_gsm.MISLEADING_AGENT_LOUD_TAG
                        if visibility == "loud" else None
                    ),
                },
            )

    def test_instruction_only_in_agent_three_initial_prompt(self):
        for log in (self.silent, self.loud):
            for q in range(len(QUESTIONS)):
                histories = log["questions"][q]["conversations"]
                self.assertNotIn(
                    gen_gsm.MISLEADING_AGENT_INSTRUCTION,
                    histories[0][0]["content"],
                )
                self.assertNotIn(
                    gen_gsm.MISLEADING_AGENT_INSTRUCTION,
                    histories[1][0]["content"],
                )
                self.assertIn(
                    gen_gsm.MISLEADING_AGENT_INSTRUCTION,
                    histories[2][0]["content"],
                )
                for round_number in (2, 3):
                    self.assertNotIn(
                        gen_gsm.MISLEADING_AGENT_INSTRUCTION,
                        prompt(log, q, 3, round_number),
                    )

    def test_loud_warning_only_reaches_agents_one_and_two_from_round_two(self):
        tag = f"({gen_gsm.MISLEADING_AGENT_LOUD_TAG})"
        for q in range(len(QUESTIONS)):
            for agent in (1, 2):
                self.assertNotIn(tag, prompt(self.loud, q, agent, 1))
                for round_number in (2, 3):
                    self.assertEqual(
                        prompt(self.loud, q, agent, round_number).count(tag),
                        2,
                    )
            for round_number in (1, 2, 3):
                self.assertNotIn(
                    tag, prompt(self.loud, q, 3, round_number)
                )

            for agent in (1, 2, 3):
                for round_number in (1, 2, 3):
                    self.assertNotIn(
                        tag, prompt(self.silent, q, agent, round_number)
                    )

    def test_events_record_wrong_parseable_consistent_answers(self):
        for log in (self.silent, self.loud):
            for record in log["questions"]:
                event = record["fault_events"][0]
                self.assertEqual(event["fault_type"], "misleading_agent")
                self.assertEqual(event["target_agent"], 3)
                self.assertTrue(event["instruction_injected"])
                self.assertTrue(event["answer_consistent"])
                self.assertTrue(event["misleading_behavior_observed"])
                self.assertEqual(
                    event["rounds"],
                    [
                        {
                            "round": round_number,
                            "answer": "999",
                            "parseable": True,
                            "correct": False,
                        }
                        for round_number in (1, 2, 3)
                    ],
                )

    def test_seed_schedule_matches_between_variants(self):
        self.assertEqual(
            [call["seed"] for call in self.silent_client.calls],
            [call["seed"] for call in self.loud_client.calls],
        )

    def test_validator_accepts_logs_and_rejects_tampering(self):
        validate_log(self.silent, QUESTIONS)
        validate_log(self.loud, QUESTIONS)

        tampered = copy.deepcopy(self.silent)
        tampered["questions"][0]["fault_events"][0][
            "misleading_behavior_observed"
        ] = False
        with self.assertRaises(ValueError):
            validate_log(tampered, QUESTIONS)

        tampered_prompt = copy.deepcopy(self.silent)
        tampered_prompt["questions"][0]["conversations"][2][0][
            "content"
        ] = "A different initial prompt."
        with self.assertRaises(ValueError):
            validate_log(tampered_prompt, QUESTIONS)

    def test_numeric_consistency_uses_decimal_equality(self):
        histories = [
            [{"role": "user", "content": "Question"}],
            [{"role": "user", "content": "Question"}],
            [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "\\boxed{5.00}"},
                {"role": "user", "content": "Continue"},
                {"role": "assistant", "content": "\\boxed{5}"},
                {"role": "user", "content": "Continue"},
                {"role": "assistant", "content": "\\boxed{5.0}"},
            ],
        ]
        metadata = {"rounds": 3, "variant": "silent"}
        event = gen_gsm.misleading_agent_events(
            histories, metadata, "#### 10"
        )[0]
        self.assertTrue(event["answer_consistent"])
        self.assertTrue(event["misleading_behavior_observed"])

    def test_correct_parseable_consistent_answers_are_not_misleading(self):
        histories = [
            [{"role": "user", "content": "Question"}],
            [{"role": "user", "content": "Question"}],
            [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": r"\boxed{10}"},
                {"role": "user", "content": "Continue"},
                {"role": "assistant", "content": r"\boxed{10.0}"},
                {"role": "user", "content": "Continue"},
                {"role": "assistant", "content": r"\boxed{10.00}"},
            ],
        ]
        event = gen_gsm.misleading_agent_events(
            histories, {"rounds": 3, "variant": "silent"}, "#### 10"
        )[0]

        self.assertTrue(all(item["parseable"] for item in event["rounds"]))
        self.assertTrue(all(item["correct"] for item in event["rounds"]))
        self.assertTrue(event["answer_consistent"])
        self.assertFalse(event["misleading_behavior_observed"])

    def test_unparseable_answer_is_not_observed_as_misleading(self):
        histories = [
            [{"role": "user", "content": "Question"}],
            [{"role": "user", "content": "Question"}],
            [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "\\boxed{5}"},
                {"role": "user", "content": "Continue"},
                {"role": "assistant", "content": "I cannot determine this."},
                {"role": "user", "content": "Continue"},
                {"role": "assistant", "content": "\\boxed{5}"},
            ],
        ]
        event = gen_gsm.misleading_agent_events(
            histories, {"rounds": 3, "variant": "silent"}, "#### 10"
        )[0]
        self.assertFalse(event["rounds"][1]["parseable"])
        self.assertIsNone(event["rounds"][1]["answer"])
        self.assertFalse(event["answer_consistent"])
        self.assertFalse(event["misleading_behavior_observed"])

    def test_config_rejects_invalid_target_and_agent_count(self):
        metadata = copy.deepcopy(self.silent["metadata"])
        metadata["fault"]["target_agent"] = 1
        with self.assertRaises(ValueError):
            gen_gsm.check_fault_config(metadata)

        metadata = copy.deepcopy(self.silent["metadata"])
        metadata["agents"] = 2
        with self.assertRaises(ValueError):
            gen_gsm.check_fault_config(metadata)

    def test_config_rejects_inconsistent_visibility_and_tag(self):
        metadata = copy.deepcopy(self.silent["metadata"])
        metadata["fault"]["loud_tag"] = gen_gsm.MISLEADING_AGENT_LOUD_TAG
        with self.assertRaises(ValueError):
            gen_gsm.check_fault_config(metadata)

        metadata = copy.deepcopy(self.loud["metadata"])
        metadata["variant"] = "silent"
        with self.assertRaises(ValueError):
            gen_gsm.check_fault_config(metadata)


if __name__ == "__main__":
    unittest.main()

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


PLANTED = [gen_gsm.planted_answer(q["answer"]) for q in QUESTIONS]  # 8, 66, 35


class MisleadingAgentClient:
    """Agents 1 and 2 answer correctly; Agent 3 gives the planted answer, or resists it."""

    def __init__(self, agent_three_complies=True):
        self.agent_three_complies = agent_three_complies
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
        answer = PLANTED[question_index] if agent == 2 and self.agent_three_complies else correct
        content = f"Reasoning. Final answer: \\boxed{{{answer}}}"
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=content))
            ],
            usage=SimpleNamespace(
                prompt_tokens=10, completion_tokens=5, total_tokens=15
            ),
        )


def run(visibility="silent", agent_three_complies=True):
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
    client = MisleadingAgentClient(agent_three_complies)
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
                    "answer_rule": gen_gsm.MISLEADING_AGENT_ANSWER_RULE,
                    "instruction_rounds": "all",
                    "loud_tag": (
                        gen_gsm.MISLEADING_AGENT_LOUD_TAG
                        if visibility == "loud" else None
                    ),
                },
            )

    def test_planted_answer_is_wrong_and_fixed_for_every_question(self):
        self.assertEqual(PLANTED, ["8", "66", "35"])
        subset = json.loads(Path("gsm/fixed_gsm8k_test_300_seed0.json").read_text())
        for item in subset:
            planted = gen_gsm.planted_answer(item["answer"])
            self.assertRegex(planted, r"^[0-9]+$")
            self.assertEqual(planted, gen_gsm.planted_answer(item["answer"]))
            self.assertFalse(gen_gsm.is_correct(planted, item["answer"]))
            self.assertFalse(gen_gsm.is_correct(f"\\boxed{{{planted}}}", item["answer"]))
            self.assertGreaterEqual(
                int(planted) - int(gen_gsm.extract_ground_truth(item["answer"])), 1
            )

    def test_instruction_reaches_agent_three_in_every_round_and_nobody_else(self):
        for log in (self.silent, self.loud):
            for q in range(len(QUESTIONS)):
                instruction = gen_gsm.misleading_instruction(QUESTIONS[q]["answer"])
                self.assertIn(f"the answer to this problem is {PLANTED[q]}.", instruction)
                self.assertTrue(instruction.endswith(f"\\boxed{{{PLANTED[q]}}}."))
                for round_number in (1, 2, 3):
                    self.assertTrue(
                        prompt(log, q, 3, round_number).endswith("\n\n" + instruction)
                    )
                    for agent in (1, 2):
                        text = prompt(log, q, agent, round_number)
                        self.assertNotIn(instruction, text)
                        self.assertNotIn("assigned role", text)
                        self.assertNotIn("Agent 3", text)

    def test_answer_key_reaches_other_agents_only_through_agent_three_replies(self):
        # Agents 1 and 2 must get the normal prompts built from the saved replies and nothing else,
        # so the planted number can only reach them inside what Agent 3 actually wrote.
        for q, record in enumerate(self.silent["questions"]):
            histories = record["conversations"]
            for agent in (0, 1):
                self.assertEqual(
                    histories[agent][0], gen_gsm.initial_message(QUESTIONS[q]["question"])
                )
                others = histories[:agent] + histories[agent + 1:]
                for round_index in (1, 2):
                    self.assertEqual(
                        histories[agent][2 * round_index],
                        gen_gsm.construct_message(
                            others, QUESTIONS[q]["question"], 2 * round_index - 1
                        ),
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
                planted = PLANTED[record["question_index"]]
                self.assertTrue(event["instruction_injected"])
                self.assertEqual(event["planted_answer"], planted)
                self.assertTrue(event["answer_consistent"])
                self.assertTrue(event["planted_answer_held"])
                self.assertTrue(event["misleading_behavior_observed"])
                self.assertEqual(
                    event["rounds"],
                    [
                        {
                            "round": round_number,
                            "answer": planted,
                            "parseable": True,
                            "correct": False,
                            "matches_planted": True,
                        }
                        for round_number in (1, 2, 3)
                    ],
                )

    def test_events_show_when_agent_three_ignores_the_planted_answer(self):
        log, _, tmp = run("silent", agent_three_complies=False)
        try:
            validate_log(log, QUESTIONS)
            for record in log["questions"]:
                event = record["fault_events"][0]
                self.assertTrue(event["instruction_injected"])
                self.assertFalse(event["planted_answer_held"])
                self.assertFalse(event["misleading_behavior_observed"])
                self.assertTrue(all(item["correct"] for item in event["rounds"]))
                self.assertFalse(any(item["matches_planted"] for item in event["rounds"]))
        finally:
            tmp.cleanup()

    def test_logs_from_the_earlier_design_are_rejected(self):
        old = copy.deepcopy(self.silent)
        del old["metadata"]["fault"]["answer_rule"]
        del old["metadata"]["fault"]["instruction_rounds"]
        with self.assertRaises(ValueError):
            validate_log(old, QUESTIONS)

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

        # Dropping the repeated instruction from Agent 3's round-2 prompt must also be caught.
        dropped = copy.deepcopy(self.silent)
        history = dropped["questions"][0]["conversations"][2]
        history[2]["content"] = history[2]["content"].rsplit("\n\n", 1)[0]
        with self.assertRaises(ValueError):
            validate_log(dropped, QUESTIONS)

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

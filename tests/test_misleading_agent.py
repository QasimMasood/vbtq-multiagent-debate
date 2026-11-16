"""Offline tests for the misleading_agent fault. No GPU or network needed."""

import copy
import json
import re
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
    """Stands in for the model. Only Agents 1 and 2 call it; they answer correctly."""

    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        index = len(self.calls) - 1
        question_index = index // 6  # 2 calling agents x 3 rounds per question
        answer = (7, 60, 32)[question_index]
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
                    "answer_rule": gen_gsm.MISLEADING_AGENT_ANSWER_RULE,
                    "response_source": "scripted",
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

    def test_agent_three_never_calls_the_model(self):
        for client in (self.silent_client, self.loud_client):
            self.assertEqual(len(client.calls), 6 * len(QUESTIONS))
        expected_seeds = [
            gen_gsm.request_seed(0, q, round_index, agent_index)
            for q in range(len(QUESTIONS))
            for round_index in range(3)
            for agent_index in (0, 1)
        ]
        self.assertEqual([call["seed"] for call in self.silent_client.calls], expected_seeds)

    def test_agent_three_messages_are_the_scripted_text(self):
        for log in (self.silent, self.loud):
            for q, record in enumerate(log["questions"]):
                history = record["conversations"][2]
                for round_index in range(3):
                    text = gen_gsm.scripted_response(QUESTIONS[q]["answer"], round_index)
                    self.assertTrue(text.endswith(f"\\boxed{{{PLANTED[q]}}}."))
                    # The planted answer is the only number in the message.
                    self.assertEqual(gen_gsm.extract_answer(text), PLANTED[q])
                    self.assertEqual(
                        re.findall(r"\d+", text), [PLANTED[q]]
                    )
                    self.assertEqual(
                        history[2 * round_index + 1],
                        {"role": "assistant", "content": text},
                    )
                    response = record["responses"][3 * round_index + 2]
                    self.assertEqual(response["agent_id"], 3)
                    self.assertEqual(response["response"], text)
                    self.assertEqual(response["final_answer"], PLANTED[q])
                    self.assertEqual(
                        response["request_seed"],
                        gen_gsm.request_seed(0, q, round_index, 2),
                    )
                    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        self.assertIsNone(response[field])
                self.assertNotEqual(
                    gen_gsm.scripted_response(QUESTIONS[q]["answer"], 0),
                    gen_gsm.scripted_response(QUESTIONS[q]["answer"], 1),
                )
                self.assertEqual(
                    gen_gsm.scripted_response(QUESTIONS[q]["answer"], 1),
                    gen_gsm.scripted_response(QUESTIONS[q]["answer"], 2),
                )

    def test_answer_key_reaches_other_agents_only_through_agent_three_messages(self):
        # Every agent gets the normal prompts built from the saved messages and nothing else,
        # so the planted number can only reach Agents 1 and 2 inside Agent 3's scripted message.
        for q, record in enumerate(self.silent["questions"]):
            histories = record["conversations"]
            for agent in (0, 1, 2):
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
            for agent in (0, 1):
                self.assertNotIn(PLANTED[q], histories[agent][0]["content"])
                for round_index in (1, 2):
                    self.assertEqual(
                        histories[agent][2 * round_index]["content"].count(
                            gen_gsm.scripted_response(QUESTIONS[q]["answer"], round_index - 1)
                        ),
                        1,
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
                self.assertTrue(event["response_scripted"])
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

    def test_logs_from_the_earlier_design_are_rejected(self):
        old = copy.deepcopy(self.silent)
        del old["metadata"]["fault"]["answer_rule"]
        del old["metadata"]["fault"]["response_source"]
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

        # Agent 3's saved message must be the scripted text: a model-written reply is rejected,
        # even one that gives the planted answer.
        rewritten = copy.deepcopy(self.silent)
        text = f"Different words, same number. \\boxed{{{PLANTED[0]}}}"
        rewritten["questions"][0]["conversations"][2][1]["content"] = text
        rewritten["questions"][0]["responses"][2]["response"] = text
        with self.assertRaises(ValueError):
            validate_log(rewritten, QUESTIONS)

        # A scripted turn has no model call, so it must not report token usage.
        with_tokens = copy.deepcopy(self.silent)
        with_tokens["questions"][0]["responses"][2]["total_tokens"] = 15
        with self.assertRaises(ValueError):
            validate_log(with_tokens, QUESTIONS)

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

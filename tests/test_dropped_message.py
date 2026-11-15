"""Offline tests for the dropped_message fault. No GPU or network needed."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gsm import gen_gsm
from gsm.log_schema import validate_log


QUESTIONS = [
    {"question": "Ann has 3 apples and buys 4 more. How many apples does she have?",
     "answer": "3 + 4 = 7\n#### 7"},
    {"question": "A box holds 12 pens. How many pens are in 5 boxes?",
     "answer": "12 * 5 = 60\n#### 60"},
    {"question": "Tom had 50 dollars and spent 18. How many dollars are left?",
     "answer": "50 - 18 = 32\n#### 32"},
]


class AgentSpecificClient:
    """Return distinguishable answers for each agent and round."""

    def __init__(self, same_answers=False):
        self.calls = []
        self.same_answers = same_answers
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        messages = kwargs["messages"]
        round_number = (len(messages) + 1) // 2
        agent_number = (len(self.calls) - 1) % 3 + 1
        answer = round_number if self.same_answers else agent_number * 100 + round_number
        content = f"Working it out. The answer is \\boxed{{{answer}}}"
        usage = SimpleNamespace(
            prompt_tokens=10, completion_tokens=5, total_tokens=15
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage,
        )


def run(visibility="silent", drop_round=2, stop_after=None, output=None,
        subset=None, same_answers=False):
    tmp = Path(tempfile.mkdtemp())
    subset = subset or tmp / "subset.json"
    if not subset.exists():
        subset.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    output = output or tmp / "run.json"

    metadata = gen_gsm.build_metadata(
        subset,
        temperature=0.1,
        simulated=True,
        mode="dropped_message",
        visibility=visibility,
        drop_round=drop_round,
        question_limit=len(QUESTIONS),
    )
    client = AgentSpecificClient(same_answers=same_answers)
    log = gen_gsm.run_generation(
        client, subset, output, metadata, stop_after=stop_after
    )
    return log, client, output, subset


def prompt(log, question_index, agent, round_number):
    return log["questions"][question_index]["conversations"][agent - 1][
        2 * (round_number - 1)
    ]["content"]


class DroppedMessageTests(unittest.TestCase):

    def setUp(self):
        self.clean_metadata = None
        self.clean, self.clean_client, _, _ = self._run_clean()
        self.silent, self.silent_client, _, _ = run()
        self.loud, _, _, _ = run(visibility="loud")

    def _run_clean(self):
        tmp = Path(tempfile.mkdtemp())
        subset = tmp / "subset.json"
        subset.write_text(json.dumps(QUESTIONS), encoding="utf-8")
        metadata = gen_gsm.build_metadata(
            subset,
            temperature=0.1,
            simulated=True,
            mode="clean",
            question_limit=len(QUESTIONS),
        )
        client = AgentSpecificClient()
        log = gen_gsm.run_generation(
            client, subset, tmp / "clean.json", metadata
        )
        return log, client, tmp / "clean.json", subset

    def test_metadata(self):
        metadata = self.silent["metadata"]
        self.assertEqual(
            metadata["fault"],
            {
                "type": "dropped_message",
                "visibility": "silent",
                "target_agent": 1,
                "source_agent": 2,
                "drop_round": 2,
                "loud_tag": None,
            },
        )
        self.assertEqual(metadata["variant"], "silent")
        self.assertTrue(metadata["run_id"].startswith("dropped_message_silent_"))
        self.assertEqual(self.loud["metadata"]["fault"]["loud_tag"],
                         "note: 1 message failed to arrive")

    def test_only_target_prompt_loses_source_two(self):
        for q in range(len(QUESTIONS)):
            dropped_prompt = prompt(self.silent, q, agent=1, round_number=2)
            clean_prompt = prompt(self.clean, q, agent=1, round_number=2)

            source_two_answer = self.silent["questions"][q]["conversations"][1][1]["content"]
            source_three_answer = self.silent["questions"][q]["conversations"][2][1]["content"]

            self.assertNotIn(source_two_answer, dropped_prompt)
            self.assertIn(source_three_answer, dropped_prompt)
            self.assertNotEqual(dropped_prompt, clean_prompt)

            for agent in (2, 3):
                self.assertEqual(
                    prompt(self.silent, q, agent, 2),
                    prompt(self.clean, q, agent, 2),
                )

            for agent in (1, 2, 3):
                self.assertEqual(
                    prompt(self.silent, q, agent, 3),
                    prompt(self.clean, q, agent, 3),
                )

    def test_event_records_omitted_and_delivered_answers(self):
        for record in self.silent["questions"]:
            event = record["fault_events"][0]
            histories = record["conversations"]

            self.assertEqual(event["fault_type"], "dropped_message")
            self.assertEqual(event["round"], 2)
            self.assertEqual(event["target_agent"], 1)
            self.assertEqual(event["omitted_source_agent"], 2)
            self.assertEqual(event["remaining_source_agents"], [3])
            self.assertEqual(
                event["omitted_answer"],
                gen_gsm.extract_answer(histories[1][1]["content"]),
            )
            self.assertEqual(
                event["delivered_answers"],
                [gen_gsm.extract_answer(histories[2][1]["content"])],
            )
            self.assertEqual(
                event["expected_answers"],
                [
                    gen_gsm.extract_answer(histories[1][1]["content"]),
                    gen_gsm.extract_answer(histories[2][1]["content"]),
                ],
            )
            self.assertTrue(event["content_changed"])
            self.assertTrue(event["fault_applied"])

    def test_fault_applied_is_false_when_answers_match(self):
        matching, _, _, _ = run(same_answers=True)
        for record in matching["questions"]:
            event = record["fault_events"][0]
            self.assertTrue(event["content_changed"])
            self.assertFalse(event["fault_applied"])

    def test_loud_tag_appears_once_only_on_target_prompt(self):
        tag = "(note: 1 message failed to arrive)"
        for q in range(len(QUESTIONS)):
            self.assertEqual(prompt(self.loud, q, 1, 2).count(tag), 1)
            for agent in (2, 3):
                self.assertNotIn(tag, prompt(self.loud, q, agent, 2))
            for agent in (1, 2, 3):
                self.assertNotIn(tag, prompt(self.loud, q, agent, 3))

    def test_request_seeds_match_clean(self):
        self.assertEqual(
            [call["seed"] for call in self.silent_client.calls],
            [call["seed"] for call in self.clean_client.calls],
        )

    def test_validator_accepts_and_rejects_tampering(self):
        validate_log(self.silent, QUESTIONS)
        validate_log(self.loud, QUESTIONS)
        validate_log(self.clean, QUESTIONS)

        tampered_prompt = copy.deepcopy(self.silent)
        tampered_prompt["questions"][0]["conversations"][0][2] = copy.deepcopy(
            self.clean["questions"][0]["conversations"][0][2]
        )
        with self.assertRaises(ValueError):
            validate_log(tampered_prompt, QUESTIONS)

        tampered_event = copy.deepcopy(self.silent)
        tampered_event["questions"][0]["fault_events"][0]["fault_applied"] = False
        with self.assertRaises(ValueError):
            validate_log(tampered_event, QUESTIONS)

    def test_round_three_drop_runs_and_validates(self):
        round_three, _, _, _ = run(drop_round=3)
        validate_log(round_three, QUESTIONS)

        for q, record in enumerate(round_three["questions"]):
            dropped_prompt = prompt(round_three, q, agent=1, round_number=3)
            clean_prompt = prompt(self.clean, q, agent=1, round_number=3)

            source_two_round_two = record["conversations"][1][3]["content"]
            source_three_round_two = record["conversations"][2][3]["content"]

            self.assertNotIn(source_two_round_two, dropped_prompt)
            self.assertIn(source_three_round_two, dropped_prompt)
            self.assertNotEqual(dropped_prompt, clean_prompt)

            event = record["fault_events"][0]
            self.assertEqual(event["round"], 3)
            self.assertEqual(
                event["omitted_answer"],
                gen_gsm.extract_answer(source_two_round_two),
            )
            self.assertEqual(
                event["delivered_answers"],
                [gen_gsm.extract_answer(source_three_round_two)],
            )

    def test_resume_gives_same_log(self):
        partial, _, output, subset = run(stop_after=2)
        self.assertEqual(len(partial["questions"]), 2)

        resumed, _, _, _ = run(output=output, subset=subset)
        self.assertEqual(resumed["questions"], self.silent["questions"])

    def test_bad_settings_rejected(self):
        for invalid_round in (1, True, 2.0):
            metadata = copy.deepcopy(self.silent["metadata"])
            metadata["fault"]["drop_round"] = invalid_round
            with self.subTest(drop_round=invalid_round):
                with self.assertRaises(ValueError):
                    gen_gsm.check_fault_config(metadata)

        for field, invalid_value in (
            ("target_agent", True),
            ("target_agent", 1.0),
            ("source_agent", True),
            ("source_agent", 2.0),
        ):
            metadata = copy.deepcopy(self.silent["metadata"])
            metadata["fault"][field] = invalid_value
            with self.subTest(field=field, value=invalid_value):
                with self.assertRaises(ValueError):
                    gen_gsm.check_fault_config(metadata)

        metadata = copy.deepcopy(self.silent["metadata"])
        metadata["fault"]["source_agent"] = 3
        with self.assertRaises(ValueError):
            gen_gsm.check_fault_config(metadata)

        metadata = copy.deepcopy(self.silent["metadata"])
        metadata["fault"]["loud_tag"] = "incorrect warning"
        with self.assertRaises(ValueError):
            gen_gsm.check_fault_config(metadata)


if __name__ == "__main__":
    unittest.main()

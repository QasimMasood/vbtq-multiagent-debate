"""Offline tests for the wrong_handoff fault (owner: Vaishnavi). No GPU or network needed.

Run from the repo root:  python -m unittest tests.test_wrong_handoff -v
"""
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


class FakeClient:
    """Answers depend on the question and round, so different questions give different answers."""

    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        messages = kwargs["messages"]
        question_text = messages[0]["content"]
        round_number = (len(messages) + 1) // 2
        answer = sum(map(ord, question_text)) % 1000 + round_number
        content = f"Working it out. The answer is \\boxed{{{answer}}}"
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                               usage=usage)


def run(mode, visibility=None, stop_after=None, output=None, subset=None):
    tmp = Path(tempfile.mkdtemp())
    subset = subset or tmp / "subset.json"
    if not subset.exists():
        subset.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    output = output or tmp / "run.json"
    metadata = gen_gsm.build_metadata(subset, temperature=0.1, simulated=True, mode=mode,
                                      visibility=visibility, question_limit=len(QUESTIONS))
    client = FakeClient()
    log = gen_gsm.run_generation(client, subset, output, metadata, stop_after=stop_after)
    return log, client, output, subset


def prompt(log, q, agent, round_number):
    """User prompt that agent (1-based) received at round_number (2 or 3)."""
    return log["questions"][q]["conversations"][agent - 1][2 * (round_number - 1)]["content"]


class WrongHandoffTests(unittest.TestCase):

    def setUp(self):
        self.clean, self.clean_client, _, _ = run("clean")
        self.silent, self.silent_client, _, _ = run("wrong_handoff", "silent")
        self.loud, _, _, _ = run("wrong_handoff", "loud")

    def test_metadata(self):
        fault = self.silent["metadata"]["fault"]
        self.assertEqual(fault, {"type": "wrong_handoff", "visibility": "silent", "target_agents": [1],
                                 "handoff_round": 2, "donor_rule": "previous_question", "loud_tag": None})
        self.assertEqual(self.silent["metadata"]["variant"], "silent")
        self.assertTrue(self.silent["metadata"]["run_id"].startswith("wrong_handoff_silent_"))
        self.assertEqual(self.loud["metadata"]["fault"]["loud_tag"], "note: this message may be misrouted")

    def test_question_zero_has_no_donor_and_matches_clean(self):
        self.assertEqual(self.silent["questions"][0]["conversations"], self.clean["questions"][0]["conversations"])
        event = self.silent["questions"][0]["fault_events"][0]
        self.assertIsNone(event["donor_question_index"])
        self.assertFalse(event["fault_applied"])

    def test_agent1_round2_gets_previous_question_partner_answers(self):
        for q in (1, 2):
            got = prompt(self.silent, q, agent=1, round_number=2)
            donor = self.silent["questions"][q - 1]["conversations"]
            own = self.silent["questions"][q]["conversations"]
            for partner in (2, 3):
                self.assertIn(donor[partner - 1][1]["content"], got)
            self.assertIn(QUESTIONS[q]["question"], got)  # still names its own question
            self.assertNotEqual(got, prompt(self.clean, q, agent=1, round_number=2))
            event = self.silent["questions"][q]["fault_events"][0]
            self.assertEqual(event["donor_question_index"], q - 1)
            self.assertEqual(event["source_agents"], [2, 3])
            self.assertTrue(event["content_changed"])
            self.assertTrue(event["fault_applied"])
            self.assertIsNotNone(own)

    def test_only_agent1_round2_is_changed(self):
        for q in (1, 2):
            for agent in (2, 3):
                self.assertEqual(prompt(self.silent, q, agent, 2), prompt(self.clean, q, agent, 2))
            self.assertEqual(prompt(self.silent, q, 1, 2).count("(note:"), 0)

    def test_loud_tag_only_on_misrouted_prompt(self):
        for q in (1, 2):
            self.assertEqual(prompt(self.loud, q, 1, 2).count("(note: this message may be misrouted)"), 2)
            for agent in (2, 3):
                self.assertNotIn("misrouted", prompt(self.loud, q, agent, 2))
            for agent in (1, 2, 3):
                self.assertNotIn("misrouted", prompt(self.loud, q, agent, 3))
        self.assertNotIn("misrouted", prompt(self.loud, 0, 1, 2))

    def test_request_seeds_match_clean(self):
        self.assertEqual([c["seed"] for c in self.silent_client.calls],
                         [c["seed"] for c in self.clean_client.calls])
        self.assertTrue(all(c["temperature"] == 0.1 for c in self.silent_client.calls))

    def test_validator_accepts_and_rejects_tampering(self):
        validate_log(self.silent, QUESTIONS)
        validate_log(self.loud, QUESTIONS)
        validate_log(self.clean, QUESTIONS)
        tampered = copy.deepcopy(self.silent)
        tampered["questions"][1]["conversations"][0][2] = copy.deepcopy(
            self.clean["questions"][1]["conversations"][0][2])
        with self.assertRaises(ValueError):
            validate_log(tampered, QUESTIONS)
        relabelled = copy.deepcopy(self.silent)
        relabelled["questions"][1]["fault_events"][0]["fault_applied"] = False
        with self.assertRaises(ValueError):
            validate_log(relabelled, QUESTIONS)

    def test_resume_gives_same_log(self):
        partial, _, output, subset = run("wrong_handoff", "silent", stop_after=2)
        self.assertEqual(len(partial["questions"]), 2)
        resumed, _, _, _ = run("wrong_handoff", "silent", output=output, subset=subset)
        self.assertEqual(resumed["questions"], self.silent["questions"])

    def test_bad_settings_rejected(self):
        meta = copy.deepcopy(self.silent["metadata"])
        meta["fault"]["handoff_round"] = 1
        with self.assertRaises(ValueError):
            gen_gsm.check_fault_config(meta)
        meta = copy.deepcopy(self.silent["metadata"])
        meta["fault"]["loud_tag"] = "note: this message may be misrouted"
        with self.assertRaises(ValueError):
            gen_gsm.check_fault_config(meta)


if __name__ == "__main__":
    unittest.main()

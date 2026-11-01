"""Offline tests for the stale-memory fault (no model calls).

Stale memory: in round 3, the stale agent is shown its partners' ROUND-1 answers
instead of their round-2 answers. Silent = no warning; loud = tagged as outdated.
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from gsm import gen_gsm
from gsm.analyze_gsm import analyze
from gsm.gen_gsm import LOUD_TAG, build_metadata, construct_message, run_generation
from gsm.log_schema import validate_log
from test_gsm_logging import MockClient


class RoundAnswerClient:
    """Fake model whose boxed answer encodes round and agent, so stale != fresh."""
    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        slot = kwargs["seed"] % 9                    # round_index * 3 + agent_index
        round_number, agent_number = slot // 3 + 1, slot % 3 + 1
        text = f"Round {round_number} agent {agent_number} says \\boxed{{{round_number * 10 + agent_number}}}"
        return NS(choices=[NS(message=NS(content=text))], usage=None)


def answer(history, round_number):
    """Assistant answer for a one-based round, from one agent's history."""
    return history[2 * round_number - 1]["content"]


class StaleMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.subset = self.root / "subset.json"
        self.subset.write_text(json.dumps([{"question": f"Question {i}", "answer": "#### 16"} for i in range(2)]))
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def clean_or_fault(self, client=None, name="run.json", **meta_kwargs):
        metadata = build_metadata(self.subset, simulated=True, **meta_kwargs)
        return run_generation(client or RoundAnswerClient(), self.subset, self.root / name, metadata)

    def stale(self, client=None, visibility="silent", **kwargs):
        return self.clean_or_fault(client, f"{visibility}.json", mode="stale_memory", visibility=visibility, **kwargs)

    # --- prompts -----------------------------------------------------------
    def test_clean_round3_reads_round2_and_metadata_is_unchanged(self):
        log = self.clean_or_fault()
        self.assertNotIn("fault", log["metadata"])
        self.assertEqual((log["metadata"]["mode"], log["metadata"]["variant"]), ("clean", "none"))
        sample = json.loads(Path("gsm/sample_log.json").read_text())
        self.assertEqual(set(log["metadata"]), set(sample["metadata"]))
        for q in log["questions"]:
            self.assertNotIn("fault_events", q)
            h = q["conversations"]
            self.assertEqual(h[0][4], construct_message([h[1], h[2]], q["question"], 3))

    def test_stale_agent_round3_sees_round1_answers_silently(self):
        for q in self.stale()["questions"]:
            h = q["conversations"]
            prompt = h[0][4]["content"]                 # agent 1, round-3 prompt
            for partner in (1, 2):
                self.assertIn(answer(h[partner], 1), prompt)
                self.assertNotIn(answer(h[partner], 2), prompt)
            self.assertNotIn(LOUD_TAG, prompt)
            self.assertEqual(h[0][4], construct_message([h[1], h[2]], q["question"], 1))

    def test_other_agents_and_round2_are_never_stale(self):
        for q in self.stale()["questions"]:
            h = q["conversations"]
            for a in range(3):
                others = h[:a] + h[a + 1:]
                self.assertEqual(h[a][2], construct_message(others, q["question"], 1))   # round 2
                if a != 0:
                    self.assertEqual(h[a][4], construct_message(others, q["question"], 3))  # round 3

    def test_loud_tag_only_on_stale_prompt(self):
        for q in self.stale(visibility="loud")["questions"]:
            h = q["conversations"]
            self.assertEqual(h[0][4]["content"].count(f"One agent solution ({LOUD_TAG})"), 2)
            other_prompts = [m["content"] for a in range(3) for i, m in enumerate(h[a]) if (a, i) != (0, 4)]
            self.assertFalse(any(LOUD_TAG in text for text in other_prompts))

    # --- fault labels in the log -------------------------------------------
    def test_fault_events_and_trigger_flag(self):
        log = self.stale()
        self.assertEqual(log["metadata"]["fault"]["stale_agents"], [1])
        self.assertEqual(log["metadata"]["run_id"], "stale_memory_silent_Qwen2.5-7B-Instruct_0")
        (event,) = log["questions"][0]["fault_events"]
        self.assertEqual((event["round"], event["target_agent"], event["source_agents"]), (3, 1, [2, 3]))
        self.assertEqual((event["delivered_from_round"], event["expected_from_round"]), (1, 2))
        self.assertEqual((event["stale_answers"], event["fresh_answers"]), (["12", "13"], ["22", "23"]))
        self.assertTrue(event["fault_applied"])
        # Same answers in every round: fault delivered but changes nothing votable.
        (noop,) = self.clean_or_fault(MockClient(), "noop.json", mode="stale_memory",
                                      visibility="silent")["questions"][0]["fault_events"]
        self.assertTrue(noop["content_changed"])
        self.assertFalse(noop["fault_applied"])

    def test_two_stale_agents(self):
        log = self.stale(stale_agents=(2, 1))
        self.assertEqual(log["metadata"]["variant"], "silent_2stale")
        self.assertEqual([e["target_agent"] for e in log["questions"][0]["fault_events"]], [1, 2])
        h = log["questions"][0]["conversations"]
        self.assertEqual(h[1][4], construct_message([h[0], h[2]], "Question 0", 1))
        self.assertEqual(h[2][4], construct_message([h[0], h[1]], "Question 0", 3))

    def test_seeds_match_clean_run_for_pairing(self):
        clean, stale = RoundAnswerClient(), RoundAnswerClient()
        self.clean_or_fault(clean)
        self.stale(stale)
        self.assertEqual([c["seed"] for c in clean.calls], [c["seed"] for c in stale.calls])

    def test_resume_and_analysis(self):
        metadata = build_metadata(self.subset, simulated=True, mode="stale_memory", visibility="silent")
        out = self.root / "resume.json"
        first = run_generation(RoundAnswerClient(), self.subset, out, metadata, stop_after=1)
        resumed = RoundAnswerClient()
        log = run_generation(resumed, self.subset, out, metadata)
        self.assertEqual(len(resumed.calls), 9)
        self.assertEqual(log["questions"][0], first["questions"][0])
        self.assertEqual(len(analyze(log)["rounds"]), 3)

    # --- validator catches mislabelled or edited logs ----------------------
    def test_validator_rejects_tampering(self):
        log = self.stale()
        mutations = [
            lambda d: d["questions"][0]["fault_events"][0].update(fault_applied=False),
            lambda d: d["questions"][0].pop("fault_events"),
            lambda d: d["metadata"]["fault"].update(stale_agents=[2]),
            lambda d: d["metadata"].update(variant="loud"),
        ]
        for mutation in mutations:
            bad = copy.deepcopy(log)
            mutation(bad)
            with self.assertRaises(ValueError):
                validate_log(bad)
        # A clean prompt saved under a stale label is caught by prompt rebuilding.
        bad = copy.deepcopy(log)
        h = bad["questions"][0]["conversations"]
        h[0][4] = construct_message([h[1], h[2]], "Question 0", 3)
        with self.assertRaisesRegex(ValueError, "Peer prompt"):
            validate_log(bad)
        clean = self.clean_or_fault()
        clean["questions"][0]["fault_events"] = []
        with self.assertRaisesRegex(ValueError, "fault events"):
            validate_log(clean)

    def test_bad_settings_rejected(self):
        bad = [dict(mode="stale_memory"), dict(mode="stale_memory", visibility="quiet"),
               dict(mode="stale_memory", visibility="silent", stale_agents=(0,)),
               dict(mode="stale_memory", visibility="silent", stale_agents=(1, 2, 3)),
               dict(mode="stale_memory", visibility="silent", stale_round=2),
               dict(visibility="silent"), dict(mode="dropped_message")]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_metadata(self.subset, simulated=True, **kwargs)

    def test_cli_flags(self):
        for argv in (["--mode", "clean", "--variant", "silent"], ["--mode", "stale_memory"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                gen_gsm.main(argv + ["--seed-policy-approved"])


if __name__ == "__main__":
    unittest.main()

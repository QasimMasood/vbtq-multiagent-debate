"""Offline tests for the single-agent / self-consistency baselines and collective gain.

Run from the repo root:  python -m unittest tests.test_baselines -v
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gsm import collective_gain as cg
from gsm import gen_baselines as gb
from gsm.gen_gsm import initial_message
from gsm.log_schema import question_id, request_seed

QUESTIONS = [
    {"question": "Ann has 3 apples and buys 4 more. How many apples does she have?", "answer": "3 + 4 = 7\n#### 7"},
    {"question": "A box holds 12 pens. How many pens are in 5 boxes?", "answer": "12 * 5 = 60\n#### 60"},
    {"question": "Tom had 50 dollars and spent 18. How many dollars are left?", "answer": "50 - 18 = 32\n#### 32"},
]
TRUTH = {q["question"]: q["answer"].split("#### ")[1] for q in QUESTIONS}


class FakeClient:
    """Samples 0-5 of every question are right, samples 6-8 answer 999."""

    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        truth = next(a for q, a in TRUTH.items() if q in prompt)
        answer = truth if kwargs["seed"] % 9 < 6 else "999"
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=f"Reasoning. \\boxed{{{answer}}}"))], usage=usage)


def make_baseline(run_seed=0, stop_after=None, output=None, subset=None, temperature=0.1):
    tmp = Path(tempfile.mkdtemp())
    subset = subset or tmp / "subset.json"
    if not subset.exists():
        subset.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    output = output or tmp / "baseline.json"
    meta = gb.build_metadata(subset, model="Qwen/Qwen2.5-7B-Instruct", temperature=temperature, top_p=1.0,
                             max_tokens=2048, run_seed=run_seed, question_limit=len(QUESTIONS), simulated=True)
    client = FakeClient()
    log = gb.run_baselines(client, subset, output, meta, stop_after=stop_after)
    return log, client, output, subset


def debate_log(mode, variant, run_seed, correct_flags, model="Qwen/Qwen2.5-7B-Instruct", round1=None,
               temperature=0.1):
    """Synthetic complete debate log: final-round answers right or wrong per question."""
    questions = []
    for i, (q, ok) in enumerate(zip(QUESTIONS, correct_flags)):
        truth = TRUTH[q["question"]]
        final = truth if ok else "999"
        responses = []
        for agent in (1, 2, 3):
            r1 = round1[i][agent - 1] if round1 else truth
            responses.append({"agent_id": agent, "round": 1, "final_answer": r1, "total_tokens": 20})
            responses.append({"agent_id": agent, "round": 3, "final_answer": final, "total_tokens": 40})
        questions.append({"question_id": question_id(q["question"]), "question_index": i,
                          "question": q["question"], "ground_truth": q["answer"],
                          "ground_truth_answer": truth, "responses": responses})
    return {"metadata": {"mode": mode, "variant": variant, "model": model, "run_seed": run_seed,
                         "temperature": temperature, "top_p": 1.0, "max_tokens": 2048,
                         "question_limit": len(QUESTIONS), "simulated": False,
                         "run_id": f"{mode}_{variant}_x_{run_seed}"},
            "questions": questions}


class BaselineGenerationTests(unittest.TestCase):

    def setUp(self):
        self.log, self.client, self.output, self.subset = make_baseline()

    def test_nine_samples_with_debate_seed_slots(self):
        for q, record in enumerate(self.log["questions"]):
            self.assertEqual(len(record["responses"]), 9)
            self.assertEqual([r["request_seed"] for r in record["responses"]],
                             [request_seed(0, q, k // 3, k % 3) for k in range(9)])
        self.assertEqual(len(self.client.calls), 27)
        self.assertTrue(all(c["temperature"] == 0.1 for c in self.client.calls))

    def test_prompt_is_debate_round1_prompt(self):
        for call in self.client.calls:
            self.assertEqual(len(call["messages"]), 1)
        record = self.log["questions"][0]
        self.assertEqual(record["prompt"], initial_message(record["question"])["content"])

    def test_validator_catches_edits(self):
        gb.validate_baseline_log(self.log, QUESTIONS)
        for edit in ("answer", "seed"):
            bad = copy.deepcopy(self.log)
            if edit == "answer":
                bad["questions"][1]["responses"][4]["final_answer"] = "123"
            else:
                bad["questions"][1]["responses"][4]["request_seed"] += 1
            with self.assertRaises(ValueError):
                gb.validate_baseline_log(bad, QUESTIONS)

    def test_resume_matches_one_shot(self):
        partial, _, output, subset = make_baseline(stop_after=2)
        self.assertEqual(len(partial["questions"]), 2)
        resumed, client, _, _ = make_baseline(output=output, subset=subset)
        self.assertEqual(len(client.calls), 9)  # only the missing question was asked
        self.assertEqual(resumed["questions"], self.log["questions"])

    def test_resume_refuses_changed_settings(self):
        _, _, output, subset = make_baseline(stop_after=1)
        with self.assertRaises(ValueError):
            make_baseline(output=output, subset=subset, temperature=0.7)


class ScoringTests(unittest.TestCase):

    def test_plurality_and_ties(self):
        self.assertEqual(cg.plurality([1, 2, 2, None]), (2, False))
        self.assertEqual(cg.plurality([3, 1, 1, 3]), (3, True))  # tie: first-appearing tied answer
        self.assertEqual(cg.plurality([None, None]), (None, False))

    def test_mcnemar(self):
        self.assertEqual(cg.mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(cg.mcnemar_p(5, 0), 2 / 32)
        self.assertEqual(cg.mcnemar_p(3, 3), 1.0)

    def test_collective_gain_numbers(self):
        baseline, _, _, _ = make_baseline()
        # Fake baseline: sample 0 right, 6 of 9 right -> single 100%, SC 100%, single mean 66.7%.
        tmp = Path(tempfile.mkdtemp())
        (tmp / "base.json").write_text(json.dumps(baseline), encoding="utf-8")
        (tmp / "clean.json").write_text(json.dumps(debate_log("clean", "none", 0, [True, True, True])))
        (tmp / "fault.json").write_text(json.dumps(debate_log("wrong_handoff", "silent", 0, [True, False, True])))
        (tmp / "other_seed.json").write_text(json.dumps(debate_log("clean", "none", 1, [True, True, True])))
        base_rows, per_run, summary = cg.run([tmp / "base.json"],
                                             [tmp / "clean.json", tmp / "fault.json", tmp / "other_seed.json"],
                                             tmp / "out", include_incomplete=True)
        self.assertAlmostEqual(base_rows[0]["single_agent_acc"], 1.0)
        self.assertAlmostEqual(base_rows[0]["single_agent_mean_of_9_acc"], 6 / 9)
        self.assertAlmostEqual(base_rows[0]["self_consistency_acc"], 1.0)
        self.assertAlmostEqual(base_rows[0]["round1_agreement_with_clean"], 1.0)
        by_mode = {r["mode"]: r for r in per_run}
        self.assertEqual(len(per_run), 2)  # seed-1 log has no seed-1 baseline: skipped
        self.assertAlmostEqual(by_mode["clean"]["gain_vs_sc"], 0.0)
        self.assertAlmostEqual(by_mode["wrong_handoff"]["gain_vs_sc"], -1 / 3)
        self.assertEqual(by_mode["wrong_handoff"]["sc_only_right"], 1)
        self.assertEqual(by_mode["wrong_handoff"]["debate_only_right_vs_sc"], 0)
        self.assertEqual(summary[0]["mode"], "clean")  # clean listed first
        for name in ("baselines.csv", "per_run.csv", "summary.csv", "summary.md"):
            self.assertTrue((tmp / "out" / name).exists())

    def test_skips_debate_with_other_temperature(self):
        baseline, _, _, _ = make_baseline()  # temperature 0.1
        tmp = Path(tempfile.mkdtemp())
        (tmp / "base.json").write_text(json.dumps(baseline), encoding="utf-8")
        (tmp / "clean_t07.json").write_text(json.dumps(debate_log("clean", "none", 0, [True] * 3, temperature=0.7)))
        base_rows, per_run, _ = cg.run([tmp / "base.json"], [tmp / "clean_t07.json"], tmp / "out",
                                       include_incomplete=True)
        self.assertEqual(per_run, [])  # not paired with the t0.1 baseline
        self.assertIsNone(base_rows[0]["round1_agreement_with_clean"])

    def test_refuses_mixed_baseline_settings(self):
        tmp = Path(tempfile.mkdtemp())
        low, _, _, _ = make_baseline(temperature=0.1)
        high, _, _, _ = make_baseline(temperature=0.7)
        (tmp / "low.json").write_text(json.dumps(low), encoding="utf-8")
        (tmp / "high.json").write_text(json.dumps(high), encoding="utf-8")
        with self.assertRaises(ValueError):
            cg.run([tmp / "low.json", tmp / "high.json"], [], tmp / "out", include_incomplete=True)

    def test_other_debate_sizes_grouped_apart_without_sc_gain(self):
        baseline, _, _, _ = make_baseline()
        tmp = Path(tempfile.mkdtemp())
        (tmp / "base.json").write_text(json.dumps(baseline), encoding="utf-8")
        five = debate_log("clean", "none", 0, [True, False, True],
                          round1=[["1", "1", "1"], ["1", "1", "1"], ["1", "1", "1"]])
        five["metadata"].update(agents=5, rounds=3)
        (tmp / "clean_a5r3.json").write_text(json.dumps(five))  # listed first on purpose
        (tmp / "clean.json").write_text(json.dumps(debate_log("clean", "none", 0, [True, True, True])))
        base_rows, per_run, summary = cg.run([tmp / "base.json"], [tmp / "clean_a5r3.json", tmp / "clean.json"],
                                             tmp / "out", include_incomplete=True)
        self.assertAlmostEqual(base_rows[0]["round1_agreement_with_clean"], 1.0)  # used the 3x3 clean
        by_size = {(r["agents"], r["rounds"]): r for r in per_run}
        self.assertAlmostEqual(by_size[(5, 3)]["gain_vs_single"], -1 / 3)
        self.assertIsNone(by_size[(5, 3)]["gain_vs_sc"])
        self.assertIsNone(by_size[(5, 3)]["self_consistency_acc"])
        self.assertAlmostEqual(by_size[(3, 3)]["gain_vs_sc"], 0.0)
        self.assertEqual([(e["agents"], e["rounds"]) for e in summary], [(3, 3), (5, 3)])
        self.assertIsNone(summary[1]["gain_vs_sc_mean"])
        self.assertIn("clean (5x3)", (tmp / "out" / "summary.md").read_text())

    def test_round1_agreement_detects_mismatch(self):
        baseline, _, _, _ = make_baseline()
        clean = debate_log("clean", "none", 0, [True] * 3,
                           round1=[["7", "7", "1"], ["60", "60", "60"], ["32", "32", "32"]])
        self.assertAlmostEqual(cg.round1_agreement(baseline, clean), 8 / 9)


if __name__ == "__main__":
    unittest.main()

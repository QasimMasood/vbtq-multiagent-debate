"""Agents and rounds as settings (default 3 and 3).

Proves the extension changes nothing at 3x3:
- the general seed rule gives the approved 3x3 seeds for every slot;
- logs written by main before this change (tests/fixtures/legacy_3x3_logs.json) still validate;
- regenerating those logs with this code gives the same records and metadata (code hashes aside).
Then checks 5-agent clean and misleading runs, and the guards for the other modes.

Run from the repo root:  python -m unittest tests.test_agents_rounds -v
"""
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from gsm import gen_gsm, tool_drift
from gsm.log_schema import (GENERAL_SEED_RULE, SEED_RULE, request_seed, run_name, seed_rule,
                            validate_log)

ROOT = Path(__file__).resolve().parents[1]
SUBSET_300 = ROOT / "gsm" / "fixed_gsm8k_test_300_seed0.json"
FIXTURE = Path(__file__).with_name("fixtures") / "legacy_3x3_logs.json"
MAIN_GEN_GSM = "b1147c69"  # gen_gsm.py fingerprint on main (52cd4c5) when the fixture was made


class SeedClient:
    """Reply depends only on the request seed (same client that built the fixture)."""

    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(copy.deepcopy(kw))
        seed = kw["seed"]
        text = f"Work for seed {seed}. \\boxed{{{10 + (seed % 4) * 3}}}"
        usage = NS(prompt_tokens=100 + seed % 7, completion_tokens=20, total_tokens=120 + seed % 7)
        return NS(choices=[NS(message=NS(content=text))], usage=usage)


def old_rule(run_seed, q, r, a):
    """The approved 3x3 rule, written out independently of the code under test."""
    return run_seed * 1_000_000 + q * 9 + r * 3 + a


class SeedRuleTests(unittest.TestCase):

    def test_general_rule_equals_approved_rule_at_3x3(self):
        for run_seed in (0, 1, 2):
            for q in range(300):
                for r in range(3):
                    for a in range(3):
                        expected = old_rule(run_seed, q, r, a)
                        self.assertEqual(request_seed(run_seed, q, r, a), expected)
                        self.assertEqual(request_seed(run_seed, q, r, a, 3, 3), expected)
        self.assertEqual(seed_rule(), SEED_RULE)
        self.assertEqual(seed_rule(3, 3), "run_seed * 1_000_000 + question_index * 9 + round_index * 3 + agent_index")
        self.assertEqual(seed_rule(5, 3), GENERAL_SEED_RULE)

    def test_general_rule_values_unique_and_inside_run_seed_block(self):
        self.assertEqual(request_seed(1, 7, 2, 4, agents=5, rounds=3), 1_000_000 + 7 * 15 + 2 * 5 + 4)
        for agents, rounds in ((5, 3), (3, 4), (10, 10)):
            sets = []
            for run_seed in (0, 1, 2):
                values = [request_seed(run_seed, q, r, a, agents, rounds)
                          for q in range(300) for r in range(rounds) for a in range(agents)]
                self.assertEqual(values, list(range(run_seed * 1_000_000,
                                                    run_seed * 1_000_000 + 300 * agents * rounds)))
                sets.append(set(values))
            self.assertFalse(sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])

    def test_rejects_out_of_range_slots_and_shapes(self):
        bad = [dict(round_index=0, agent_index=5, agents=5, rounds=3),
               dict(round_index=3, agent_index=0, agents=5, rounds=3),
               dict(round_index=0, agent_index=0, agents=1, rounds=3),
               dict(round_index=0, agent_index=0, agents=11, rounds=3),
               dict(round_index=0, agent_index=0, agents=3, rounds=1),
               dict(round_index=0, agent_index=0, agents=True, rounds=3)]
        for kwargs in bad:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                request_seed(0, 0, **kwargs)

    def test_run_name_unchanged_at_3x3_and_tagged_otherwise(self):
        model = "meta-llama/Llama-3.1-8B-Instruct"
        self.assertEqual(run_name("clean", "none", model, 0), "clean_none_Llama-3.1-8B-Instruct_0")
        self.assertEqual(run_name("clean", "none", model, 0, 3, 3), "clean_none_Llama-3.1-8B-Instruct_0")
        self.assertEqual(run_name("misleading_agent", "silent", model, 2, 5, 3),
                         "misleading_agent_silent_Llama-3.1-8B-Instruct_a5r3_2")
        self.assertEqual(run_name("stale_memory", "silent", model, 1, 3, 4),
                         "stale_memory_silent_Llama-3.1-8B-Instruct_a3r4_1")


class LegacyLogTests(unittest.TestCase):
    """Logs written by main before this change must validate and regenerate identically."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.subset = json.loads(SUBSET_300.read_text(encoding="utf-8"))

    def test_fixture_was_written_by_main(self):
        self.assertTrue(self.fixture["gen_gsm_sha256"].startswith(MAIN_GEN_GSM))
        current = hashlib.sha256((ROOT / "gsm" / "gen_gsm.py").read_bytes()).hexdigest()
        self.assertNotEqual(self.fixture["gen_gsm_sha256"], current)
        modes = {(log["metadata"]["mode"], log["metadata"]["variant"]) for log in self.fixture["logs"].values()}
        self.assertEqual({mode for mode, _ in modes}, set(gen_gsm.IMPLEMENTED_MODES))

    def test_every_legacy_log_still_validates(self):
        for name, log in self.fixture["logs"].items():
            with self.subTest(run=name):
                meta = log["metadata"]
                self.assertEqual((meta["agents"], meta["rounds"], meta["seed_rule"]), (3, 3, SEED_RULE))
                validate_log(log, self.subset)
                for q in log["questions"]:
                    for position, response in enumerate(q["responses"]):
                        r, a = divmod(position, 3)
                        self.assertEqual(response["request_seed"],
                                         old_rule(meta["run_seed"], q["question_index"], r, a))
                for q, trace in zip(log["questions"], self.fixture["tool_traces"].get(name, [])):
                    tool_drift.validate_trace(meta, q, trace)

    def test_regenerating_legacy_logs_gives_identical_records(self):
        cfg = json.loads((ROOT / "gsm" / "tool_drift_approved.json").read_text())
        for name, old in self.fixture["logs"].items():
            with self.subTest(run=name), tempfile.TemporaryDirectory() as tmp:
                old_meta = old["metadata"]
                fault = old_meta.get("fault", {})
                meta = gen_gsm.build_metadata(
                    SUBSET_300, model=old_meta["model"], temperature=old_meta["temperature"],
                    top_p=old_meta["top_p"], max_tokens=old_meta["max_tokens"], run_seed=old_meta["run_seed"],
                    simulated=True, mode=old_meta["mode"],
                    visibility=None if old_meta["mode"] == "clean" else fault.get("visibility", old_meta["variant"]),
                    stale_agents=tuple(fault.get("stale_agents", (1,))), question_limit=300,
                    tool_config=cfg if old_meta["mode"] == "tool_drift" else None)
                self.assertEqual({k: v for k, v in meta.items() if k != "code_sha256"},
                                 {k: v for k, v in old_meta.items() if k != "code_sha256"})
                path = Path(tmp) / (meta["run_id"] + ".json")
                n = len(old["questions"])
                if old_meta["mode"] == "tool_drift":
                    with tool_drift.mock_client() as client:
                        new = gen_gsm.run_generation(client, SUBSET_300, path, meta, stop_after=n)
                else:
                    new = gen_gsm.run_generation(SeedClient(), SUBSET_300, path, meta, stop_after=n)
                self.assertEqual(new["questions"], old["questions"])


class FiveAgentTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.subset = json.loads(SUBSET_300.read_text(encoding="utf-8"))[:2]
        self.subset_path = self.root / "subset.json"
        self.subset_path.write_text(json.dumps(self.subset))

    def run_log(self, mode="clean", variant=None, agents=5, rounds=3, run_seed=0, **extra):
        meta = gen_gsm.build_metadata(self.subset_path, agents=agents, rounds=rounds, run_seed=run_seed,
                                      simulated=True, mode=mode, visibility=variant,
                                      question_limit=len(self.subset), **extra)
        client = SeedClient()
        log = gen_gsm.run_generation(client, self.subset_path, self.root / (meta["run_id"] + ".json"), meta)
        validate_log(log, self.subset)
        return log, client

    def test_clean_five_agents(self):
        log, client = self.run_log(run_seed=1)
        meta = log["metadata"]
        self.assertEqual((meta["agents"], meta["rounds"], meta["seed_rule"]), (5, 3, GENERAL_SEED_RULE))
        self.assertEqual(meta["run_id"], "clean_none_Qwen2.5-7B-Instruct_a5r3_1")
        self.assertEqual(len(client.calls), 2 * 15)
        self.assertEqual([c["seed"] for c in client.calls], list(range(1_000_000, 1_000_030)))
        for q in log["questions"]:
            self.assertEqual(len(q["responses"]), 15)
            self.assertEqual([(r["round"], r["agent_id"]) for r in q["responses"]],
                             [(r, a) for r in (1, 2, 3) for a in (1, 2, 3, 4, 5)])
            self.assertEqual([len(h) for h in q["conversations"]], [6] * 5)
            for history in q["conversations"]:
                self.assertEqual(history[2]["content"].count("One agent solution"), 4)

    def test_misleading_five_agents_silent_and_loud(self):
        tag = f"({gen_gsm.MISLEADING_AGENT_LOUD_TAG})"
        for variant in ("silent", "loud"):
            with self.subTest(variant=variant):
                log, client = self.run_log("misleading_agent", variant)
                self.assertEqual(log["metadata"]["run_id"], f"misleading_agent_{variant}_Qwen2.5-7B-Instruct_a5r3_0")
                self.assertEqual(len(client.calls), 2 * 12)  # Agent 3 never calls the model
                self.assertNotIn(2, {c["seed"] % 5 for c in client.calls})
                for q in log["questions"]:
                    histories = q["conversations"]
                    for r in range(3):
                        self.assertEqual(histories[2][2 * r + 1]["content"],
                                         gen_gsm.scripted_response(q["ground_truth"], r))
                    for agent in range(5):
                        for r in (1, 2):
                            expected = 4 if variant == "loud" and agent != 2 else 0
                            self.assertEqual(histories[agent][2 * r]["content"].count(tag), expected)
                    event = q["fault_events"][0]
                    self.assertEqual(event["target_agent"], 3)
                    self.assertTrue(event["planted_answer_held"])

    def test_other_fault_modes_at_five_agents(self):
        stale, _ = self.run_log("stale_memory", "silent", stale_agents=(1,))
        self.assertEqual(stale["questions"][0]["fault_events"][0]["source_agents"], [2, 3, 4, 5])
        handoff, _ = self.run_log("wrong_handoff", "loud")
        self.assertEqual(handoff["questions"][1]["fault_events"][0]["source_agents"], [2, 3, 4, 5])
        dropped, _ = self.run_log("dropped_message", "silent")
        event = dropped["questions"][0]["fault_events"][0]
        self.assertEqual(event["remaining_source_agents"], [3, 4, 5])
        prompt = dropped["questions"][0]["conversations"][0][2]["content"]
        self.assertEqual(prompt.count("One agent solution"), 3)
        four_rounds, client = self.run_log(agents=3, rounds=4)
        self.assertEqual(four_rounds["metadata"]["run_id"], "clean_none_Qwen2.5-7B-Instruct_a3r4_0")
        self.assertEqual(len(client.calls), 2 * 12)

    def test_validator_rejects_shape_mismatches(self):
        log, _ = self.run_log()
        mutations = [lambda m: m.update(agents=3),
                     lambda m: m.update(rounds=4),
                     lambda m: m.update(seed_rule=SEED_RULE),
                     lambda m: m.update(run_id="clean_none_Qwen2.5-7B-Instruct_0")]
        for mutate in mutations:
            changed = copy.deepcopy(log)
            mutate(changed["metadata"])
            with self.assertRaises(ValueError):
                validate_log(changed, self.subset)
        legacy = copy.deepcopy(next(iter(json.loads(FIXTURE.read_text())["logs"].values())))
        legacy["metadata"]["seed_rule"] = GENERAL_SEED_RULE  # 3x3 logs keep the original text
        with self.assertRaises(ValueError):
            validate_log(legacy)

    def test_guards(self):
        cfg = json.loads((ROOT / "gsm" / "tool_drift_approved.json").read_text())
        with self.assertRaisesRegex(ValueError, "tool_drift"):
            gen_gsm.build_metadata(SUBSET_300, agents=5, mode="tool_drift", visibility="silent",
                                   temperature=0.1, question_limit=300, simulated=True, tool_config=cfg)
        for mode in ("misleading_agent", "dropped_message"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                gen_gsm.build_metadata(self.subset_path, agents=2, mode=mode, visibility="silent",
                                       question_limit=2, simulated=True)
        for agents, rounds in ((1, 3), (11, 3), (3, 1)):
            with self.assertRaises(ValueError):
                gen_gsm.build_metadata(self.subset_path, agents=agents, rounds=rounds, question_limit=2)

    def test_cli_has_agents_and_rounds_flags(self):
        result = subprocess.run([sys.executable, "-m", "gsm.gen_gsm", "--help"], cwd=ROOT,
                                capture_output=True, text=True, check=True)
        self.assertIn("--agents", result.stdout)
        self.assertIn("--rounds", result.stdout)


if __name__ == "__main__":
    unittest.main()

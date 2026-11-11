"""Offline matrix and scientific admission checks. Every generated response here is synthetic."""
import copy
import json
import tempfile
import unittest
from contextlib import nullcontext
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.nov15 import run as exp
from gsm import gen_gsm
from gsm.log_schema import request_seed
from test_gsm_logging import MockClient


class NovemberPlan(unittest.TestCase):
    def test_exact_cartesian_product_and_paired_slots(self):
        rows = list(exp.cells())
        modes = ("clean", "stale_memory", "dropped_message", "misleading_agent", "wrong_handoff", "tool_drift")
        self.assertCountEqual([(c["mode"], c["seed"]) for c in rows], product(modes, range(3)))
        ids = [exp.question_id(q["question"]) for q in exp.dataset()]
        self.assertEqual((len(ids), len(set(ids))), (300, 300))
        slots = set()
        for c in rows:
            for i, r, a in product(range(300), range(3), range(3)):
                paired = c["seed"] * 1_000_000 + i * 9 + 3 * r + a
                self.assertEqual(request_seed(c["seed"], i, r, a), paired)
                slots.add((c["mode"], ids[i], paired))
        self.assertEqual(len(slots), 48600)
        self.assertEqual(sum(c["command"] is not None for c in rows), 9)

    def test_blocked_rows_never_open_client(self):
        with patch.object(gen_gsm, "create_client") as client:
            for mode in ("dropped_message", "misleading_agent", "tool_drift"):
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "unavailable"):
                    exp.run(SimpleNamespace(mode=mode, seed=0))
                with self.assertRaisesRegex(ValueError, "unimplemented"):
                    gen_gsm.build_metadata(exp.DATA, mode=mode, visibility="silent")
            client.assert_not_called()

    def test_supported_cells_reach_model_boundary_in_order(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            for c in exp.cells():
                if not c["command"]:
                    continue
                meta = exp.expected_metadata(c["mode"], c["seed"])
                client = MockClient()
                log = gen_gsm.run_generation(client, exp.DATA, Path(temp) / meta["run_id"],
                                             dict(meta, simulated=True), stop_after=2)
                self.assertEqual([call["seed"] for call in client.calls],
                                 [1_000_000 * c["seed"] + i for i in range(18)])
                for call in client.calls:
                    self.assertEqual((call["model"], call["temperature"], call["top_p"],
                                      call["max_tokens"], call["n"]),
                                     (exp.PLAN["model"], 0.1, 1.0, 2048, 1))
                self.assertEqual([q["question"] for q in log["questions"]],
                                 [q["question"] for q in exp.dataset()[:2]])
                if c["mode"] == "wrong_handoff":
                    self.assertEqual([q["fault_events"][0]["donor_question_index"] for q in log["questions"]],
                                     [None, 0])
                if c["mode"] == "stale_memory":
                    self.assertEqual(log["questions"][0]["fault_events"][0]["delivered_from_round"], 1)
                with self.assertRaises(ValueError):
                    exp.validate_cell(log, c["mode"], c["seed"])

    def test_full_synthetic_log_and_corruptions(self):
        meta = exp.expected_metadata("clean", 0)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            # Exercise all 2700 slots. Skip repeated quadratic checkpoint I/O in this in-memory fixture.
            with patch.object(gen_gsm, "atomic_json"), patch.object(gen_gsm, "validate_log"):
                log = gen_gsm.run_generation(MockClient(), exp.DATA, Path(temp) / "mock.json",
                                             dict(meta, simulated=True))
        with self.assertRaisesRegex(ValueError, "metadata"):
            exp.validate_cell(log, "clean", 0)
        log["metadata"] = meta
        with self.assertRaisesRegex(ValueError, "Mock fixture"):
            exp.validate_cell(log, "clean", 0)
        for key, value in (("model", "Qwen"), ("temperature", 0.7), ("seed_status", "pending_team_confirmation")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "metadata"):
                exp.validate_cell(dict(log, metadata=dict(meta, **{key: value})), "clean", 0)
        with self.assertRaisesRegex(ValueError, "Partial"):
            exp.validate_cell(dict(log, questions=log["questions"][:-1]), "clean", 0)
        with self.assertRaises(ValueError):
            exp.validate_cell(dict(log, questions=[log["questions"][0]] * 300), "clean", 0)
        for mode, seed in (("stale_memory", 0), ("clean", 1)):
            with self.assertRaisesRegex(ValueError, "metadata"):
                exp.validate_cell(log, mode, seed)
        q = copy.deepcopy(log["questions"][0])
        for field in ("request_seed", "response"):
            corrupt = copy.deepcopy(q)
            corrupt["responses"][0][field] = 99
            with self.assertRaises(ValueError):
                exp.validate_cell(dict(log, questions=[corrupt] + log["questions"][1:]), "clean", 0)

    def test_archive_fails_closed_before_metrics(self):
        with tempfile.TemporaryDirectory() as root, patch.object(exp, "summarize_log") as metrics:
            with self.assertRaisesRegex(ValueError, "blocked"):
                exp.final_metrics(Path(root))
            metrics.assert_not_called()
            name = exp.expected_metadata("clean", 0)["run_id"]
            folder = Path(root, "full", name)
            folder.mkdir(parents=True)
            (folder / (name + ".json")).write_text("{}")
            with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
                exp.read_cell(Path(root), "clean", 0)
            record = {"run_id": name, "validation_status": "validated", "log_sha256": "0" * 64}
            (folder / "receipt.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "receipt"):
                exp.read_cell(Path(root), "clean", 0)

    def test_smoke_wrapper_writes_diagnostic_receipt_and_prevents_reuse(self):
        # Exercise the real command path with an injected local transport. All files are temporary.
        endpoint = "https://fixture.invalid/v1"
        cfg = dict.fromkeys(exp.SERVER_FIELDS, "test-only")
        cfg.update(model=exp.PLAN["model"], model_revision=exp.PLAN["revision"],
                   tokenizer_revision=exp.PLAN["revision"], chat_template_sha256=exp.PLAN["chat_template_sha256"],
                   vllm="0.21.0", dtype="bfloat16", generation_config="vllm", max_model_len=32768,
                   tensor_parallel_size=1, gpu_count=1, gpu_memory_gib=40, image_digest="sha256:" + "1" * 64,
                   endpoint_sha256=exp.digest(endpoint.encode()))
        client = MockClient()
        client.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=exp.PLAN["model"])]))
        def create(**kw):
            result = client.create(**kw)
            result.model, result.id = kw["model"], f"fixture-{kw['seed']}"
            return result
        client.chat.completions.create = create
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            server = root / "server.json"
            server.write_text(json.dumps(cfg))
            args = SimpleNamespace(root=root, server=server, mode="clean", seed=0, smoke=True)
            with patch.object(exp, "check_revision"), patch.dict(exp.os.environ, VLLM_BASE_URL=endpoint), \
                    patch.object(gen_gsm, "create_client", return_value=nullcontext(client)) as factory:
                exp.run(args)
                with self.assertRaises(FileExistsError):
                    exp.run(args)
            factory.assert_called_once()
            receipt = json.loads(next(root.glob("smoke/*/receipt.json")).read_bytes())
            self.assertEqual(receipt["validation_status"], "smoke only")
            self.assertEqual(len(receipt["request_ids"]), 9)
            self.assertFalse((root / "full").exists())

    def test_completion_must_match_model_and_have_a_unique_server_id(self):
        response = SimpleNamespace(id="fixture-id", model=exp.PLAN["model"])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))
        ids = {}
        create = exp.audited_client(client, ids).chat.completions.create
        create(model=exp.PLAN["model"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            create(model=exp.PLAN["model"])
        response.model = "another-model"
        with self.assertRaisesRegex(ValueError, "model"):
            create(model=exp.PLAN["model"])
        self.assertEqual(list(ids), ["fixture-id"])

    def test_wrong_model_revision_rejected(self):
        with self.assertRaisesRegex(ValueError, "Server settings"):
            exp.check_server({"model_revision": "main"})

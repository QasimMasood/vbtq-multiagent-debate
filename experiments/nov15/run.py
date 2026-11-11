"""Plan, run and validate the November 15 cells. Only the run subcommand uses a client."""
import argparse
import hashlib
import json
import os
import re
import platform
import shlex
import subprocess
from importlib.metadata import distributions
from pathlib import Path
from types import SimpleNamespace

from gsm import gen_gsm
from gsm.log_schema import question_id, run_name, validate_log
from gsm.metrics import summarize_log

ROOT = Path(__file__).resolve().parents[2]
PLAN = json.loads(Path(__file__).with_name("manifest.json").read_text())
DATA = ROOT / PLAN["dataset"]
CONDITIONS = {row["mode"]: row for row in PLAN["conditions"]}
MODULE = "experiments.nov15.run"
SERVER_FIELDS = ("deployment_id", "image_digest", "gpu", "gpu_count", "gpu_memory_gib", "endpoint_sha256",
                 "cuda", "driver", "torch", "transformers", "server_python", "startup_evidence")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dataset():
    raw = DATA.read_bytes()
    require(digest(raw) == PLAN["dataset_sha256"], "Fixed dataset checksum mismatch")
    rows = json.loads(raw)
    ids = [question_id(row["question"]) for row in rows]
    require(len(rows) == len(set(ids)) == 300, "Expected 300 distinct questions")
    require(digest(("\n".join(ids) + "\n").encode()) == PLAN["ordered_question_ids_sha256"],
            "Fixed question order mismatch")
    return rows


def cells():
    for row in PLAN["conditions"]:
        for seed in PLAN["seeds"]:
            mode = row["mode"]
            command = None
            if row["accepted_commit"]:
                command = shlex.join(["python", "-m", MODULE, "run", mode, str(seed),
                                      "--server", "runs/nov15-server.json"])
            yield dict(row, seed=seed, command=command, validation_status="unrun")


def expected_metadata(mode, seed):
    row = CONDITIONS[mode]
    require(row["accepted_commit"] and mode in gen_gsm.IMPLEMENTED_MODES
            and mode in ("clean", "stale_memory", "wrong_handoff"),
            f"{mode}: approved merged implementation unavailable")
    require(seed in PLAN["seeds"] and type(seed) is int, "Unexpected run seed")
    return gen_gsm.build_metadata(DATA, model=PLAN["model"], run_seed=seed, mode=mode,
                                  visibility=None if mode == "clean" else "silent",
                                  question_limit=300, temperature=PLAN["temperature"],
                                  top_p=PLAN["top_p"], max_tokens=PLAN["max_tokens"])


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_revision(mode, commit):
    base = CONDITIONS[mode]["accepted_commit"]
    require(base is not None, "Unmerged condition")
    # Match the implementation both at the recorded run commit and in the validator checkout.
    for revision in (commit, "HEAD"):
        subprocess.run(["git", "merge-base", "--is-ancestor", base, revision], cwd=ROOT, check=True)
        subprocess.run(["git", "diff", "--quiet", base, revision, "--", "gsm"], cwd=ROOT, check=True)
    require(not git("status", "--porcelain", "--", "gsm", "experiments/nov15"),
            "Commit or isolate local changes before using the experiment gate")


def check_server(server):
    expected = dict(model=PLAN["model"], model_revision=PLAN["revision"],
                    tokenizer_revision=PLAN["revision"], chat_template_sha256=PLAN["chat_template_sha256"],
                    vllm="0.21.0", dtype="bfloat16", generation_config="vllm",
                    max_model_len=32768, tensor_parallel_size=1)
    require(all(server.get(k) == v for k, v in expected.items()), "Server settings differ from plan")
    require(set(server) == set(expected) | set(SERVER_FIELDS), "Missing or extra server evidence fields")
    for key in SERVER_FIELDS:
        require(isinstance(server[key], (int, str)) and str(server[key]).strip()
                and str(server[key]).lower() not in ("unknown", "pending", "todo")
                and "<" not in str(server[key]), f"Missing observed {key}")
    require(re.fullmatch(r"[0-9a-f]{64}", server["endpoint_sha256"]) and
            re.fullmatch(r"sha256:[0-9a-f]{64}", server["image_digest"]), "Invalid deployment digests")
    require(type(server["gpu_count"]) is int and server["gpu_count"] == 1 and type(server["gpu_memory_gib"]) is int
            and server["gpu_memory_gib"] > 0, "Record actual GPU resources")


def validate_cell(log, mode, seed):
    expected = expected_metadata(mode, seed)
    require(log["metadata"] == expected, "Run metadata differs from the real planned cell")
    require(len(log["questions"]) == 300, "Partial or oversized run")
    validate_log(log, dataset())  # checks every request seed, prompt, response slot, event and label
    for q in log["questions"]:
        for r in q["responses"]:
            require(not r["response"].lstrip().lower().startswith(("mock only", "simulated reasoning ")),
                    "Mock fixture response")


def audited_client(client, request_ids):
    def create(**request):
        response = client.chat.completions.create(**request)
        require(response.model == request["model"], "Completion model mismatch")
        require(isinstance(response.id, str) and response.id.strip() and response.id not in request_ids,
                "Missing or duplicate completion ID")
        request_ids[response.id] = None  # insertion order matches question/round/agent
        return response
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def run(args):
    meta = expected_metadata(args.mode, args.seed)  # fail before touching files or opening a client
    dataset()
    sha = git("rev-parse", "HEAD")
    check_revision(args.mode, sha)
    server = json.loads(args.server.read_bytes())
    check_server(server)
    require(server["endpoint_sha256"] == digest(os.getenv("VLLM_BASE_URL", "").rstrip("/").encode()),
            "Endpoint differs from the observed deployment")
    target = args.root / ("smoke" if args.smoke else "full") / meta["run_id"]
    client_info = dict(python=platform.python_version(), packages={d.metadata["Name"]: d.version
                       for d in distributions()})
    record = dict(run_id=meta["run_id"], git_commit=sha, accepted_commit=CONDITIONS[args.mode]["accepted_commit"],
                  server=server, client=client_info, ordered_question_ids_sha256=PLAN["ordered_question_ids_sha256"],
                  expected_activation=CONDITIONS[args.mode]["activation"], validation_status="pending")
    # Exclusive directory prevents reuse of a partial checkpoint from another deployment or attempt.
    target.mkdir(parents=True, exist_ok=False)
    receipt = target / "receipt.json"
    gen_gsm.atomic_json(receipt, record)
    path = target / (meta["run_id"] + ".json")
    request_ids = {}
    with gen_gsm.create_client() as client:
        require(PLAN["model"] in {m.id for m in client.models.list().data},
                "Endpoint does not advertise the planned model")
        log = gen_gsm.run_generation(audited_client(client, request_ids), DATA, path, meta,
                                     stop_after=1 if args.smoke else None)
    if args.smoke:
        validate_log(log, dataset())
        status = "smoke only"
    else:
        validate_cell(log, args.mode, args.seed)
        status = "validated"
    gen_gsm.atomic_json(receipt, dict(record, log_sha256=digest(path.read_bytes()),
                                          request_ids=list(request_ids), validation_status=status))


def read_cell(root, mode, seed):
    meta = expected_metadata(mode, seed)
    folder = root / "full" / meta["run_id"]
    require({p.name for p in folder.glob("*.json")} == {"receipt.json", meta["run_id"] + ".json"},
            "Missing or duplicate JSON in cell directory")
    receipt = json.loads((folder / "receipt.json").read_bytes())
    raw = (folder / (meta["run_id"] + ".json")).read_bytes()
    require(receipt["run_id"] == meta["run_id"] and receipt["validation_status"] == "validated"
            and receipt["log_sha256"] == digest(raw), "Incomplete or mismatched receipt")
    require(receipt["accepted_commit"] == CONDITIONS[mode]["accepted_commit"]
            and receipt["ordered_question_ids_sha256"] == PLAN["ordered_question_ids_sha256"]
            and receipt["expected_activation"] == CONDITIONS[mode]["activation"], "Provenance mismatch")
    require(len(receipt["git_commit"]) == 40 and all(c in "0123456789abcdef" for c in receipt["git_commit"]),
            "Missing exact run commit")
    require(receipt["client"].get("python") and receipt["client"].get("packages", {}).get("openai"),
            "Missing client versions")
    ids = receipt["request_ids"]
    require(isinstance(ids, list) and all(isinstance(i, str) and i.strip() for i in ids)
            and len(ids) == len(set(ids)) == 2700, "Invalid scored request IDs")
    check_revision(mode, receipt["git_commit"])
    check_server(receipt["server"])
    log = json.loads(raw)
    validate_cell(log, mode, seed)
    return receipt, log


def final_metrics(root):
    planned = list(cells())
    require(all(c["accepted_commit"] for c in planned), "Final matrix blocked by missing implementations")
    names = {run_name(c["mode"], c["variant"], PLAN["model"], c["seed"]) for c in planned}
    require(len(names) == len(planned) == 18 and {p.name for p in (root / "full").iterdir()} == names,
            "Expected exactly the 18 unique run directories")
    summaries, paired_environment = [], None
    seen_ids = set()
    for c in planned:
        receipt, log = read_cell(root, c["mode"], c["seed"])
        require(seen_ids.isdisjoint(receipt["request_ids"]), "Request IDs reused between cells")
        seen_ids.update(receipt["request_ids"])
        # Deployment identity may change between cells while the effective configuration stays fixed.
        server_config = {k: v for k, v in receipt["server"].items()
                         if k not in ("deployment_id", "startup_evidence", "endpoint_sha256")}
        environment = (server_config, receipt["client"], receipt["git_commit"])
        if paired_environment is None:
            paired_environment = environment
        require(environment == paired_environment, "Mixed run environments or commits")
        summaries.append(summarize_log(log))
    return summaries  # nothing is emitted unless every cell passes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("plan")
    for action in ("run", "validate", "final-metrics"):
        sub = subs.add_parser(action)
        sub.add_argument("--root", type=Path, default=Path("runs/nov15"))
        if action != "final-metrics":
            sub.add_argument("mode", choices=CONDITIONS)
            sub.add_argument("seed", type=int, choices=PLAN["seeds"])
        if action == "run":
            sub.add_argument("--server", type=Path, required=True)
            sub.add_argument("--smoke", action="store_true", help="One question, separate diagnostic directory")
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    elif args.action == "plan":
        dataset()
        print(json.dumps({**PLAN, "runs": list(cells())}, indent=2))
    elif args.action == "validate":
        receipt, _ = read_cell(args.root, args.mode, args.seed)
        print(json.dumps(receipt, indent=2))
    else:
        print(json.dumps(final_metrics(args.root), indent=2, default=str))


if __name__ == "__main__":
    main()

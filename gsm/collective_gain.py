"""Collective gain for every failure mode (owner: Vaishnavi).

Collective gain = debate accuracy - single-agent accuracy, and debate accuracy - 9-sample
self-consistency accuracy (same number of model calls as 3 agents x 3 rounds).

Debates of another size (e.g. 5 agents x 3 rounds) get gain vs single agent only: 9 samples are
not the same budget as their calls, so their self-consistency columns are left blank. Rows are
grouped by agents and rounds as well as mode and variant. Logs without agents/rounds count as 3x3.

Each debate log is paired, question by question, with the baseline log that has the same model
and run seed. Every answer is parsed with gsm/metrics.py, so debates and baselines are scored
identically (debate = strict majority of final-round answers, exactly as metrics.py does).

Usage (repo root):
    python -m gsm.collective_gain --baselines runs/self_consistency_k9_*.json \
        --debates runs/clean_*.json runs/stale_memory_*.json runs/wrong_handoff_*.json \
        --out runs/collective_gain
Writes baselines.csv, per_run.csv, summary.csv and summary.md to --out.
"""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

try:
    from . import metrics
    from .gen_baselines import SAMPLES, SINGLE_AGENT_SAMPLE, validate_baseline_log
except ImportError:
    import metrics
    from gen_baselines import SAMPLES, SINGLE_AGENT_SAMPLE, validate_baseline_log


SAMPLING = ("temperature", "top_p", "max_tokens")


def pair_key(meta):
    """A debate is compared only with a baseline of the same model, seed and sampling settings."""
    return (meta.get("model"), meta.get("run_seed")) + tuple(meta.get(k) for k in SAMPLING)


def shape(meta):
    """(agents, rounds) of a debate log; older synthetic logs without the fields are 3x3."""
    return meta.get("agents", 3), meta.get("rounds", 3)


def _expected(record):
    return metrics.extract_ground_truth(metrics.get_ground_truth(record))


def _parsed(item):
    answer = item.get("final_answer")
    return metrics.extract_agent_answer(answer if answer is not None else item.get("response"))


def plurality(parsed):
    """Most common parsed answer; ties go to the tied answer that appears first. None if no votes."""
    counts = Counter(a for a in parsed if a is not None)
    if not counts:
        return None, False
    top = max(counts.values())
    tied = [a for a in counts if counts[a] == top]
    winner = next(a for a in parsed if a in tied)
    return winner, len(tied) > 1


def score_baseline(log):
    """Per-question correctness for single agent, mean-of-9 single agent, and self-consistency."""
    rows = {}
    for record in log["questions"]:
        expected = _expected(record)
        if expected is None:
            continue  # metrics.py also excludes unparseable ground truths
        parsed = [_parsed(item) for item in record["responses"]]
        sc_answer, tie = plurality(parsed)
        strict = metrics.majority_answer([item.get("final_answer") if item.get("final_answer") is not None
                                          else item.get("response") for item in record["responses"]])
        rows[record["question_id"]] = {
            "single": parsed[SINGLE_AGENT_SAMPLE] == expected,
            "single_mean": sum(a == expected for a in parsed) / len(parsed),
            "sc": sc_answer is not None and sc_answer == expected,
            "sc_strict": strict is not None and strict == expected,
            "sc_tie": tie,
            "distinct": len({a for a in parsed if a is not None}),
            "parsed": parsed,
            "tokens_all": sum(item.get("total_tokens") or 0 for item in record["responses"]),
            "tokens_single": record["responses"][SINGLE_AGENT_SAMPLE].get("total_tokens") or 0,
        }
    return rows


def score_debate(log):
    """Per-question debate correctness, computed exactly as metrics.summarize_log does."""
    rows = {}
    records, _ = metrics.normalize_log(log)
    for record in records:
        expected = _expected(record)
        if expected is None:
            continue
        voted = metrics.majority_answer(metrics.get_agent_answers(record))
        rows[record["question_id"]] = {
            "debate": voted is not None and voted == expected,
            "tokens": sum(r.get("total_tokens") or 0 for r in record.get("responses", [])
                          if isinstance(r, dict)),
        }
    return rows


def mcnemar_p(b, c):
    """Exact two-sided McNemar test on discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def round1_agreement(baseline_log, clean_log):
    """Share of samples 0-2 whose parsed answer equals the clean debate's round-1 answer for the
    same seed slot. Close to 1.0 means vLLM sampling is reproducible across runs."""
    clean = {r["question_id"]: r for r in clean_log["questions"]}
    same = total = 0
    for record in baseline_log["questions"]:
        other = clean.get(record["question_id"])
        if other is None:
            continue
        round1 = {r["agent_id"]: r for r in other["responses"] if r.get("round") == 1}
        for k in range(3):
            if k + 1 in round1:
                total += 1
                same += _parsed(record["responses"][k]) == _parsed(round1[k + 1])
    return same / total if total else None


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt(x, pct=True):
    if x is None:
        return ""
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def run(baseline_paths, debate_paths, out_dir, include_incomplete=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    debates = {}
    for path in debate_paths:
        log = _load(path)
        meta = log.get("metadata", {})
        if meta.get("mode") == "self_consistency":
            continue
        summary = metrics.summarize_log(log)
        if not summary["reportable_real_run"] and not include_incomplete:
            print(f"Skipping {Path(path).name}: not a complete real run.", file=sys.stderr)
            continue
        debates[Path(path).name] = log

    baselines = {}
    baseline_rows = []
    for path in baseline_paths:
        log = _load(path)
        validate_baseline_log(log, require_complete=not include_incomplete)
        meta = log["metadata"]
        key = pair_key(meta)
        if key in baselines:
            raise ValueError(f"Two baseline logs for model {key[0]}, seed {key[1]}, same sampling settings.")
        scored = score_baseline(log)
        baselines[key] = (log, scored)
        n = len(scored)
        # Samples 0-2 share seeds with round 1 of a 3x3 debate only.
        clean = next((d for d in debates.values() if d["metadata"].get("mode") == "clean"
                      and pair_key(d["metadata"]) == key and shape(d["metadata"]) == (3, 3)), None)
        baseline_rows.append({
            "model": key[0], "run_seed": key[1], "temperature": meta["temperature"], "questions": n,
            "single_agent_acc": sum(r["single"] for r in scored.values()) / n,
            "single_agent_mean_of_9_acc": sum(r["single_mean"] for r in scored.values()) / n,
            "self_consistency_acc": sum(r["sc"] for r in scored.values()) / n,
            "self_consistency_strict_majority_acc": sum(r["sc_strict"] for r in scored.values()) / n,
            "sc_tied_questions": sum(r["sc_tie"] for r in scored.values()),
            "mean_distinct_answers_of_9": sum(r["distinct"] for r in scored.values()) / n,
            "tokens_per_question_single": sum(r["tokens_single"] for r in scored.values()) / n,
            "tokens_per_question_sc": sum(r["tokens_all"] for r in scored.values()) / n,
            "round1_agreement_with_clean": round1_agreement(log, clean) if clean else None,
        })

    if len({key[2:] for key in baselines}) > 1:
        raise ValueError("Baselines use different sampling settings. Run collective_gain once per setting.")

    per_run = []
    for name, log in sorted(debates.items()):
        meta = log["metadata"]
        key = pair_key(meta)
        if key not in baselines:
            print(f"Skipping {name}: no baseline with the same model, seed and sampling settings "
                  f"(model {key[0]}, seed {key[1]}, temperature {key[2]}).", file=sys.stderr)
            continue
        _, base = baselines[key]
        deb = score_debate(log)
        if set(deb) != set(base):
            print(f"Skipping {name}: its questions do not match the baseline's.", file=sys.stderr)
            continue
        ids = sorted(deb)
        n = len(ids)
        agents, rounds = shape(meta)
        same_budget = agents * rounds == SAMPLES  # self-consistency is matched to 3x3 debates only
        debate_acc = sum(deb[q]["debate"] for q in ids) / n
        single_acc = sum(base[q]["single"] for q in ids) / n
        sc_acc = sum(base[q]["sc"] for q in ids) / n if same_budget else None
        b_single = sum(deb[q]["debate"] and not base[q]["single"] for q in ids)
        c_single = sum(base[q]["single"] and not deb[q]["debate"] for q in ids)
        b_sc = sum(deb[q]["debate"] and not base[q]["sc"] for q in ids) if same_budget else None
        c_sc = sum(base[q]["sc"] and not deb[q]["debate"] for q in ids) if same_budget else None
        per_run.append({
            "file": name, "model": key[0], "mode": meta.get("mode"), "variant": meta.get("variant"),
            "run_seed": key[1], "temperature": key[2], "questions": n,
            "debate_acc": debate_acc, "single_agent_acc": single_acc, "self_consistency_acc": sc_acc,
            "gain_vs_single": debate_acc - single_acc,
            "gain_vs_sc": debate_acc - sc_acc if same_budget else None,
            "debate_only_right_vs_single": b_single, "single_only_right": c_single,
            "mcnemar_p_vs_single": mcnemar_p(b_single, c_single),
            "debate_only_right_vs_sc": b_sc, "sc_only_right": c_sc,
            "mcnemar_p_vs_sc": mcnemar_p(b_sc, c_sc) if same_budget else None,
            "tokens_per_question_debate": sum(deb[q]["tokens"] for q in ids) / n,
            "agents": agents, "rounds": rounds,
        })

    groups = {}
    for row in per_run:
        groups.setdefault((row["model"], row["agents"], row["rounds"], row["mode"], row["variant"]), []).append(row)
    summary = []
    for (model, agents, rounds, mode, variant), rows in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][1:3], kv[0][3] != "clean", kv[0][3], str(kv[0][4]))):
        def mean_sd(field):
            values = [r[field] for r in rows]
            if any(v is None for v in values):
                return None, None
            return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None)
        entry = {"model": model, "mode": mode, "variant": variant,
                 "seeds": ",".join(str(r["run_seed"]) for r in sorted(rows, key=lambda r: r["run_seed"]))}
        for field in ("debate_acc", "single_agent_acc", "self_consistency_acc", "gain_vs_single", "gain_vs_sc",
                      "tokens_per_question_debate"):
            entry[field + "_mean"], entry[field + "_sd"] = mean_sd(field)
        for field in ("debate_only_right_vs_single", "single_only_right", "debate_only_right_vs_sc", "sc_only_right"):
            values = [r[field] for r in rows]
            entry[field + "_total"] = None if any(v is None for v in values) else sum(values)
        entry["agents"], entry["rounds"] = agents, rounds
        summary.append(entry)

    for filename, rows in (("baselines.csv", baseline_rows), ("per_run.csv", per_run), ("summary.csv", summary)):
        if rows:
            with (out / filename).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    lines = ["# Collective gain", "",
             "Accuracy in %, mean ± SD over seeds. Gain = debate − baseline, in percentage points.",
             "Debate = strict majority of final-round answers (metrics.py). Single agent = sample 0.",
             "Self-consistency = plurality vote over 9 samples (same 9 calls as the debate).", ""]
    if any((row["agents"], row["rounds"]) != (3, 3) for row in per_run):
        lines[-1:-1] = ["Rows marked like (5x3) are other debate sizes: SC columns are n/a there "
                        "because 9 samples are not the same budget."]
    if baseline_rows:
        lines += ["## Baselines", "",
                  "| Model | Seed | Single agent | Single (mean of 9) | Self-consistency | Distinct answers / 9 | SC ties | Round-1 match with clean |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in sorted(baseline_rows, key=lambda r: (r["model"], r["run_seed"])):
            lines.append(f"| {r['model'].rsplit('/', 1)[-1]} | {r['run_seed']} | {_fmt(r['single_agent_acc'])} | "
                         f"{_fmt(r['single_agent_mean_of_9_acc'])} | {_fmt(r['self_consistency_acc'])} | "
                         f"{r['mean_distinct_answers_of_9']:.2f} | {r['sc_tied_questions']} | "
                         f"{_fmt(r['round1_agreement_with_clean'])} |")
        lines.append("")
    if summary:
        def pm(entry, field, signed=False):
            mean, sd = entry[field + "_mean"], entry[field + "_sd"]
            if mean is None:
                return "n/a"
            text = f"{100 * mean:+.1f}" if signed else f"{100 * mean:.1f}"
            return text + (f" ± {100 * sd:.1f}" if sd is not None else "")
        lines += ["## Collective gain by condition", "",
                  "| Model | Mode | Variant | Seeds | Debate | Single | SC | Gain vs single | Gain vs SC | Debate-only / SC-only right |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for e in summary:
            mode = e["mode"] if (e["agents"], e["rounds"]) == (3, 3) else f"{e['mode']} ({e['agents']}x{e['rounds']})"
            counts = ("n/a" if e["debate_only_right_vs_sc_total"] is None
                      else f"{e['debate_only_right_vs_sc_total']} / {e['sc_only_right_total']}")
            lines.append(f"| {e['model'].rsplit('/', 1)[-1]} | {mode} | {e['variant']} | {e['seeds']} | "
                         f"{pm(e, 'debate_acc')} | {pm(e, 'single_agent_acc')} | {pm(e, 'self_consistency_acc')} | "
                         f"{pm(e, 'gain_vs_single', True)} | {pm(e, 'gain_vs_sc', True)} | {counts} |")
        lines += ["", "Per-seed exact McNemar p-values are in per_run.csv."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return baseline_rows, per_run, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Collective gain: debate vs single agent and self-consistency.")
    parser.add_argument("--baselines", nargs="+", required=True, help="self_consistency_k9_*.json logs")
    parser.add_argument("--debates", nargs="+", required=True, help="Debate logs (any failure mode, incl. clean)")
    parser.add_argument("--out", default="runs/collective_gain")
    parser.add_argument("--include-incomplete", action="store_true", help="For smoke tests only.")
    args = parser.parse_args(argv)
    run(args.baselines, args.debates, args.out, include_incomplete=args.include_incomplete)


if __name__ == "__main__":
    main()

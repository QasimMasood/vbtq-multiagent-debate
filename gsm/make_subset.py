"""Build the fixed 300-question GSM8K subset: the pilot's 100 first (unchanged), then 200 more.

Run from the repository root:  python gsm/make_subset.py
"""
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
PILOT_FILE = HERE / "fixed_gsm8k_test_100_seed0.json"
PILOT_SHA256 = "fc4db6b54d814dcf25e47b8a64c77f1f2a41f8327bbe4ccc140e3fa95287451f"
OUT_FILE = HERE / "fixed_gsm8k_test_300_seed0.json"
SELECTION_SEED = 0   # same value the log validator requires for subset_selection_seed
EXTRA = 200


def main():
    from datasets import load_dataset  # downloads GSM8K from Hugging Face on first use

    pilot_bytes = PILOT_FILE.read_bytes()
    if hashlib.sha256(pilot_bytes).hexdigest() != PILOT_SHA256:
        raise SystemExit("The 100-question pilot file has changed; refusing to build from it.")
    pilot = json.loads(pilot_bytes)

    test = [{"question": row["question"], "answer": row["answer"]}
            for row in load_dataset("openai/gsm8k", "main", split="test")]
    by_question = {row["question"]: row for row in test}
    if len(test) != 1319 or len(by_question) != len(test):
        raise SystemExit(f"Unexpected GSM8K test split: {len(test)} rows, {len(by_question)} unique questions.")
    for item in pilot:
        if by_question.get(item["question"]) != item:
            raise SystemExit("A pilot question is missing from, or differs from, the GSM8K test split.")

    pilot_questions = {item["question"] for item in pilot}
    remaining = [row for row in test if row["question"] not in pilot_questions]
    extra = random.Random(SELECTION_SEED).sample(remaining, EXTRA)

    subset = pilot + extra
    assert len(subset) == 300 and len({item["question"] for item in subset}) == 300
    assert subset[:100] == pilot

    text = json.dumps(subset, indent=2)  # same formatting as the 100-question file
    with OUT_FILE.open("x", encoding="utf-8") as stream:  # "x" refuses to overwrite an existing file
        stream.write(text)
    digest = hashlib.sha256(OUT_FILE.read_bytes()).hexdigest()
    print(f"Wrote {OUT_FILE.name}: {len(subset)} questions")
    print(f"First 100 identical to the pilot file: {subset[:100] == pilot}")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
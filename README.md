# Communication Failures in LLM Multi-Agent Debate

This repository contains the experiment code for a study of how communication failures affect multi-agent debate between language models. We inject one controlled failure at a time into a debate on GSM8K math problems, compare each run against a matched clean run, and track every agent's answer across rounds to see whether an error stays contained or spreads through the team.

The project was carried out through the Algoverse AI Research program in Fall 2026.

## Overview

Three instances of the same model debate each question for three rounds, following the multi-agent debate setup and prompts of Du et al. (2023). In every round, each agent reads the other agents' latest answers and may revise its own. The team's answer is a strict majority of the final-round answers, and a question with no majority is scored as incorrect.

All runs use a fixed set of 300 GSM8K test questions and deterministic per-request seeds. Because a faulted run and its clean control see the same questions with the same seeds, every comparison is paired question by question. Five-agent debates and single-agent and self-consistency baselines (matched to the debate's number of model calls) are also supported.

## Failure modes

| Failure | Where it is injected | What changes |
|---|---|---|
| `stale_memory` | Round 3, agent 1 | Receives its partners' round-1 answers instead of their round-2 answers |
| `dropped_message` | Round 2, agent 1 | Never receives agent 2's message |
| `wrong_handoff` | Round 2, agent 1 | Receives its partners' answers to the previous question |
| `misleading_agent` | Every round, agent 3 | Agent 3 is scripted rather than a model call and asserts the same wrong answer each round (the true answer plus about 10%) |
| `tool_drift` | Rounds 2 and 3, all agents | The shared calculator tool changes: its reply format changes (silent), or it is renamed so calls to the old name fail (loud) |

Each failure has a silent and a loud variant. In the loud variant of the message-level failures, the affected messages carry a short warning such as "note: this message may be outdated" or "note: one agent may be unreliable", which lets us test whether warnings help agents recover.

## Results

All results use 300 questions and 3 seeds per condition at temperature 0.1. Changes are in accuracy points relative to the matched clean run, using the silent variants (Llama was run with silent variants only). Tool drift is compared with a clean run that has the calculator.

| Condition | Qwen2.5-7B-Instruct | Llama-3.1-8B-Instruct |
|---|---|---|
| Clean accuracy | 92.7% | 87.9% |
| Stale memory | +0.2 | -0.7 |
| Dropped message | +0.2 | -0.2 |
| Wrong handoff | +0.3 | +0.1 |
| Misleading agent | -1.4 | -24.9 |
| Misleading agent, 5 agents | +0.2 | -3.3 |
| Tool drift | +0.4 | -0.7 |

Main findings:

- The misleading agent was the only failure with a clear effect on either model, and the effect on Llama was large. Its own vote accounts for about 1.8 of the 24.9 points lost. The rest comes from honest agents adopting its answer or falling into repetitive replies that run to the token limit.
- Increasing the team from three to five agents reduced Llama's loss from 24.9 to 3.3 points.
- Loud warnings did not produce a measurable improvement for any failure.
- Stale, dropped and misrouted messages rarely changed what the agents saw, because agents usually agree by round 2 and the affected message tends to carry the same answer.
- Adding the calculator lowered Llama's clean accuracy by 11 points before any drift was introduced.
- On Qwen, clean debate (92.7%) did not outperform a majority vote over 9 independent samples with the same number of model calls (93.0%).

These results come from our own experiments and have not been peer reviewed.

## Getting started

### Requirements

- Python 3.12
- An OpenAI-compatible endpoint serving the model. We used vLLM hosted on Modal; the serving script is not part of this repository.

### Installation

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `VLLM_BASE_URL`, `VLLM_MODEL` and `VLLM_API_KEY` in `.env`. The default sampling settings in `.env.example` (temperature 0.1, top-p 1.0, 2,048 max tokens) match the reported results.

### Tests

The test suite runs offline and does not require a model endpoint.

```bash
python -m unittest discover -s tests -v
```

### Running an experiment

The scripts read their configuration from environment variables, so load `.env` first. The `--seed-policy-approved` flag confirms use of the study's request-seed formula and is required for every non-mock run.

```bash
set -a; source .env; set +a

# Smoke test: one clean question
GSM_RUN_SEED=0 GSM_OUTPUT_PATH=runs/clean_none_Qwen2.5-7B-Instruct_0.json \
  python -m gsm.gen_gsm --seed-policy-approved --subset 300 --stop-after 1

# Full run with the misleading agent, seed 0
GSM_RUN_SEED=0 GSM_OUTPUT_PATH=runs/misleading_agent_silent_Qwen2.5-7B-Instruct_0.json \
  python -m gsm.gen_gsm --seed-policy-approved --subset 300 --mode misleading_agent --variant silent

# Team accuracy for that run
python -m gsm.eval_gsm runs/misleading_agent_silent_Qwen2.5-7B-Instruct_0.json
```

Notes:

- The file name in `GSM_OUTPUT_PATH` must match the run ID (mode, variant, model and seed), which the log validator checks.
- Interrupted runs resume from the last completed question.
- Use `--agents 5` for a five-agent debate. Tool drift supports three agents only.
- Baselines are run with `gsm/run_baselines.sh` and described in `gsm/BASELINES.md`.
- `gsm/LOG_SCHEMA.md` documents the log format and how each failure is recorded. Stale memory and wrong handoff are described further in `gsm/STALE_MEMORY.md` and `gsm/WRONG_HANDOFF.md`, and the calculator design in `docs/TOOL_DRIFT_SPEC.md`.

## Repository structure

```
gsm/     Debate runner (gen_gsm.py), failure injection, calculator tool,
         scoring and analysis, baselines, and the fixed question sets
tests/   Offline unit tests
docs/    Runbook and design notes
src/     Earlier client helpers, not used by the main experiments
```

## Authors

Qasim Masood, Vaishnavi Bollapalli, Thet Htoo Zaw and Bedanta Kashyap

## Acknowledgments

We thank our mentor, Farhan Ishmam, and the Algoverse AI Research program.

## References

- Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., and Mordatch, I. (2023). Improving Factuality and Reasoning in Language Models through Multiagent Debate.
- Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems.
- Wang, X., et al. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models.

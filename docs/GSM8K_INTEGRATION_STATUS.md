# GSM8K pilot integration: code review guide

Review branch: `codex/gsm8k-pilot-integration`.
Base: `schema-v1-handoff` at `4b69fb0cf178fc5fd01e9d0623f8e1aa8f95a83f`.
The overnight work already used this base, so there were no merge conflicts.
Neither `main` nor `schema-v1-handoff` is changed by this review branch.

## Changed files and behavior

| File | Review focus |
| --- | --- |
| `gsm/gen_gsm.py` | `--stop-after` smoke control; exclusive output lock; unique temporary files, flush/fsync and atomic replacement; fixed dataset checksum; endpoint validation; explicit 600-second timeout and zero SDK retries; seed-approval attestation. |
| `gsm/log_schema.py` | Metadata types/ranges/hashes; contiguous question order; exact initial and prior-round peer prompts; malformed-log rejection; shared diagnostic and complete-pilot checks. |
| `gsm/eval_gsm.py` | Reject empty checkpoints; label diagnostic results; `--require-complete` validates the full non-simulated fixed pilot. Scoring is unchanged. |
| `gsm/analyze_gsm.py` | Same reporting guards; source digest/provenance; exclusive output creation and optional new `--output` path. |
| `gsm/sample_log.json` | Only the three source hashes changed; all simulated responses and remaining metadata are preserved. |
| `tests/test_gsm_logging.py` | The existing two-question mock declares its actual subset length for stronger validation. |
| `tests/test_gsm_pilot.py` | Twenty new offline regression and SDK transport tests. |
| `docs/GSM8K_PILOT_RUNBOOK.md` | Portable setup, endpoint, smoke, full pilot, evaluation, analysis, provenance and resume commands. |
| `.gitignore`, `.gitattributes` | Exclude local credentials, generated outputs, experiment results and OS metadata; treat PDFs as binary. |
| `docs/GSM8K_INTEGRATION_STATUS.md` | This audit, test evidence summary and independent-review checklist. |

## Verification

Fresh pre-publication tests:

- **Python 3.12.16 / OpenAI 3.41.0 / httpx2 2.16.0:** 35 tests in 2.047 seconds;
  **35 passed, zero failures, errors or skips**.
- **Python 3.14.6 without the SDK:** 35 tests in 0.824 seconds; 33 passed,
  two SDK tests skipped, zero failures or errors.
- The earlier integration check also passed all 35 tests with the pinned SDK;
  `pip check` found no broken requirements.
- Whitespace and preservation checks pass. Generated test logs stay local.

Run from the repository root with the pinned environment active:

```bash
python -m pip check
python -B -m unittest discover -s tests -v
git diff --check schema-v1-handoff...HEAD
```

The complete suite uses in-memory HTTP transport through the real SDK for 100
fixed questions and 900 mocked responses. It checks all nine response slots,
exact request/history prefixes, prior-round peer visibility, seeds, token usage
(including absent/partial/zero values), evaluation and analysis, smoke-to-full
resume, completed-run no-op, corruption and incompatible configuration rejection.
Recovery coverage includes all 18 interruption positions of a two-question run,
KeyboardInterrupt, SIGKILL, writer contention, stale temporary files and failed
checkpoint replacement. No real inference or accuracy result is asserted.

## Research protocol preservation

Schema 1.0.0, configuration 1.1.0, the proposed seed mapping and
`pending_team_confirmation` status are unchanged. Request sampling remains
3 agents x 3 rounds, temperature 0.7, top_p 1.0, max_tokens 2048, n=1.

The fixed dataset, manual `gsm/LOG_SCHEMA.md`, existing verification report,
requirements and generic `src` helpers are byte-for-byte unchanged from the
handoff. Initial and peer prompts match exactly for all 100 questions. Extraction,
accuracy and reachable majority-voting logic match the handoff AST. Only
unreachable historical voting statements were removed. Intentional documentation
deletions remain absent.

Dataset SHA-256:
`fc4db6b54d814dcf25e47b8a64c77f1f2a41f8327bbe4ccc140e3fa95287451f`

Manual schema-document SHA-256:
`35319cd1d0ca8006c1fa518360be80c4272a637a22f30e2f4cb0e6b4b0890270`

## Publication cleanup

The initial local integration snapshot included personal filesystem paths,
generated verification logs, and a PDF handoff. Original artifacts and documents
are preserved locally and on a local-only backup branch. They are excluded from
the publishable commit. The unpublished commit was rewritten so removed content
is not retained in this branch's outgoing history.

Review documentation now uses portable commands. A tracked-file and outgoing
history audit checks credential patterns, private keys, authenticated URLs,
personal filesystem paths and unexpected artifacts, supplemented by manual
review of the code and configuration. Only environment-variable credential reads
and explicit `EMPTY`/`MOCK` examples are intentional. Pattern scanning cannot
prove that every possible secret format is absent.

## Remaining prerequisites and review questions

Team approval of the request-seed formula remains required before real inference.
The CLI flag attests prior approval; it does not supply or record that approval.
Confirm the actual vLLM generation settings and model/tokenizer/runtime provenance
before an authorized smoke test. Server defaults may add parameters absent from
the current log schema. Retained top_p/max_tokens defaults still need team review
if they have not already been approved.

Reviewers should verify question-boundary resume semantics, lock behavior,
complete-pilot reporting and legacy-log compatibility. Schema 1.0.0 saves only
complete questions: abandoned partial responses and their usage are not retained.
Missing usage stays null; recorded counts are not a complete billing ledger.
Finish reasons and server settings require external provenance. Local macOS/Linux
filesystem semantics are intended; distributed storage has not been validated.

Review relative to the handoff branch, rather than including its earlier changes:

```bash
git log --oneline schema-v1-handoff..HEAD
git diff --stat schema-v1-handoff...HEAD
git diff schema-v1-handoff...HEAD -- gsm tests docs
```

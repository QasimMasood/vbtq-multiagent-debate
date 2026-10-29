# Schema v1 handoff verification

Verified October 29, 2026, for private branch `schema-v1-handoff` in
`thet2z/vbtq-multiagent-debate`. Schema: 1.0.0; configuration: 1.1.0.

## Actual checks

- Initial `python3 -m unittest discover -s tests -v`: 15 tests run,
  14 passed, 1 error (`KeyError: 'array'` in the documentation-type checker).
  The checker was updated to accept both `array` and `array of ...` labels.
  The user's revised `LOG_SCHEMA.md` was not edited.
- Final same command: **15 passed, 0 failures, 0 errors, 0 skipped**.
- `git diff --check`: passed with no whitespace errors.
- Sample fields/types match all four documentation tables. The sample validates
  against the fixed dataset and current source hashes, with one question, all
  nine ordered agent/round responses, full texts/ground truth, extracted answers,
  correct request seeds, and null token counts. It remains explicitly simulated.
- Tests cover API usage capture (including absent/partial usage and zero counts),
  stable IDs, non-overlapping seeds for run seeds 0/1/2, condition-independent seed
  mapping, unchanged scoring, checkpoint/resume, incompatible/corrupt records,
  canonical filenames, and one-file resume without a metadata sidecar.
- Evaluation and analysis CLI tests pass for both current and earlier
  question-keyed logs. No real API call, GPU experiment, or dataset download ran.

## Documentation and file review

The revised schema accurately describes normal clean-pilot output, its settings,
seed formula, extraction/voting rules, filename convention, and checkpoint flow.
Each run is one JSON containing configuration under `metadata` and responses under
`questions`; default name: `clean_none_Qwen2.5-7B-Instruct_0.json`.

`LOG_SCHEMA.md` was preserved byte-for-byte, SHA-256:
`35319cd1d0ca8006c1fa518360be80c4272a637a22f30e2f4cb0e6b4b0890270`.
The intentionally removed `BEDANTA_HANDOFF.md` and `PROTOCOL_REVIEW.md` remain
absent; neither was tracked in the original commit, so no deletion entry is needed.
The fixed dataset remains tracked and unchanged, SHA-256:
`fc4db6b54d814dcf25e47b8a64c77f1f2a41f8327bbe4ccc140e3fa95287451f`.

Only the schema document, simulated sample, generation/evaluation/analysis scripts,
`log_schema.py`, logging tests, and this report are included in the handoff commit.
OS metadata, backups, caches, virtual environments, credentials and experimental
outputs are excluded. The simulated sample is the intentional fixture exception.
Existing untracked `.DS_Store` files are left locally and excluded from staging.

## Remaining limitations

- This is a clean, 100-question, three-agent/three-round pilot contract. Fault
  annotations, final 300-question data, tool comparisons and independent baselines
  remain future work; recovery/spread cannot be derived faithfully from clean logs.
- The shared format and proposed non-overlapping request-seed mapping still need
  team confirmation before experiments. `pending_team_confirmation` is metadata,
  not an inference lock. No team approval is implied by this commit/push.
- Missing token usage means unknown cost, not zero. Retained-response costs omit
  failed/abandoned requests and are not a complete billing ledger.
- Question IDs use exact question-text hashes, not unavailable original GSM8K
  indices. Pairing requires identical subset ordering and shared settings.
- Validation checks operational consistency, not every possible malformed JSON
  shape. The generator uses OpenAI SDK message objects (including null content);
  arbitrary objects lacking the SDK's `content` attribute are not supported.
  Saved question order is produced by generation, but arbitrary reordering of an
  externally edited checkpoint is not independently rejected by the validator.
- Analysis reports transition counts, not the full proposal's adjusted infection,
  recovery, spread or collective-gain metrics. Sample accuracy is illustrative.

Ready for Bedanta's clean-run parser/metrics development and team review. Push is
authorized only to the private handoff branch; no merge into `main` is included.

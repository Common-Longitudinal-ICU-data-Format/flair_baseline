# Pilot Validation Report

| Field | Value |
|---|---|
| Validation date | 2026-12-14 |
| Pilot runs reviewed | MIMIC-CLIF, Rush, and UCMC |
| Python | 3.12 |
| FLAIR report schema | 4 |

This report describes the current external-validation release candidate. It
supersedes the prior buddy report, whose old output names and cohort counts no
longer applied after the benchmark rewrite.

## Checks

| Check | Result | Evidence |
|---|---|---|
| Automated tests | **Pass** | `uv run pytest -q`: 50 passed. |
| Command-line entry points | **Pass** | `uv run flair-baseline --help` and `uv run flair --help` completed successfully. |
| Frozen model bundle | **Pass** | Four task bundles are present in `mimic_baseline_models/<task>/local/`, each with `model.json`, `vocab.json`, and `params.json`. All use the shared 213-code vocabulary and 448 model inputs. |
| Pilot output completeness | **Pass** | Each of the three pilot sites produced all four task folders, each containing Table 1, STROBE artifacts, aggregate code registry, and the task-appropriate schema-4 report pair. |
| Cohort/report agreement | **Pass** | Every report's test-cohort count agrees with its task's `table1.json`. For daily tasks, the report prevalence is prediction-row prevalence and is intentionally distinct from Table 1's encounter-level prevalence. |
| Non-PHI output audit | **Pass** | No patient identifiers or local paths were found in the reviewed `*_flair_non_phi_for_upload/` files. Every aggregate code registry had minimum `event_count` 10, and no unsuppressed confusion-matrix count from 1 through 9 was found. |
| Documentation | **Pass** | The root `README.md` provides setup, config fields, commands, required CLIF tables, output locations, and sharing rules. |

## Verdict

**Pass — ready for external sites to run.**

External sites should receive a clean repository checkout plus the frozen
`mimic_baseline_models/` bundle. They must create their own site configuration
and return only `<site>_flair_non_phi_for_upload/`; they must not share PHI
folders, snapshots, or local logs.

## Follow-up improvements

1. Ship a SHA-256 manifest for the frozen model bundle before collecting the
   final multicenter reports.
2. Regenerate manuscript tables and figures from returned schema-4 reports
   after all participating sites complete the current release.

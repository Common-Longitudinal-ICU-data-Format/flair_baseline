"""flair-baseline CLI — staged subcommands, site-prefixed output, one shared MEDS.

FLAIR first: every step FLAIR's own CLI covers is delegated to it (`flair load-task`
for cohorts + table1, `flair build-report` for reports, `flair init-config` for the
YAML flair_config), and FLAIR owns the output folders. The baseline adds only what FLAIR
has no command for: the full CLIF→MEDS pull, featurization, the model, and kinds.

Pipeline is split into stages you run in sequence (no per-task ETL re-runs):

  flair-baseline build-cohorts   --flair-config flair_config.yaml   # ONE `flair load-task` for all tasks
  flair-baseline build-data      --flair-config flair_config.yaml   # ONE shared MEDS (ETL once)
  flair-baseline featurize       --flair-config flair_config.yaml   # per-task features.npz + codes
  flair-baseline local-training  --flair-config flair_config.yaml   # fit one model per task (fixed vocab)
  # — maintainer, once — regenerate the committed feature vocabulary —
  flair-baseline build-vocab     --flair-config flair_config.yaml

`prepare` chains build-cohorts → build-data → featurize for a single from-scratch run.

External sites run ONE model command: score the shipped MIMIC models, frozen, on
their 25% holdout. They only need holdout features, so `prepare --holdout-only`
skips three quarters of the ETL:

  flair-baseline prepare             --flair-config … --holdout-only --pmc
  flair-baseline external-validation --models-dir mimic_baseline_models … → report/external_validation/

The source site (MIMIC) runs `local-training` to build the shipped models.

EXPERIMENTAL (a later project; not part of the current external-site run):
`local-training` and `transfer-learning` at an external site fit on the local train
split, so they need full-cohort features (`prepare` without --holdout-only).

  flair-baseline local-training      …                                    → report/local/
  flair-baseline transfer-learning   --models-dir mimic_baseline_models … → report/transfer/

The CLIF→MEDS ETL runs ONCE over the union of all task cohorts (each join_id expanded
to its full stitched membership), written to `<site>_flair_phi/_shared/MEDS/`. Every
task featurizes off that shared store. The feature vocabulary is a fixed, committed file
(`vocab.json`) shared by all tasks and all sites, so every model has the same column
space and bundles are interchangeable.

Artifacts partition by sensitivity inside FLAIR's folders (see layout.py):
  <snapshot_path>/                         FLAIR snapshot (encounter index; set in flair_config.yaml)
  <site>_flair_phi/_shared/MEDS/           shared events (PHI, stays local)
  <site>_flair_phi/<task>/                 cohort.parquet, features.npz, preds_<kind>.parquet
  <site>_flair_non_phi_for_upload/<task>/  table1.json, strobe PNGs, codes.parquet, report/<kind>/
  <site>_baseline_models/<task>/<kind>/    model.json, vocab.json, params.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

import polars as pl
import typer

from flair_baseline.config import DEFAULT_ELF_CONFIG, available_tasks, resolve_task
from flair_baseline.featurize import (
    ROLE_COUNT,
    ROLE_ONEHOT,
    ROLE_STAT,
    STATS,
    code_role,
    compute_counts,
    counts_to_X,
    load_counts,
    save_counts,
    truncated_code_map,
)
from flair_baseline.layout import (
    KIND_EXTERNAL,
    KIND_LOCAL,
    KIND_TRANSFER,
    SitePaths,
    TaskPaths,
    resolve_shipped_model,
)
from flair_baseline.train import train_and_score

DEFAULT_FLAIR_CONFIG = "config/flair_config.yaml"   # `flair init-config --out config`
_CFG_HELP = ("FLAIR site config (YAML): site, data_directory, filetype, timezone, "
             "output_directory, use_snapshot, snapshot_path")
DEFAULT_VOCAB = "vocab.json"
JOIN_ID = "hospitalization_join_id"

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="XGBoost feature baseline for FLAIR tasks (staged pipeline)")


# --------------------------------------------------------------------------- #
# small shared helpers
# --------------------------------------------------------------------------- #
def _auroc(preds: pl.DataFrame, label_col: str, split: str) -> Optional[float]:
    from sklearn.metrics import roc_auc_score
    d = preds.filter(pl.col("split") == split)
    if d.height == 0:
        return None
    y = d[label_col].to_numpy()
    if len(set(y.tolist())) < 2:
        return None
    return float(roc_auc_score(y, d["y_prob"].to_numpy()))


def _flair(*args: str) -> None:
    """Run the `flair` CLI from this interpreter's venv; a non-zero exit aborts."""
    subprocess.run([str(Path(sys.executable).parent / "flair"), *map(str, args)], check=True)


def _headline_json(report_dir: Path, mode: str) -> Path:
    """The report file carrying this mode's headline metrics.

    Sole owner of the mode -> filename mapping, so the AUROC reader and the
    mode detection in ``_report`` cannot drift apart.
    """
    return report_dir / ("landmark.json" if mode == "continuous" else "overall.json")


def _report_auroc(report_dir: Path, mode: str) -> tuple[Optional[float], str]:
    """Headline AUROC out of the report bundle, keyed by report mode.

    Report schema 4 consolidated the bundle to two files per task, so the old
    `discrimination.json` (and its `metrics` / `landmarks` keys) no longer exist:

      episodic   -> overall.json  : discrimination.auroc
      continuous -> landmark.json : pooled.auroc

    For continuous tasks this is the benchmark's own pair-weighted
    cross-landmark aggregate, NOT the lead-0 landmark the previous schema
    reported — the two are not comparable across the schema change.

    Returns (auroc, label_suffix). A missing file or a null metric yields None
    rather than raising: the benchmark legitimately emits null for a degenerate
    split (single label class, or a landmark under its min cell count).
    """
    section, label = (("pooled", " pooled") if mode == "continuous"
                      else ("discrimination", ""))
    f = _headline_json(report_dir, mode)
    if not f.exists():
        return None, label
    payload = json.loads(f.read_text()).get(section)
    if not isinstance(payload, dict):
        return None, label
    return payload.get("auroc"), label


def _cfg(flair_config: str) -> dict:
    from flair_benchmark.cohort.clif import read_flair_config
    return read_flair_config(flair_config)


def _site(flair_config: str) -> str:
    return _cfg(flair_config)["site"]


def _out(flair_config: str) -> str:
    """Output root = the config's output_directory (FLAIR writes there too)."""
    return _cfg(flair_config)["output_directory"]


def _encounter_index(flair_config: str) -> pl.DataFrame:
    """The encounter index `flair load-task` already wrote — read, never re-stitched.

    It lives in the config's ``snapshot_path``.
    """
    from flair_benchmark.cohort.stitch import load_or_build_encounter_index, use_snapshot
    cfg = _cfg(flair_config)
    snap = Path(cfg["snapshot_path"])
    use_snapshot(snap, frozen=True)
    try:
        idx = load_or_build_encounter_index(cfg)
    except FileNotFoundError:
        typer.echo(f"no encounter index in {snap} — run `flair-baseline build-cohorts` "
                   f"first, or point snapshot_path at the snapshot it built", err=True)
        raise typer.Exit(1)
    typer.echo(f"[snapshot] {snap}: {idx[JOIN_ID].n_unique():,} encounter blocks "
               f"from {idx.height:,} hospitalizations")
    return idx


def _resolve_tasks(task: Optional[str]) -> list[str]:
    return [resolve_task(task)] if task else available_tasks()


def _read_cohort(paths: TaskPaths, task_name: str, need: str) -> pl.DataFrame:
    """Load a task's cohort.parquet or exit with a 'run <need> first' message."""
    if not paths.cohort.exists():
        typer.echo(f"[{task_name}] no cohort.parquet at {paths.cohort} — run "
                   f"`flair-baseline {need}` first", err=True)
        raise typer.Exit(1)
    return pl.read_parquet(paths.cohort)


def _scope(cohort: pl.DataFrame, holdout_only: bool) -> pl.DataFrame:
    """Test-split rows for an inference site; the whole cohort for training."""
    return cohort.filter(pl.col("split") == "test") if holdout_only else cohort


def _load_vocab(vocab_path: str) -> tuple[list[str], list[int]]:
    """Read the committed vocabulary → (truncated codes, per-code roles).

    ``roles`` is persisted for auditability but is recoverable from the code
    strings alone (see ``featurize.code_role``), so a roles-less file still loads.
    """
    p = Path(vocab_path)
    if not p.exists():
        typer.echo(f"fixed vocabulary not found at {p} — run `flair-baseline build-vocab` "
                   f"(maintainer) or point --vocab at the committed vocab.json", err=True)
        raise typer.Exit(1)
    data = json.loads(p.read_text())
    vocab = data["vocab"] if isinstance(data, dict) else list(data)
    roles = data.get("roles") if isinstance(data, dict) else None
    return vocab, (list(roles) if roles else [code_role(c) for c in vocab])


def _load_shipped_vocab(vocab_path: Path) -> tuple[list[str], list[int]]:
    """Vocabulary out of a shipped model bundle → (truncated codes, roles).

    Inference and transfer resolve against the SHIPPED vocabulary, not the local
    committed one: the shipped model's trees index into the source site's column
    layout, and reading that layout back from the bundle is what makes the match
    an invariant rather than a coincidence.
    """
    saved = json.loads(vocab_path.read_text())
    vocab = saved["vocab"]
    roles = (list(saved["roles"]) if saved.get("roles")
             else [code_role(c) for c in vocab])
    return vocab, roles


def _features_for_fit(paths: TaskPaths, task_name: str, cohort: pl.DataFrame):
    """Load features for a command that FITS on the train split, or exit.

    ``load_counts`` validates the cache against the cohort's prediction-id hash,
    so a holdout-only features.npz (test rows only) simply does not match a
    full cohort — which is exactly the mistake worth naming in the message.
    """
    counts = load_counts(paths.features, cohort)
    if counts is None:
        typer.echo(
            f"[{task_name}] no features.npz matching the full cohort at "
            f"{paths.features} — fitting needs the train split too. Re-run "
            f"`flair-baseline build-data` and `flair-baseline featurize` WITHOUT "
            f"--holdout-only (that flag only supports `external-validation`).",
            err=True)
        raise typer.Exit(1)
    return counts


# --------------------------------------------------------------------------- #
# stage: build-cohorts
# --------------------------------------------------------------------------- #
def _do_build_cohorts(flair_config: str, out: str, tasks: list[str]) -> None:
    """ONE `flair load-task` call for every task: cohort.parquet, table1.json, STROBE.

    One call, not one per task: with `use_snapshot: no` FLAIR creates the snapshot
    on the first task and reuses it for the rest, so hashes.json keeps every
    task's reference hashes. A per-task loop would stop at task 2 (the snapshot
    already exists) — FLAIR never deletes a snapshot.
    """
    site = _site(flair_config)
    typer.echo(f"━━ build-cohorts {', '.join(tasks)} ━━")
    _flair("load-task", *tasks, "--flair-config", flair_config)
    for t in tasks:
        paths = TaskPaths.make(out, site, t)
        cohort = pl.read_parquet(paths.cohort)
        n_tr = cohort.filter(pl.col("split") == "train").height
        n_te = cohort.filter(pl.col("split") == "test").height
        typer.echo(f"[{t}] cohort {cohort.height:,} rows ({n_tr:,} train / {n_te:,} test) "
                   f"→ {paths.cohort}")


# --------------------------------------------------------------------------- #
# stage: build-data (ONE shared MEDS over the union of all cohorts)
# --------------------------------------------------------------------------- #
def _do_build_data(flair_config: str, elf_config: str, out: str, tasks: list[str],
                   holdout_only: bool,
                   batch_size: Optional[int]) -> None:
    from flair_benchmark.cohort.stitch import members_of_joins
    from flair_benchmark.features.extractors import build_shared_meds, load_elf_config

    # No CLI covers the full multi-domain pull (`flair fe-meds` is meds only), so
    # this stage uses FLAIR's library on the index load-task already froze.
    idx = _encounter_index(flair_config)
    sp = SitePaths.make(out, _site(flair_config))
    sp.mkdirs()

    # Union every task cohort's join ids (test-split only at an inference site).
    join_ids: set[str] = set()
    for t in tasks:
        cohort = _scope(_read_cohort(TaskPaths.make(out, sp.site, t), t, "build-cohorts"),
                        holdout_only)
        join_ids |= set(cohort[JOIN_ID].cast(pl.Utf8).to_list())
    join_ids_l = sorted(join_ids)
    elf_cfg = load_elf_config(elf_config)

    # Expand each encounter to ALL member hospitalizations (siblings included), so
    # no stitched event is dropped just because its member isn't a prediction row.
    hosp_ids = members_of_joins(idx, join_ids_l)
    mode = (f"-pmc batched (size {batch_size})" if batch_size else "single pass")
    scope = "holdout" if holdout_only else "all"
    typer.echo(f"[build-data] {scope}: {len(join_ids_l):,} encounters → "
               f"{len(hosp_ids):,} member hospitalizations — ETL {mode}")
    versions = build_shared_meds(_cfg(flair_config), elf_cfg, hosp_ids, idx,
                                 str(sp.shared_root), batch_size=batch_size)
    sp.versions.write_text(json.dumps(versions, indent=2))
    typer.echo(f"[build-data] shared MEDS → {sp.meds_dir}")


# --------------------------------------------------------------------------- #
# stage: featurize (per task, off the shared MEDS)
# --------------------------------------------------------------------------- #
def _do_featurize(flair_config: str, out: str, tasks: list[str], site: str,
                  holdout_only: bool) -> None:
    from flair_benchmark.meds_etl import build_codes_table

    sp = SitePaths.make(out, site)
    if not sp.has_meds():
        typer.echo(f"[featurize] no shared MEDS at {sp.meds_dir} — run "
                   f"`flair-baseline build-data` first", err=True)
        raise typer.Exit(1)
    versions = json.loads(sp.versions.read_text()) if sp.versions.exists() else {}

    for i, t in enumerate(tasks, 1):
        typer.echo(f"━━ featurize {t} ({i}/{len(tasks)}) ━━")
        paths = TaskPaths.make(out, site, t)
        paths.mkdirs()
        score_cohort = _scope(_read_cohort(paths, t, "build-cohorts"), holdout_only)

        # Restrict the shared store to this task's encounters up front: keeps the
        # code-space scan + count join scoped, and the inner join in compute_counts
        # would drop the rest anyway. Sibling events (same join_id) are included.
        joins = score_cohort[JOIN_ID].cast(pl.Utf8).unique().to_list()
        ev_task = (pl.scan_parquet(sp.meds_glob)
                   .with_columns(pl.col(JOIN_ID).cast(pl.Utf8))
                   .filter(pl.col(JOIN_ID).is_in(joins)))

        counts = compute_counts(ev_task, score_cohort, desc=f"[{t}] featurize")

        # Fail loudly on an all-zero feature matrix. The count join is on
        # hospitalization_join_id, and polars returns ZERO ROWS (not an error) when
        # the two sides disagree on dtype — so a mismatched shared MEDS store would
        # otherwise train happily on nothing and report an AUROC around 0.5.
        nnz = len(counts.rr) + (0 if counts.srr is None else len(counts.srr))
        if nnz == 0:
            typer.echo(
                f"[{t}] featurization matched ZERO events for {counts.n_rows:,} "
                f"prediction rows — refusing to write an all-zero feature matrix.\n"
                f"  The shared MEDS at {sp.meds_dir} does not join to this cohort on "
                f"{JOIN_ID}.\n"
                f"  Most likely it was built against different cohorts or a "
                f"different flair-benchmark version.\n"
                f"  Fix: re-run `flair-baseline build-data`.", err=True)
            raise typer.Exit(1)

        save_counts(paths.features, counts)
        typer.echo(f"[{t}] features → {paths.features} "
                   f"({counts.n_rows:,} rows, {len(counts.trunc_by_cint):,} codes)")

        # Per-task codes registry (non-PHI upload), built from this task's events.
        codes_events = ev_task.select("code", "numeric_value", "text_value").collect(
            engine="streaming")
        codes = build_codes_table(codes_events, versions)
        codes.write_parquet(paths.codes)
        typer.echo(f"[{t}] codes → {paths.codes} ({codes.height:,} codes)")


# --------------------------------------------------------------------------- #
# stage: report (shared by train + infer)
# --------------------------------------------------------------------------- #
def _report(paths: TaskPaths, task_name: str, preds: pl.DataFrame,
            label_col: str, report: bool, kind: str) -> None:
    report_dir = paths.report_dir(kind)
    auc_tr, auc_te = _auroc(preds, label_col, "train"), _auroc(preds, label_col, "test")
    if not report:
        typer.echo(f"[{task_name}] ({kind}) row-level AUROC  train={auc_tr}  test={auc_te}")
        return
    # `flair build-report` infers the mode from the task and renders viz/ itself.
    _flair("build-report", paths.preds(kind), "--task", task_name,
           "--cohort", paths.cohort, "--out", report_dir)
    mode = "continuous" if _headline_json(report_dir, "continuous").exists() else "episodic"
    rep_auc, lbl = _report_auroc(report_dir, mode)
    typer.echo(f"[{task_name}] {kind} report AUROC ({mode}{lbl}, test)={rep_auc}  "
               f"[row-level train={auc_tr} test={auc_te}]")
    typer.echo(f"[{task_name}] report ({mode}) → {report_dir}")


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
@app.command("build-cohorts")
def build_cohorts_cmd(
    flair_config: str = typer.Option(DEFAULT_FLAIR_CONFIG, "--flair-config", help=_CFG_HELP),
    task: Optional[str] = typer.Option(None, "--task", help="Task name/prefix; default = every task"),
) -> None:
    """One `flair load-task` for all tasks → cohort.parquet, table1.json, STROBE (FLAIR folders)."""
    out = _out(flair_config)
    _do_build_cohorts(flair_config, out, _resolve_tasks(task))


@app.command("build-data")
def build_data_cmd(
    flair_config: str = typer.Option(DEFAULT_FLAIR_CONFIG, "--flair-config", help=_CFG_HELP),
    elf_config: str = typer.Option(DEFAULT_ELF_CONFIG, "--elf-config"),
    task: Optional[str] = typer.Option(None, "--task", help="Default = union of every task"),
    holdout_only: bool = typer.Option(False, "--holdout-only/--full-cohort",
                                      help="Pull ETL for the 25%% test split only (inference sites)"),
    pmc: bool = typer.Option(False, "--pmc/--no-pmc", hidden=True,
                             help="poor-man's-compute: batch the ETL for bounded RAM"),
    batch_size: int = typer.Option(4000, "--batch-size", hidden=True,
                                   help="encounters per ETL batch when --pmc"),
) -> None:
    """Build the ONE shared MEDS store (CLIF→MEDS ETL, run once) over all cohorts."""
    out = _out(flair_config)
    _do_build_data(flair_config, elf_config, out, _resolve_tasks(task),
                   holdout_only, batch_size if pmc else None)


@app.command("featurize")
def featurize_cmd(
    flair_config: str = typer.Option(DEFAULT_FLAIR_CONFIG, "--flair-config", help=_CFG_HELP),
    task: Optional[str] = typer.Option(None, "--task", help="Task name/prefix; default = every task"),
    holdout_only: bool = typer.Option(False, "--holdout-only/--full-cohort",
                                      help="Featurize the 25%% test split only (inference sites)"),
) -> None:
    """Featurize each task off the shared MEDS → features.npz + codes.parquet."""
    out = _out(flair_config)
    _do_featurize(flair_config, out, _resolve_tasks(task), _site(flair_config), holdout_only)


@app.command("local-training")
@app.command("train", hidden=True)          # pre-kind name, kept so old scripts run
def local_training_cmd(
    flair_config: str = typer.Option(DEFAULT_FLAIR_CONFIG, "--flair-config", help=_CFG_HELP),
    task: Optional[str] = typer.Option(None, "--task", help="Task name/prefix; default = every task"),
    vocab: str = typer.Option(DEFAULT_VOCAB, "--vocab",
                              help="Committed fixed feature vocabulary (vocab.json)"),
    report: bool = typer.Option(True, "--report/--no-report"),
    hpo: bool = typer.Option(True, "--hpo/--no-hpo"),
    hpo_trials: int = typer.Option(30, "--hpo-trials"),
) -> None:
    """Fit XGBoost on this site's train split → models/<task>/local/. MIMIC: builds the
    shipped models. External sites: EXPERIMENTAL, not part of the current run."""
    out = _out(flair_config)
    from flair_benchmark.tasks import get_task

    site = _site(flair_config)
    fixed_vocab, fixed_roles = _load_vocab(vocab)
    n_trials = hpo_trials if hpo else 0
    tasks = _resolve_tasks(task)
    for i, t in enumerate(tasks, 1):
        typer.echo(f"━━ local-training {t} ({i}/{len(tasks)}) ━━")
        label_col = get_task(t).META["label_column"]
        paths = TaskPaths.make(out, site, t)
        paths.mkdirs(KIND_LOCAL)
        cohort = _read_cohort(paths, t, "build-cohorts")
        counts = _features_for_fit(paths, t, cohort)
        X, ids, names = counts_to_X(counts, vocab=fixed_vocab, roles=fixed_roles)
        typer.echo(f"[{t}] feature matrix: {X.shape[0]:,} × {X.shape[1]:,} "
                   f"(+extras) from {len(fixed_vocab):,} codes "
                   f"— training XGBoost ({f'HPO {n_trials} trials' if n_trials else 'fixed params'})")
        preds = train_and_score(X, ids, names, cohort, label_col,
                                model_out=str(paths.model(KIND_LOCAL)),
                                vocab_out=str(paths.vocab(KIND_LOCAL)),
                                vocab_meta={"vocab": fixed_vocab, "roles": fixed_roles},
                                params_out=str(paths.params(KIND_LOCAL)), n_trials=n_trials,
                                time_since_first=counts.time_since_first)
        preds.write_parquet(paths.preds(KIND_LOCAL))
        _report(paths, t, preds, label_col, report, KIND_LOCAL)


@app.command("transfer-learning")
def transfer_learning_cmd(
    models_dir: str = typer.Option(..., "--models-dir",
                                   help="A source site's models folder (e.g. mimic_baseline_models)"),
    flair_config: str = typer.Option(DEFAULT_FLAIR_CONFIG, "--flair-config", help=_CFG_HELP),
    task: Optional[str] = typer.Option(None, "--task", help="Task name/prefix; default = every task"),
    report: bool = typer.Option(True, "--report/--no-report"),
    hpo: bool = typer.Option(True, "--hpo/--no-hpo"),
    hpo_trials: int = typer.Option(30, "--hpo-trials"),
) -> None:
    """EXPERIMENTAL: continue training a shipped model on this site's train split →
    models/<task>/transfer/. Not part of the current external-site run."""
    out = _out(flair_config)
    from flair_benchmark.tasks import get_task

    site = _site(flair_config)
    models_root = Path(models_dir)
    n_trials = hpo_trials if hpo else 0
    tasks = _resolve_tasks(task)
    for i, t in enumerate(tasks, 1):
        typer.echo(f"━━ transfer-learning {t} ({i}/{len(tasks)}) ━━")
        shipped = resolve_shipped_model(models_root, t)
        if shipped is None:
            # Never silently degrade into a from-scratch fit: the report would
            # land in report/transfer/ carrying a local-only model's numbers.
            typer.echo(f"[{t}] no shipped model under {models_root / t} — skipping "
                       f"(looked in <task>/local/ and <task>/)", err=True)
            continue
        model_path, vocab_path = shipped
        vocab_list, roles_list = _load_shipped_vocab(vocab_path)
        label_col = get_task(t).META["label_column"]
        paths = TaskPaths.make(out, site, t)
        paths.mkdirs(KIND_TRANSFER)
        cohort = _read_cohort(paths, t, "build-cohorts")
        counts = _features_for_fit(paths, t, cohort)
        # Shipped vocabulary, not the local one — the base trees index into the
        # source site's column layout.
        X, ids, names = counts_to_X(counts, vocab=vocab_list, roles=roles_list)
        typer.echo(f"[{t}] feature matrix: {X.shape[0]:,} × {X.shape[1]:,} (+extras) "
                   f"— boosting {model_path} further "
                   f"({f'HPO {n_trials} trials' if n_trials else 'fixed params'})")
        preds = train_and_score(X, ids, names, cohort, label_col,
                                base_model=str(model_path),
                                model_out=str(paths.model(KIND_TRANSFER)),
                                vocab_out=str(paths.vocab(KIND_TRANSFER)),
                                vocab_meta={"vocab": vocab_list, "roles": roles_list,
                                            "base_model": str(model_path)},
                                params_out=str(paths.params(KIND_TRANSFER)), n_trials=n_trials,
                                time_since_first=counts.time_since_first)
        preds.write_parquet(paths.preds(KIND_TRANSFER))
        _report(paths, t, preds, label_col, report, KIND_TRANSFER)


@app.command("external-validation")
@app.command("infer", hidden=True)          # pre-kind name, kept so old scripts run
def external_validation_cmd(
    models_dir: str = typer.Option(..., "--models-dir"),
    flair_config: str = typer.Option(DEFAULT_FLAIR_CONFIG, "--flair-config", help=_CFG_HELP),
    task: Optional[str] = typer.Option(None, "--task", help="Task name/prefix; default = every task"),
    report: bool = typer.Option(True, "--report/--no-report"),
) -> None:
    """External sites run this: score the shipped models, frozen, on this site's 25%
    holdout → report/external_validation/."""
    out = _out(flair_config)
    from flair_benchmark.tasks import get_task

    site = _site(flair_config)
    models_root = Path(models_dir)
    tasks = _resolve_tasks(task)
    for i, t in enumerate(tasks, 1):
        typer.echo(f"━━ external-validation {t} ({i}/{len(tasks)}) ━━")
        shipped = resolve_shipped_model(models_root, t)
        if shipped is None:
            typer.echo(f"[{t}] no model under {models_root / t} — skipping")
            continue
        model_path, vocab_path = shipped
        vocab_list, roles_list = _load_shipped_vocab(vocab_path)
        label_col = get_task(t).META["label_column"]
        paths = TaskPaths.make(out, site, t)
        paths.mkdirs(KIND_EXTERNAL)
        # Accept either featurization scope. A site running all three kinds
        # featurized the FULL cohort (local/transfer fit on the train split); a
        # site that only wants this command may have featurized holdout-only.
        # Whichever npz is on disk, the report's headline is the test split.
        full_cohort = _read_cohort(paths, t, "build-cohorts")
        score_cohort = full_cohort
        counts = load_counts(paths.features, score_cohort)
        if counts is None:
            score_cohort = full_cohort.filter(pl.col("split") == "test")
            counts = load_counts(paths.features, score_cohort)
        if counts is None:
            typer.echo(f"[{t}] no features.npz matching either the full cohort or its "
                       f"test split at {paths.features} — run `flair-baseline featurize` "
                       f"(add --holdout-only to score the 25% holdout alone)", err=True)
            raise typer.Exit(1)
        scope = "full cohort" if score_cohort.height == full_cohort.height else "holdout"
        X, ids, names = counts_to_X(counts, vocab=vocab_list, roles=roles_list)
        typer.echo(f"[{t}] feature matrix: {X.shape[0]:,} × {X.shape[1]:,} (+extras, "
                   f"{scope}) — scoring with shipped model, frozen")
        preds = train_and_score(X, ids, names, score_cohort, label_col,
                                model_in=str(model_path),
                                time_since_first=counts.time_since_first)
        preds.write_parquet(paths.preds(KIND_EXTERNAL))
        _report(paths, t, preds, label_col, report, KIND_EXTERNAL)


@app.command("build-vocab")
def build_vocab_cmd(
    flair_config: str = typer.Option(DEFAULT_FLAIR_CONFIG, "--flair-config", help=_CFG_HELP),
    vocab_out: str = typer.Option(DEFAULT_VOCAB, "--vocab-out",
                                  help="Where to write the committed fixed vocabulary"),
) -> None:
    """Regenerate the fixed feature vocabulary from the shared MEDS (maintainer, once)."""
    out = _out(flair_config)
    sp = SitePaths.make(out, _site(flair_config))
    if not sp.has_meds():
        typer.echo(f"no shared MEDS at {sp.meds_dir} — run `flair-baseline build-data` first",
                   err=True)
        raise typer.Exit(1)
    code_map = truncated_code_map(pl.scan_parquet(sp.meds_glob))
    by_trunc = code_map.select("trunc", "role").unique().sort("trunc")
    vocab = by_trunc["trunc"].to_list()
    roles = [int(r) for r in by_trunc["role"].to_list()]
    Path(vocab_out).write_text(json.dumps({"vocab": vocab, "roles": roles}, indent=2))
    n_stat = sum(1 for r in roles if r == ROLE_STAT)
    n_cnt = sum(1 for r in roles if r == ROLE_COUNT)
    n_oh = sum(1 for r in roles if r == ROLE_ONEHOT)
    typer.echo(f"[build-vocab] {len(vocab):,} codes "
               f"({n_stat} stat × {len(STATS)} + {n_cnt} count + {n_oh} one-hot "
               f"= {n_stat * len(STATS) + n_cnt + n_oh:,} features) → {vocab_out}")


@app.command("prepare")
def prepare_cmd(
    flair_config: str = typer.Option(DEFAULT_FLAIR_CONFIG, "--flair-config", help=_CFG_HELP),
    elf_config: str = typer.Option(DEFAULT_ELF_CONFIG, "--elf-config"),
    task: Optional[str] = typer.Option(None, "--task"),
    holdout_only: bool = typer.Option(False, "--holdout-only/--full-cohort"),
    pmc: bool = typer.Option(False, "--pmc/--no-pmc", hidden=True),
    batch_size: int = typer.Option(4000, "--batch-size", hidden=True),
) -> None:
    """Convenience: build-cohorts → build-data → featurize in one go."""
    out = _out(flair_config)
    tasks = _resolve_tasks(task)
    _do_build_cohorts(flair_config, out, tasks)
    _do_build_data(flair_config, elf_config, out, tasks, holdout_only,
                   batch_size if pmc else None)
    _do_featurize(flair_config, out, tasks, _site(flair_config), holdout_only)
    nxt = ("`flair-baseline external-validation --models-dir mimic_baseline_models` next"
           if holdout_only else
           "`flair-baseline external-validation --models-dir mimic_baseline_models` next "
           "(MIMIC owner: `./run_mimic_train.sh`)")
    typer.echo(f"[prepare] done — run {nxt}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

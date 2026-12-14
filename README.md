# FLAIR Baseline

Validate XGBoost models trained on MIMIC-CLIF at your own CLIF site. Your site runs **one model command, external validation**: the MIMIC models are scored, unchanged, on your patients, and you share only the summary reports. Patient-level data never leaves your site.

The baseline runs on top of the [FLAIR](../FLAIR) CLI. FLAIR builds the cohorts, Table 1, STROBE charts and snapshot (`flair load-task`), writes the reports (`flair build-report`) and creates the config (`flair init-config`). The baseline adds the CLIF→MEDS data pull, the features and the models.

## External Sites: Commands To Run

Run these from the repository root, in order:

```bash
# 1. Get the code and install the environment (once)
git clone git@github.com:Common-Longitudinal-ICU-data-Format/flair_baseline.git
cd flair_baseline
uv sync

# 2. Create the site config (once), then edit it (see below)
uv run flair init-config --out config

# 3. Put the MIMIC model bundle you were sent in the repository root
#    → flair_baseline/mimic_baseline_models/

# 4. Build cohorts, pull data and compute features (test split only)
uv run flair-baseline prepare \
  --flair-config config/flair_config.yaml \
  --holdout-only \
  --pmc

# 5. Score the MIMIC models on your test split and write the reports
uv run flair-baseline external-validation \
  --models-dir mimic_baseline_models \
  --flair-config config/flair_config.yaml

# 6. Set `use_snapshot: yes` in config/flair_config.yaml (for any later run)

# 7. Share <site>_flair_non_phi_for_upload/ (see "What To Share")
```

That's the whole run. Steps 4 and 5 cover all four tasks.

### Step 2: Edit The Config

`flair init-config` writes `config/flair_config.yaml` (and a `feature_config.yaml` that this workflow doesn't use). Set every key:

```yaml
site: mysite                                  # short site name, used in folder names
data_directory: /path/to/clif/tables          # folder with your clif_<table> files
filetype: parquet                             # parquet or csv
timezone: US/Central                          # your site's IANA timezone
output_directory: .                           # where output folders are created
use_snapshot: no                              # no on the first run, yes afterwards
snapshot_path: ./mysite_flair_v0.0.1          # snapshot folder, can be anywhere at your site
```

All 7 keys are required. A JSON config (the old `clif_config.json`) is refused.

### Step 4: Prepare

`prepare` does three things:

1. Builds every task's cohort with one `flair load-task` call, writing Table 1 and the STROBE charts, and creates the snapshot.
2. Pulls the CLIF tables into one shared MEDS event store.
3. Computes features for each task.

`--holdout-only` pulls data and computes features for the 25% test split only. External validation scores only that split, so this skips about three quarters of the work. Cohorts, Table 1 and STROBE still cover the full cohort. `--pmc` processes the data pull in batches to limit memory use.

FLAIR assigns the split: a temporal 75/25 split by stitched stay (the oldest 75% train, the newest 25% test) for every site except MIMIC.

### The Snapshot

The first `prepare` creates a snapshot folder: a frozen record of which patients and stays are in the benchmark. Every later run reuses it, so it uses exactly the same patients split the same way. If the data or code has changed, the fingerprints won't match and FLAIR warns you.

| File in the snapshot folder | What it is |
|---|---|
| `encounter_index.parquet` | The list of stays: which admissions were combined into one stay. Frozen, never rebuilt |
| `hashes.json` | A fingerprint of each task's cohort (all rows, train rows, test rows) |
| `cohort_scores.parquet` | SOFA, Charlson and Elixhauser scores for Table 1, saved because they are slow to compute |

Two config keys control it, and they work together:

| Key | Meaning |
|---|---|
| `snapshot_path` | Where the snapshot folder is. It can be anywhere at your site |
| `use_snapshot: no` | Create a new snapshot at `snapshot_path`. If one is already there, the run stops instead of overwriting it |
| `use_snapshot: yes` | Reuse the snapshot at `snapshot_path`. If there isn't one, the run stops |

**Rule of thumb:** use `no` once, for the first `prepare`, then switch to `yes` for every later run. If you leave it at `no`, the next run stops with `Snapshot exists`. FLAIR never deletes a snapshot. To start over from scratch, delete the folder (or point `snapshot_path` at a new one) and set `use_snapshot: no` again.

Keep the snapshot folder for as long as the study runs. It holds stay IDs, so never upload it.

### Step 5: External Validation

For each task, `external-validation` loads `mimic_baseline_models/<task>/local/model.json` and `vocab.json`, scores your test split without changing the model, and runs `flair build-report`. Output:

```text
<site>_flair_phi/<task>/preds_external_validation.parquet            # predictions (PHI, stays local)
<site>_flair_non_phi_for_upload/<task>/report/external_validation/   # report JSON + viz/ charts
```

It also creates an empty `<site>_baseline_models/` folder. External validation trains nothing, so there is nothing in it to share.

## What To Share

Share only this folder:

```text
<site>_flair_non_phi_for_upload/
```

For each task it holds Table 1 (`table1.json`), the STROBE charts (`strobe.png`, `strobe_attrition.png`), the list of feature codes seen at your site (`codes.parquet`), and the external-validation report (`report/external_validation/`). Report cells with fewer than 10 patients are suppressed.

Do not upload:

```text
<site>_flair_phi/          # cohorts, MEDS events, features, predictions
<snapshot_path>/           # stay IDs
mimic_baseline_models/     # the bundle you were sent
```

## Requirements

- [uv](https://docs.astral.sh/uv/); `uv sync` installs Python 3.12 and every dependency, including FLAIR from the bundled wheel in `wheels/`
- These CLIF tables in `data_directory`:

| Required CLIF tables |
|---|
| `patient`, `hospitalization`, `adt` |
| `vitals`, `labs`, `respiratory_support`, `patient_assessments` |
| `medication_admin_continuous`, `medication_admin_intermittent` |

Files are named `clif_<table>.parquet` or `clif_<table>.csv`. Category values must be CLIF 2.1 names; a CLIF 3.0 extract is refused.

`respiratory_support` must have the `tracheostomy` column (0/1), because it is the only way a tracheostomy is identified.

Optional table: `hospital_diagnosis`, which enriches Table 1.

## Tasks

| Task | Outcome |
|---|---|
| `icu_daily_mortality` | ICU daily in-hospital mortality |
| `icu_daily_ltach` | ICU daily LTACH discharge |
| `extubation_failure_24h` | Reintubation within 24 hours of the first planned extubation. Extubations followed by death or hospital discharge within 24 hours without reintubation are excluded because the outcome cannot be determined. |
| `icu_readmission` | ICU readmission or in-hospital death after ward transfer following the first ICU stay |

To run a single task, add the same `--task NAME` to both `prepare` and `external-validation`.

## Features

Every feature uses only data at or before the row's prediction time (`prediction_dttm`). Nothing after it is read.

- **Labs and other numeric measurements:** whether the category was measured, and its numeric values (min, max, mean, median). Units are not used or converted.
- **Medications:** the number of charted rows. The MAR action (given, held, not given) is not filtered.
- **Respiratory device and mode:** present or not before the prediction time.

All sites use the same fixed feature list (`vocab.json`), so the MIMIC models read your features directly.

## Options

| Option | Default | Commands | Meaning |
|---|---|---|---|
| `--flair-config PATH` | `config/flair_config.yaml` | all | Site config; also sets the output folder and the snapshot |
| `--models-dir PATH` | required | `external-validation` | The MIMIC model bundle |
| `--holdout-only` / `--full-cohort` | full cohort | `prepare`, `build-data`, `featurize` | Pull data and compute features for the test split only, or for all rows |
| `--pmc` | off | `prepare`, `build-data` | Pull data in batches to limit memory |
| `--batch-size N` | `4000` | `prepare`, `build-data` | Stays per batch with `--pmc`; lower it if memory runs out |
| `--task NAME` | all tasks | all except `build-vocab` | One task name or unique prefix |
| `--report` / `--no-report` | report on | model commands | Run `flair build-report` |
| `--elf-config PATH` | `flair_elf_config.yaml` | `prepare`, `build-data` | Data-pull domain settings; leave as is |

The data pull runs one table at a time by default. Set `FLAIR_MEDS_WORKERS=4` to try parallel workers.

`prepare` is `build-cohorts`, `build-data` and `featurize` run in sequence. You can run the three separately with the same options.

## Troubleshooting

| Message | Fix |
|---|---|
| `Snapshot exists at …` | A snapshot is already at `snapshot_path`. Set `use_snapshot: yes` to reuse it, or point `snapshot_path` at a new folder |
| `no encounter_index …` with `use_snapshot: yes` | There's no snapshot at `snapshot_path` yet. Set `use_snapshot: no` for the first run |
| `no model under mimic_baseline_models/<task>` | The bundle is missing or in the wrong place; it must sit in the repository root |
| `no features.npz …` | Run `prepare` (or `featurize`) before `external-validation` |
| Out of memory during `prepare` | Keep `--pmc` and lower `--batch-size` (for example `2000`) |

<details>
<summary><strong>Experimental: Transfer Learning And Local Training (not part of the current run)</strong></summary>

These two commands are kept for a later project. External sites should not run them now.

- `transfer-learning` continues training the MIMIC model on your site's train split.
- `local-training` fits a new model on your site's train split.

Both need features for the train split, so `prepare` must run without `--holdout-only`:

```bash
uv run flair-baseline prepare --flair-config config/flair_config.yaml --pmc

uv run flair-baseline transfer-learning \
  --models-dir mimic_baseline_models \
  --flair-config config/flair_config.yaml \
  --hpo-trials 10

uv run flair-baseline local-training \
  --flair-config config/flair_config.yaml \
  --hpo-trials 10
```

Models go to `<site>_baseline_models/<task>/{transfer,local}/` and reports to `report/transfer/` and `report/local/`. Options: `--hpo/--no-hpo` (Optuna search on or off, default on), `--hpo-trials N` (default 30), and `--vocab PATH` for `local-training` (default `vocab.json`). HPO folds are grouped by stitched stay, so no stay is in both the training and the validation fold.

</details>

<details>
<summary><strong>MIMIC Model Owner: Building The Model Bundle</strong></summary>

Create the MIMIC config:

```bash
uv run flair init-config --out config
mv config/flair_config.yaml config/flair_config_mimic.yaml   # set site: mimic
```

Build cohorts, pull data, regenerate the vocabulary if needed, featurize, and train all four models:

```bash
uv run flair-baseline build-cohorts --flair-config config/flair_config_mimic.yaml
uv run flair-baseline build-data    --flair-config config/flair_config_mimic.yaml --pmc
uv run flair-baseline build-vocab   --flair-config config/flair_config_mimic.yaml   # only to change vocab.json
uv run flair-baseline featurize     --flair-config config/flair_config_mimic.yaml

./run_mimic_train.sh
```

HPO (Optuna, 30 trials by default) picks the settings with the lowest cross-validated log loss, so both ranking and calibration count. Tree depth is capped at 6, and folds are grouped by stitched stay.

MIMIC uses a fixed random 75/25 split by patient (no patient is in both arms) instead of a temporal one. The training script runs `local-training` for every task, smallest first, and resumes from stamps in `.mimic_run_stamps/`. Delete that folder to retrain everything. Pass `--no-hpo` for a faster fixed-parameter run or `--hpo-trials N` to change the search budget. For a single task, run `local-training --task NAME` directly.

Send external sites only this bundle:

```text
mimic_baseline_models/
  <task>/local/model.json
  <task>/local/vocab.json
  <task>/local/params.json
```

External validation needs `model.json` and `vocab.json`. `params.json` is included for auditability.

</details>

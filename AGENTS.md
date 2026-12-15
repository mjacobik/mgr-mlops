# AGENTS.md — Adaptive MLOps in Non-Stationary Real Estate Markets (England 2015–2023)

Canonical instructions for coding agents (Claude Code, Google Jules, Cursor, Codex, Aider, GitHub Copilot) working on this master's thesis repository.
This is the single instruction file for all agents (Claude Code ≥ 2.1.277 reads it natively). Do **not** add `CLAUDE.md` or `CLAUDE.local.md`: Claude Code would read those instead of this file.

**Working title:** *Architecture for adaptive lifecycle management of machine learning models in non-stationary environments: the case of the real estate market.*
Methodological decisions: `docs/decisions.md`. Data sources: `docs/data_sources.md`.

---

## 0. Quick start

```bash
uv sync                                                  # env (Python 3.11+, pyproject.toml + uv.lock)
uv run pytest -q                                         # unit + anti-leakage tests
uv run ruff check src/ tests/                            # lint
uv run ruff format --check src/ tests/                   # format
(cd dbt_project && uv run dbt build --profiles-dir .)    # seeds + models + tests (DuckDB)
uv run python -m mgr_mlops.simulation.run_static_baseline --config configs/smoke_test.yaml   # smoke test
uv run python -m mgr_mlops.simulation.run_static_baseline --config configs/static_xgb_epc.yaml # RQ1 baseline
uv run python -m mgr_mlops.simulation.run_static_baseline --config configs/static_lgbm_epc.yaml # RQ1 comparison model
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db                               # browse runs
```

All of the above must pass before proposing changes or opening a PR (dbt only if `data/raw/` is populated — otherwise say so in the PR).

**Language: everything in the repository is in English** — code, identifiers, comments, docstrings, commit messages, YAML, SQL and all documentation.

---

## 1. Project goal and research invariants

The project studies degradation and adaptation strategies of property price-segment classifiers under abrupt concept drift, using the English housing market 2015–2023 as the experimental environment.

**Invariants (DO NOT CHANGE without explicit user approval):**
- **ML task:** classification of the **relative price segment** into **3 classes** — `0 = budget`, `1 = mid`, `2 = premium` — by price terciles computed across England **within each quarter** (removes inflation). **Not** regression on nominal prices. Target column: `gold_ml_transactions.price_segment`.
- **Baseline period:** 2015 Q1 – 2019 Q4. **Shock / drift period:** 2020 Q1 – 2023 Q4.
- **Data sources (6):** PPD, ONSPD (Aug 2026), IMD 2019, RUC 2011 (taken from ONSPD `ruc11ind`), ASHE resident analysis (Nomis), UCL PPD–EPC link — see `docs/data_sources.md`.
- **Primary metrics:** `macro_f1`, `recovery_time`, `cumulative_loss`, `retraining_count` (definitions in §3).
- **Research questions:**
  - `RQ1` — speed and dimensions of degradation of the static baseline (trained 2015–2019) over 2020–2023.
  - `RQ2` — trade-off: drift threshold (K-S p-value; Wasserstein / PSI for comparison) × window strategy (`sliding` vs `expanding`, length in quarters) → `recovery_time`, `cumulative_loss`, `retraining_count`.
  - `RQ3` — shifts in feature importance (`TreeSHAP`) before and after the shock.
- **Main hypothesis:** drift-triggered `sliding` retraining shortens `recovery_time` by ≥ 30% vs passive `expanding`, with a lower `retraining_count`.

---

## 2. Walk-forward protocol (source of truth for `simulation/`)

For each quarter `t` in the evaluation period:

1. **Predict:** model `M`, trained only on quarters `≤ t-1`, classifies quarter `t`.
2. **Evaluate:** `macro_f1(t)` on the labels of `t` (labels are revealed when the quarter closes).
3. **Detect drift:** compare the feature distribution `X_t` (no labels) with the reference window = the current model's training data. Using `X_t` is allowed — in production features are known before labels.
4. **Decide:** if the trigger fires (or the strategy is periodic), retrain on a window ending at `t` **inclusive**; the new model serves `t+1`.
5. **Log** everything to MLflow (schema in §8).

Window strategies: `expanding` (2015 Q1 … `t`) and `sliding` (last `window_size_quarters` up to `t`).
Required reference strategies: `static` (no retraining after 2019 Q4) and `periodic` (retrain every quarter, no detection).
**Hyperparameters are tuned once and frozen:** random search on 2015 Q1–2018 Q4 vs 2019 Q1–Q4, written to `configs/tuned/<model>_<epc|no_epc>.yaml` and reused by every run. Never re-tune silently — `--retune` only with a decision-log entry. The robustness check with re-tuning at each retraining is a separate, explicitly labelled experiment.
**All transactions are used**; missing EPC attributes stay NaN (never filter to the EPC-matched subset).

---

## 3. Metric definitions (`src/mgr_mlops/evaluation/`)

- `macro_f1(t)` — `sklearn.metrics.f1_score(..., average="macro")` for quarter `t`.
- `f1_ref` — mean quarterly `macro_f1` over 2019 Q1–Q4 of the model with the frozen hyperparameters trained on 2015 Q1–2018 Q4 (`periods.tune_train_end`).
- `quality_threshold = (1 - tolerance) * f1_ref`; `tolerance` from YAML (default `0.05`).
- `recovery_time` — quarters from the first quarter with `macro_f1 < quality_threshold` to the next quarter with `macro_f1 ≥ quality_threshold`. Never recovered → `NaN` plus `recovered=False` (never a sentinel value).
- `cumulative_loss = Σ_t max(0, f1_ref − macro_f1(t))` over 2020 Q1 … 2023 Q4.
- `retraining_count` — number of retrainings in 2020 Q1 … 2023 Q4.

Changing these definitions changes the methodology → requires user approval and an entry in `docs/decisions.md`.

---

## 4. Tech stack and architectural constraints

Deliberately **minimal, fully local** infrastructure:
- **Python 3.11+**, environment managed with `uv` (commit `uv.lock`).
- **Warehouse:** `DuckDB` + `dbt-core` + `dbt-duckdb`, Medallion layout (`bronze` → `silver` → `gold`). Bronze reads raw files directly with `read_csv` (no separate ingestion script); dbt-duckdb applies `str.format_map()` to `external_location`, so source definitions must not contain curly braces. Generic test arguments go under `arguments:` (dbt ≥ 1.10).
- **Modelling and explainability:** `XGBoost`, `LightGBM`, `scikit-learn`, `shap` (`TreeExplainer` only).
- **Drift and experiment tracking:** `evidently` and local `mlflow` (SQLite backend `mlruns/mlflow.db`, artifacts in `mlruns/artifacts/`, set up by `mgr_mlops.tracking`). Evidently's API changes between versions — all calls go through **one adapter** in `src/mgr_mlops/drift/`; nothing else imports `evidently`.
- **NO extra infrastructure:** no Airflow, Kubernetes, Spark, Feast/Tecton, REST/online services or Docker unless the user explicitly asks. The old `BGD` warehouse (PostgreSQL/Airflow/Kafka) is a separate project and **not** a dependency.

---

## 5. Repository layout

| Path | Responsibility | Git |
| :--- | :--- | :--- |
| `AGENTS.md` | Agent instructions (single source for all tools) | commit |
| `docs/` | Decision log, data sources | commit |
| `data/raw/<source>/` | Raw files: `ppd/`, `onspd/`, `imd2019/`, `ashe/`, `ucl_epc/` (layout in `data/raw/README.md`) | **never** (except README) |
| `data/warehouse/` | DuckDB file | **never** |
| `dbt_project/models/bronze/` | `_sources.yml` + `stg_*` tables, 1:1 with sources, typing/renaming only | commit |
| `dbt_project/models/silver/` | `int_*`: PPD filters, England postcode bridge (LSOA 2011, LAD, region, RUC 2011), IMD, ASHE grid, cleaned EPC; `int_ppd_exclusions` = cleaning audit (first failed filter per PPD record) | commit |
| `dbt_project/models/gold/` | Star schema: `fct_transactions` + `dim_postcode`, `dim_neighbourhood`, `dim_local_authority_year`, `dim_dwelling_epc`; denormalised `gold_ml_transactions` | commit |
| `dbt_project/seeds/` | Small lookups: `lad_code_harmonisation.csv`, `ppd_exclusion_steps.csv` (ordered cleaning filters) | commit |
| `dbt_project/tests/` | Singular SQL tests (label monotonicity, ASHE point-in-time, period/England, IMD coverage, cleaning audit = fact) | commit |
| `dbt_project/analyses/` | Reporting queries for thesis chapter 3 (cleaning funnel, match rates) | commit |
| `src/mgr_mlops/config.py` | The only place that parses YAML configs | commit |
| `src/mgr_mlops/features.py` | Forbidden-feature contract | commit |
| `src/mgr_mlops/{data,modeling,drift,simulation,explainability,evaluation}/` | Pipeline modules | commit |
| `src/mgr_mlops/diagnostics/` | One-off analyses backing thesis claims (e.g. `epc_coverage`); each logs its own MLflow run tagged with the run it diagnoses | commit |
| `configs/` | `base.yaml` (incl. one tuning search space per model type), `smoke_test.yaml`, experiment configs (`static_xgb_*.yaml`, `static_lgbm_*.yaml`, grids) | commit |
| `configs/tuned/` | Frozen hyperparameters written by the tuning step (`smoke/` is gitignored) | commit |
| `tests/` | `pytest` (unit, integration, anti-leakage, cross-layer contracts) | commit |
| `mlruns/` | MLflow artefacts | **never** |
| `notebooks/` | Exploration and thesis figures | commit **without outputs** |

---

## 6. Data quality and anti-leakage rules

1. **Temporal causality.** A prediction for `t` must not use observations, statistics (scalers, encoders, aggregates, target encoding) or labels from `≥ t`. Any time-aggregated feature (e.g. median price per LSOA) uses only quarters `≤ t-1`.
2. **Labels.** `price_segment = ceil(CUME_DIST() OVER (PARTITION BY transaction_quarter ORDER BY price) * 3) - 1`, computed in `fct_transactions` **after** the England filter. **Never** `NTILE` (splits price ties at random). The class count lives in one place: dbt var `n_price_segments` = `target.n_classes` in YAML (enforced by `tests/test_contracts.py`).
3. **Feature allow-list.** Only columns listed under `features` in `configs/base.yaml` enter the model. The forbidden list (`src/mgr_mlops/features.py`) covers target leakage (`price`, `priceper`), temporal leakage (dates, quarters, `ruc21*`, `lsoa21*`, `oac21*`, `imd25*`, EPC dates) and identifiers (`transaction_id`, postcodes, `lsoa11cd`, `lad_code`, keys, addresses). Never bypass the validation. Never join BGD marts (`mart_*` aggregates prices → target leakage).
4. **Geography (England).** IMD 2019 and RUC 2011 are defined on **LSOA 2011** (32,844 areas in England) → postcode → LSOA mapping uses `lsoa11cd` only, never `lsoa21cd`. ONSPD column names carry their vintage (`ctry26cd`, `rgn26cd`, `lad26cd`); only `stg_onspd` may reference them and exposes `ctry_code`, `rgn_code`, `lad_code`. England filter: `ctry_code = 'E92000001'` and `lsoa11cd LIKE 'E01%'`. **Do not** drop terminated postcodes (`doterm`). RUC 2011 comes from ONSPD `ruc11ind` (Output Area level), collapsed to the 8 LSOA classes (F1→E1, F2→E2).
5. **HM Land Registry PPD.** Only `ppd_category_type = 'A'`, property type ∈ {`D`, `S`, `T`, `F`}, `record_status <> 'D'`, dates 2015-01-01 – 2023-12-31. `transaction_id` is normalised (upper case, no `{}`) to match UCL. Known limitation (document, do not "fix"): PPD registers sales with a delay — the simulation assumes labels for `t` are known when `t` closes.
6. **Cleaning audit.** Every PPD filter exists twice: in the pipeline (`int_ppd_transactions`, `fct_transactions`) and in the audit `int_ppd_exclusions` (one row per record with its first failed filter, steps defined in the `ppd_exclusion_steps` seed). Changing a filter means changing both; `assert_exclusion_audit_matches_fact` fails otherwise.
7. **dbt grain.** Every silver and gold model declares its grain in YAML (`meta: {grain: ...}`) and has `unique` + `not_null` on its key; facts reference dimensions via `relationships` tests (fan-out protection).
8. **Data vintage.** Only **IMD 2019** (overall score + 7 domain *scores*, no ranks/deciles) and **RUC 2011**. Never IoD 2025 / RUC 2021 in the baseline model (vintage mismatch with the 2015–2019 period and LSOA 2021 boundaries).
9. **ASHE (point-in-time).** Resident analysis, full-time, median gross weekly pay, LA × year 2014–2022. A transaction in year `y` gets ASHE from `y - ashe_lag_years` (dbt var, default 1; enforced by `tests/assert_ashe_lag_is_point_in_time.sql`). LA codes are harmonised to ONSPD via the `lad_code_harmonisation` seed. Gaps (LAs created by mergers, suppressed estimates) are filled with the **same-year regional median** and flagged `ashe_is_imputed`; report the share, never impute silently.
10. **UCL PPD–EPC.** Always `LEFT JOIN` onto the PPD spine by `transaction_id` (UCL is never the base table). Implausible `tfarea` / `numberrooms` become `NULL` (bounds are dbt vars). The linked EPC may have been lodged **after** the sale: structural attributes (floor area, rooms, construction year) are allowed; `epc_energy_efficiency` stays off the allow-list unless `docs/decisions.md` says otherwise. EPC match rate changes over time — report it per quarter; `has_epc` is not a default feature.
11. **Evidently test sensitivity.** With quarterly PPD samples (≫ 1000 rows) K-S at α = 0.05 rejects H0 almost always, and Evidently's default logic switches to Wasserstein above 1000 rows. The adapter **must explicitly** set method and threshold from YAML:
    - `stattest: ks` with `stattest_threshold` ∈ [`1e-6`, `1e-1`],
    - comparison modes `wasserstein` and `psi`,
    - a separate test for categorical features (e.g. `chisquare` / `psi`),
    - an aggregation rule: dataset drift = share of drifted features ≥ `drift_share` (YAML).

---

## 7. Code and reproducibility standards

- **Determinism:** every random component (XGBoost, LightGBM, SHAP sampling, splits) takes `random_state` from config (default `42`).
- **Typing and docstrings:** full type hints (`pathlib.Path` for paths), NumPy-style docstrings.
- **No hard-coded parameters:** paths, drift thresholds, `window_size_quarters`, window strategy, `tolerance` — only from `configs/*.yaml` via `mgr_mlops.config`, logged to MLflow. Warehouse-side parameters (class count, ASHE lag, EPC bounds) are dbt vars.
- **dbt:** CTEs; prefixes `stg_*` (bronze), `int_*` (silver), `fct_*` / `dim_*` / `gold_*` (gold); at most 4–5 concepts per SQL file.
- **Anti-leakage tests** in `tests/` are mandatory for any new code that builds features, windows or temporal splits.

---

## 8. MLflow logging schema

- One experiment per grid (`experiment_name` from YAML), one run per strategy configuration.
- **Params:** `strategy`, `window_type`, `window_size_quarters`, `stattest`, `stattest_threshold`, `drift_share` (adaptive strategies only), `model_type`, `use_epc`, `random_state`, `sample_fraction`, `config_hash`, `git_commit`, frozen hyperparameters as `hp_*`.
- **Step metrics (`step` = position of the quarter in the evaluation period, 0 = first):** `macro_f1`, `accuracy`, `retrained`, and for adaptive strategies `drift_detected`, `drift_share_observed`.
- **Summary metrics:** `f1_ref`, `quality_threshold`, `cumulative_loss`, `retraining_count`, `degraded`, `recovered`, `recovery_time` (only when defined — never a sentinel), `min_macro_f1`.
- **Artifacts:** resolved config, frozen hyperparameters, per-quarter tables (`reference_quarters.csv`, `evaluation_quarters.csv` incl. per-class F1 and class shares), `macro_f1_curve.png`, encoder categories, native model file; later SHAP values (sample) for RQ3.

---

## 9. Agent permissions

- **MAY freely:** write and refactor code in `src/`, create dbt models and tests, add tests in `tests/`, edit `configs/`, run local tests.
- **NEEDS user approval before:** changing the target definition or class count, metric definitions (§3) or protocol (§2), the study period, adding heavy dependencies, changing the MLflow schema (§8), changing data vintages, adding features to the allow-list that §6 flags as risky.
- **NEVER:** commit (the user commits herself — prepare changes and suggest the commands); commit `data/raw/`, `data/warehouse/`, `mlruns/`, `.duckdb`/`.parquet`; modify raw data in place; delete or weaken anti-leakage tests to make `pytest` pass.

Every methodological decision agreed with the user → a short entry in `docs/decisions.md` (date, decision, rationale).

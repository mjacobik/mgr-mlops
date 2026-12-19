# Methodological decision log

Format: `YYYY-MM-DD — decision — rationale`. Agents append an entry after every decision agreed with the author.

## Decided

- 2026-12-05 — Warehouse: DuckDB + dbt-duckdb in a separate `mgr-mlops` repo; the old BGD warehouse (PostgreSQL/Airflow/Kafka) stays a separate project, not a dependency — fully local, minimal infrastructure.
- 2026-12-05 — Bronze reads raw files with DuckDB `read_csv` inside dbt (no separate Polars ingestion step) — one pipeline, less code.
- 2026-12-05 — Walk-forward protocol as in AGENTS.md §2.
- 2026-12-05 — Geography on LSOA 2011 (consistent with IMD 2019 and RUC 2011).
- 2026-12-05 — **3 price segments**: 0 = budget, 1 = mid, 2 = premium.
- 2026-12-05 — Label: `CUME_DIST()` within the quarter cut into terciles (`ceil(cd*3)-1`); price ties share a class. Replaces `NTILE`, which splits ties at random.
- 2026-12-05 — Percentiles are national (all of England within a quarter).
- 2026-12-05 — IMD features: overall score + 7 domain scores (no ranks/deciles, to avoid splitting TreeSHAP attribution).
- 2026-12-05 — Features enter the model only through the allow-list in `configs/base.yaml`; forbidden list in `src/mgr_mlops/features.py`.
- 2026-12-06 — RUC 2011 taken from ONSPD `ruc11ind` (Output Area level) instead of a separate LSOA file, collapsed to the 8 LSOA classes (F1→E1, F2→E2). RUC 2021 not used: different LSOA boundaries, new taxonomy (3 settlement types + relative access instead of sparsity), census taken during the shock.
- 2026-12-06 — ONSPD edition: August 2026 (hosted table). Vintage-specific column names are confined to `stg_onspd`.
- 2026-12-06 — ASHE: Nomis resident analysis, full-time workers, median gross weekly pay, LAs as of April 2023, 2014–2022, joined with a one-year lag.
- 2026-12-06 — ASHE gaps (7 LAs created by 2019–2023 mergers have no pre-merger estimates, incl. Bournemouth, Christchurch and Poole for 2014–2017; City of London and Isles of Scilly are mostly suppressed) filled with the same-year regional median of LA medians, flagged `ashe_is_imputed` (cross-sectional, no look-ahead). Barnsley and Sheffield recoded via seed (E08000016→E08000038, E08000019→E08000039).
- 2026-12-06 — UCL PPD–EPC (hpm_la_2024) LEFT JOINed by `transaction_id`; floor area kept in [15, 500] m², rooms in [1, 20], otherwise NULL. Default EPC features: floor area, habitable rooms, construction year (lower bound of the age band). `use_epc` toggle to measure their contribution.
- 2026-12-06 — Gold layer as a star schema (`fct_transactions` + 4 dimensions) with a denormalised `gold_ml_transactions` for the ML pipeline.
- 2026-12-06 — Repository language: English for all code and documentation.
- 2026-12-07 — **Hyperparameters frozen** after a single random search on the baseline period (train 2015Q1–2018Q4, validate 2019Q1–Q4), stored in `configs/tuned/<variant>.yaml` and reused by every later strategy — isolates the effect of the adaptation strategy (RQ2) and keeps `retraining_count` comparable. **Plus a robustness check**: the best strategy is re-run with re-tuning at every retraining to verify the conclusions hold.
- 2026-12-07 — **EPC coverage: all transactions**, missing EPC attributes as NaN (XGBoost handles missing values natively). The EPC-matched subset is not used: it is non-random and its share grows over time, which would inject artificial drift. The `use_epc` comparison runs on identical rows; EPC coverage is reported per quarter.
- 2026-12-07 — **`f1_ref` definition**: mean quarterly Macro F1 over 2019Q1–Q4 of the model with the frozen hyperparameters trained on 2015Q1–2018Q4 (a model trained on 2015–2019 cannot be evaluated honestly on 2019). Known optimism: 2019 is also the tuning validation set. The deployed static model is then retrained on 2015Q1–2019Q4.
- 2026-12-07 — MLflow backend: SQLite (`mlruns/mlflow.db`) with artifacts in `mlruns/artifacts/` (the plain file store is deprecated in recent MLflow).
- 2026-12-14 — LightGBM as the comparison model for RQ1, same protocol and frozen-tuning rule as XGBoost. Tuning search spaces are defined per model type (`tuning.search_space.<model>`), because parameter names differ (LightGBM: `num_leaves`, `min_child_samples`; `subsample_freq=1` set by default so that `subsample` takes effect).
- 2026-12-14 — **Main variant: with EPC features** (XGBoost `static_xgb_epc`); the variant without EPC is kept as a robustness check. Basis: the EPC coverage diagnostic (`mgr_mlops.diagnostics.epc_coverage`) showed that the EPC model's drop below the quality threshold in 2023Q3–Q4 comes from the falling EPC coverage (94% → 85% in 2023), not from the market: on transactions with EPC, Macro F1 stays at 0.824–0.832 (threshold 0.813). Reporting rule: mark 2023Q3–Q4 as reduced-coverage quarters and report the with-EPC score alongside the overall score.

## Open

1. **"Passive" strategy** in the hypothesis — `expanding` retrained every quarter (`periodic`) or `expanding` triggered by the same detector?
2. **`tolerance`** — 5% below `f1_ref` as the quality threshold for `recovery_time`; to be confirmed.
3. **Thesis title** — align the title in AGENTS.md with the outline.
4. **Latitude/longitude as features** — strong predictors, but TreeSHAP will split the spatial effect between them, region and IMD; possibly only in a comparison variant.
5. **EPC energy efficiency** — excluded by default because the linked EPC can be lodged after the sale. Could be re-admitted if the lodgement date (encoded in `lmk_key`, undocumented) is parsed and only pre-sale EPCs are used.
6. **ASHE imputation** — regional median (current) vs predecessor-LA average (requires a second Nomis download on pre-2019 LA geographies).

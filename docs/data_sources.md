# Data sources

All files live in `data/raw/<source>/` (gitignored). Paths in `dbt_project/models/bronze/_sources.yml` assume exactly the layout and file names below.

| # | Source (publisher) | Vintage | Grain | Join key | File in `data/raw/` |
|---|---|---|---|---|---|
| 1 | Price Paid Data (HM Land Registry) | `pp-complete.csv` (downloaded 2026-12, covers 1995 – Sep 2026); filtered to 2015–2023 | transaction | `transaction_id`, `normalized_postcode` | `ppd/pp-complete.csv` |
| 2 | ONS Postcode Directory (ONS) | **ONSPD August 2026**, hosted table | postcode | `normalized_postcode` → `lsoa11cd`, `lad26cd`, `rgn26cd`, `ctry26cd`, `ruc11ind`, `lat`, `long` | `onspd/ONS_Postcode_Directory_(August_2026)_(Hosted_Table).csv` |
| 3 | English Indices of Deprivation (MHCLG) | **IoD 2019**, File 7 | LSOA 2011 (32,844) | `lsoa11cd` | `imd2019/File_7_-_All_IoD2019_Scores__Ranks__Deciles_and_Population_Denominators_3.csv` |
| 4 | Rural-Urban Classification (ONS/DEFRA) | **RUC 2011**, Output Area level, via ONSPD `ruc11ind` | postcode (OA 2011) | — (column of #2) | — |
| 5 | ASHE resident analysis (ONS via Nomis, dataset `ASHER`) | 2014–2022; full-time workers; median gross weekly pay; LAs as of April 2023 | LA × year | `lad_code` + year `y - 1` | `ashe/ashe_resident_la_2014_2022.csv` |
| 6 | UCL PPD–EPC attribute-linked dataset (Chi, Dennett, Oléron-Evans & Morphet 2021; London Datastore) | **`hpm_la_2024`** (318 CSV files, one per LA, England and Wales) | transaction | `transaction_id` (LEFT JOIN) | `ucl_epc/hpm_la_2024/*.csv` (+ `ucl_epc/Readme.pdf`) |

## Observed properties (checked 2026-12-06)

**ONSPD August 2026**
- Column names carry the vintage: `lad26cd`, `rgn26cd`, `ctry26cd`, `cty26cd`; also contains `lsoa11cd`, `ruc11ind`, `lsoa21cd`, `ruc21ind` and `imd25ind` (IMD 2025 — forbidden).
- 297 distinct English LAD codes. Terminated postcodes (`doterm`) are included and must be kept.
- `ruc11ind` codes for England/Wales: A1, B1, C1, C2, D1, D2, E1, E2, F1, F2 (OA level); collapsed to 8 LSOA classes in silver.

**ASHE (Nomis export)**
- Wide layout: a 9-line text preamble, one header row, then per LA: name, GSS code, and for each year a value and `Conf %` (standard error as % of the estimate); a "Column Total" row and footnotes at the end.
- 350 LAs (GB), 296 English. `#` = suppressed as unreliable, `-` = missing.
- English gaps: Cumberland, Westmorland and Furness, North Northamptonshire, West Northamptonshire (2014–2021); East Suffolk, West Suffolk (2014–2021); Bournemouth, Christchurch and Poole (2014–2017); City of London and Isles of Scilly (most years suppressed). Dorset, Buckinghamshire, Somerset and North Yorkshire have full series.
- Code mismatch with ONSPD: Barnsley (E08000016 → E08000038) and Sheffield (E08000019 → E08000039) — handled by the `lad_code_harmonisation` seed.
- Methodological break in 2021 (SOC 2010 → SOC 2020); 2020 estimates affected by the furlough scheme.

**UCL hpm_la_2024**
- 22,449,587 rows, `transactionid` unique; columns `priceper, year, dateoftransfer, propertytype, duration, price, postcode, lad23cd, transactionid, lmk_key, tfarea, numberrooms, classt, CURRENT_ENERGY_EFFICIENCY, POTENTIAL_ENERGY_EFFICIENCY, CONSTRUCTION_AGE_BAND`.
- Rows per year 2015–2023 between ~0.64 M (2023) and ~1.04 M (2021).
- `numberrooms` missing for ~8% of rows; `tfarea` missing/zero for ~9k rows, > 500 m² for ~18k, < 15 m² for ~5k.
- `CONSTRUCTION_AGE_BAND` mixes bands ("England and Wales: 1950-1966"), plain years ("2021") and placeholders ("NO DATA!", "INVALID!", empty) — parsed to the lower bound year.
- `classt` = 11 for a 1:1 PPD–EPC link, 12 when the sale matched several EPCs (one was selected by the authors).
- The linked EPC can be lodged after the sale (the `lmk_key` appears to embed the lodgement timestamp) → energy efficiency is excluded from default features.

**Measured coverage in `gold_ml_transactions`** (`analyses/match_rates_by_quarter.sql`, run 2026-12-14)
- EPC match rate: 94.4–95.1% in 2015–2017, rising to 96.2–96.8% in 2018Q4–2020Q4, 95.0–95.8% in 2021–2022, then **falling in 2023: 94.4% (Q1), 92.7% (Q2), 89.4% (Q3), 85.4% (Q4)** — most likely an artefact of the linked dataset's cut-off (`hpm_la_2024`) rather than a market change.
- Floor area available: ~0.1 pp below the match rate (plausibility filter).
- ASHE imputed: ~4.4–4.6% of transactions in 2015–2018, ~3.3–3.8% in 2019–2022 (BCP data available from 2018), 0% in 2023 (all LAs have 2022 estimates).

## Known pitfalls (for thesis chapter 3 and limitations)

- **IMD 2019** was published in September 2019 using indicator data mostly from 2015–2018 — a mild look-ahead within the baseline period; an accepted trade-off since IMD editions are not comparable over time.
- **PPD registration lag:** recent quarters fill up over months; the simulation assumes labels are known when a quarter closes.
- **EPC match rate drifts over time** (more certificates in later years) — missingness itself is a source of covariate drift; report it per quarter (`analyses/match_rates_by_quarter.sql`).
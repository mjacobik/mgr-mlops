# Frozen hyperparameters

Written once by `mgr_mlops.simulation.run_static_baseline` (random search on 2015Q1–2018Q4 vs 2019Q1–Q4)
and reused by every later run, as agreed in `docs/decisions.md`. Commit these files.
Re-tune only deliberately (`--retune`) and record why in the decision log.
`smoke/` holds throw-away results of the smoke test and is gitignored.

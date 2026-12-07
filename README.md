# mgr-mlops

Adaptive lifecycle management of ML models in a non-stationary environment — English housing market 2015–2023 (master's thesis).

- Agent instructions and project rules: [`AGENTS.md`](AGENTS.md)
- Methodological decisions: [`docs/decisions.md`](docs/decisions.md)
- Data sources: [`docs/data_sources.md`](docs/data_sources.md)

## Getting started

```bash
uv sync
uv run pytest -q
(cd dbt_project && uv run dbt build --profiles-dir .)
uv run python -m mgr_mlops.simulation.run_static_baseline --config configs/smoke_test.yaml
uv run python -m mgr_mlops.simulation.run_static_baseline --config configs/static_xgb_epc.yaml
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Raw files go into `data/raw/` (not versioned; layout in `data/raw/README.md`). The DuckDB warehouse is created at `data/warehouse/mgr.duckdb`.

Notebooks: run `uv run nbstripout --install` once so outputs are stripped on commit.

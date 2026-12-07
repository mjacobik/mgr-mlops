"""CLI entry point for the static baseline (strategy ``static``, RQ1)."""

from __future__ import annotations

import argparse
from pathlib import Path

from mgr_mlops.config import load_config
from mgr_mlops.data.loader import load_gold
from mgr_mlops.simulation.static_baseline import run_static_baseline


def main(argv: list[str] | None = None) -> int:
    """Load the gold table and run the static baseline for one config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--retune",
        action="store_true",
        help="Ignore frozen hyperparameters and tune again (record why in docs/decisions.md).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    columns = [*cfg.features.all, cfg.target.column]
    print(f"[{cfg.experiment_name}/{cfg.variant}] loading {cfg.paths.gold_table} ...", flush=True)
    df = load_gold(
        cfg.paths.warehouse,
        cfg.paths.gold_table,
        columns,
        cfg.periods.base_start,
        cfg.periods.eval_end,
        cfg.sample_fraction,
    )
    print(f"  {len(df):,} rows, {len(cfg.features.all)} features", flush=True)

    res = run_static_baseline(cfg, df, retune=args.retune)
    q = res.quarterly[["quarter", "n", "macro_f1", "accuracy"]]
    print(q.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(
        f"f1_ref={res.f1_ref:.4f} threshold={res.threshold:.4f} "
        f"cumulative_loss={res.cumulative_loss:.4f} recovery_time={res.recovery.recovery_time} "
        f"(degraded={res.recovery.degraded}, recovered={res.recovery.recovered})"
    )
    print(f"MLflow run: {res.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

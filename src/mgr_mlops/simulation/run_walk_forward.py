"""CLI entry point for the walk-forward simulation.

Currently a skeleton: validates the config and prints the resolved run plan.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mgr_mlops.config import load_config


def main(argv: list[str] | None = None) -> int:
    """Run the walk-forward simulation for a given config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    print(
        f"[{cfg.experiment_name}] config_hash={cfg.config_hash()} "
        f"strategy={cfg.strategy.name}/{cfg.strategy.window_type}"
        f"({cfg.strategy.window_size_quarters}Q) "
        f"drift={cfg.drift.stattest}@{cfg.drift.stattest_threshold:g} "
        f"eval={cfg.periods.eval_start}..{cfg.periods.eval_end}"
    )
    print("Walk-forward engine not implemented yet — waiting for the gold layer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

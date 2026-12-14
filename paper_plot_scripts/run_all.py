"""Regenerate all figures of the paper.

Runs every figure script of this folder in a process of its own. The scripts read the
summaries under ``results/`` and write to ``figures/`` or to the directory given with
``--output``. A script that fails does not stop the others; the failures are listed at
the end.

Usage:
    uv run python paper_plot_scripts/run_all.py [--output DIR]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent

# Each script with the figures it writes.
SCRIPTS = [
    "plot_NMSE_selection.py",  # budget_nmse_grid, budget_nmse_legend
    "plot_cost_raw_by_order.py",  # cost_raw_by_order
    "plot_gap_by_order.py",  # gap_ratio_by_order, gap_by_order_grid
    "plot_regime_map.py",  # regime_map
    "paper_figures.py",  # strategy_ablation_grid, strategy_ablation_legend
    "plot_sii_grid.py",  # sii_nmse_grid, sii_nmse_legend
    "plot_sii_variants_grid.py",  # sii_nmse_grid_order{3,4} and their legends
    "plot_banzhaf_grid.py",  # banzhaf_nmse_grid, banzhaf_nmse_grid_order{3,4}, legends
    "plot_pivot_dominance.py",  # pivot_dominance
    "plot_pivot_heatmap.py",  # pivot_heatmap
]


def main() -> None:
    """Run the figure scripts one after the other and report those that failed."""
    p = argparse.ArgumentParser(description="Regenerate all figures of the paper.")
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="DIR",
        help="Output directory passed to every script (default: each script's own, figures/).",
    )
    args = p.parse_args()
    extra = [] if args.output is None else ["--output", str(args.output.resolve())]

    failed: list[str] = []
    for script in SCRIPTS:
        print(f"[{script}]", flush=True)
        if subprocess.run([sys.executable, str(_HERE / script), *extra]).returncode != 0:
            failed.append(script)
    if failed:
        raise SystemExit(f"FAILED: {', '.join(failed)}")
    print(f"Done -> {len(SCRIPTS)} figure scripts")


if __name__ == "__main__":
    main()

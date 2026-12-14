"""Appendix accuracy grids for the Banzhaf interaction index (BII) at orders 2, 3 and 4.

Writes:
    banzhaf_nmse_grid.{pdf,png}                  order 2: one panel per dataset of the
                                                 paper's dataset table, top-10 targets
    banzhaf_nmse_legend.{pdf,png}                its method legend
    banzhaf_nmse_grid_order{3,4}.{pdf,png}       the same grid at orders 3 and 4
    banzhaf_nmse_grid_order{3,4}_legend.{pdf,png}

Reads:
    results/benchmark_banzhaf_mse/summary.csv                      order 2, tree games
    results/benchmark_banzhaf_mse_modalities/summary.csv           order 2, non-tree games
    results/benchmark_banzhaf_mse_order{k}/summary.csv             order k = 3, 4
    results/benchmark_banzhaf_mse_modalities_order{k}/summary.csv  order k, non-tree games

The non-tree summaries are optional. Without the order-2 one the grid shows the tree
games only; an order whose summary is missing is skipped.

The grids are the BII counterparts of the SII grids (``plot_sii_grid.py``,
``plot_sii_variants_grid.py``) and are drawn by the same functions. The difference is
the sampling strategy: each Selection estimator is drawn at its best strategy under
BII, which is ``clustered`` for all three estimators that support the index.

Usage:
    uv run python paper_plot_scripts/plot_banzhaf_grid.py [--output DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "plot"))

from plot_budget_mse import GameData, games_from_frame, read_summary  # noqa: E402
from plot_NMSE_selection import DEFAULT_OUTPUT, RESULTS_DIR, dataset_table_games  # noqa: E402
from plot_sii_grid import draw_grid, draw_legend  # noqa: E402

DEFAULT_SUMMARY = RESULTS_DIR / "benchmark_banzhaf_mse" / "summary.csv"
MODALITY_SUMMARY = RESULTS_DIR / "benchmark_banzhaf_mse_modalities" / "summary.csv"
HIGHER_ORDERS: tuple[int, ...] = (3, 4)

# Best sampling strategy under BII of the Selection estimators that support the index.
# It differs from the SII picks in BEST_STRATEGY for MonteCarlo and ProxySHAP.
BII_BEST_STRATEGY: dict[str, str] = {
    "SelectionSVARM-set": "clustered",
    "SelectionMonteCarlo-set": "clustered",
    "SelectionProxySHAP-set": "clustered",
}


def higher_order_summaries(order: int) -> list[Path]:
    """Return the BII summaries at ``order``: all games, then the optional non-tree one."""
    return [
        RESULTS_DIR / f"benchmark_banzhaf_mse_order{order}" / "summary.csv",
        RESULTS_DIR / f"benchmark_banzhaf_mse_modalities_order{order}" / "summary.csv",
    ]


def _load_games(summary_csv: Path, extra_csv: Path, names: list[str]) -> list[GameData]:
    """Load ``names`` from ``summary_csv`` and, if it exists, from ``extra_csv``."""
    df = read_summary(summary_csv)
    if extra_csv.exists():
        extra = pd.read_csv(extra_csv)
        df = pd.concat([df, extra[~extra["game"].isin(df["game"])]], ignore_index=True)
    return games_from_frame(df, names, source=str(summary_csv))


def main() -> None:
    """Write the BII grids at orders 2, 3 and 4 and their legends."""
    p = argparse.ArgumentParser(description="Appendix BII NMSE grids at orders 2, 3 and 4.")
    p.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY,
        metavar="FILE",
        help="Order-2 BII summary of the tree games (default: %(default)s).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="DIR",
        help="Output directory (default: %(default)s).",
    )
    args = p.parse_args()

    names = dataset_table_games(non_tree=MODALITY_SUMMARY.exists())
    games = _load_games(args.summary_csv, MODALITY_SUMMARY, names)
    present = draw_grid(
        games, names, args.output / "banzhaf_nmse_grid.pdf", best_strategy=BII_BEST_STRATEGY
    )
    draw_legend(present, args.output / "banzhaf_nmse_legend.pdf")

    names = dataset_table_games()
    for order in HIGHER_ORDERS:
        summary_csv, modality_csv = higher_order_summaries(order)
        if not summary_csv.exists():
            print(f"[order {order}] no summary at {summary_csv}; skipped")
            continue
        stem = f"banzhaf_nmse_grid_order{order}"
        games = _load_games(summary_csv, modality_csv, names)
        present = draw_grid(
            games,
            names,
            args.output / f"{stem}.pdf",
            order=order,
            ylabel_x=0.004,
            best_strategy=BII_BEST_STRATEGY,
        )
        draw_legend(present, args.output / f"{stem}_legend.pdf")
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()

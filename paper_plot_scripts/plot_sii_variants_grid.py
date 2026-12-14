"""Appendix accuracy grids: SII NMSE against the budget at orders 3 and 4.

Writes, for k = 3 and k = 4:
    sii_nmse_grid_order{k}.{pdf,png}         the order-2 grid of ``plot_sii_grid.py`` at
                                             order k: one panel per dataset of the
                                             paper's dataset table, top-10 targets
    sii_nmse_grid_order{k}_legend.{pdf,png}  the method legend as a separate strip

Reads:
    results/benchmark_higher_order_mse/order{k}/summary.csv

A curve is drawn only if it averages at least three explained instances. An order
without a summary is skipped.

Usage:
    uv run python paper_plot_scripts/plot_sii_variants_grid.py [--output DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "plot"))

from plot_budget_mse import load_games_from_csv  # noqa: E402
from plot_NMSE_selection import DEFAULT_OUTPUT, higher_order_summary  # noqa: E402
from plot_sii_grid import GRID_GAMES, draw_grid, draw_legend  # noqa: E402

ORDERS: tuple[int, ...] = (3, 4)


def main() -> None:
    """Write the SII grids at orders 3 and 4 and their legends."""
    p = argparse.ArgumentParser(description="Appendix SII NMSE grids at orders 3 and 4.")
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="DIR",
        help="Output directory (default: %(default)s).",
    )
    p.add_argument(
        "--orders",
        type=int,
        nargs="+",
        choices=ORDERS,
        default=ORDERS,
        metavar="K",
        help="Orders to draw (default: 3 4).",
    )
    args = p.parse_args()
    for order in args.orders:
        csv = higher_order_summary(order)
        if not csv.exists():
            print(f"[order {order}] no summary at {csv}; skipped")
            continue
        stem = f"sii_nmse_grid_order{order}"
        games = load_games_from_csv(csv, GRID_GAMES)
        present = draw_grid(
            games, GRID_GAMES, args.output / f"{stem}.pdf", order=order, ylabel_x=0.004
        )
        draw_legend(present, args.output / f"{stem}_legend.pdf")
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()

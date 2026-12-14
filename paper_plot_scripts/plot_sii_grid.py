"""Appendix accuracy grid: SII NMSE against the budget at order 2 on every dataset.

Writes:
    sii_nmse_grid.{pdf,png}    one panel per dataset of the paper's dataset table (20
                               tree games and 3 non-tree games, ordered by the number
                               of players), all methods, top-10 targets
    sii_nmse_legend.{pdf,png}  the method legend as a separate strip

Reads:
    results/benchmark_budget_mse/summary.csv             tree games
    results/benchmark_budget_mse_modalities/summary.csv  non-tree games

The panels are drawn like those of the main figure (``plot_NMSE_selection.py``). The
grid and legend functions of this module also draw the order-3/4 grids
(``plot_sii_variants_grid.py``) and the Banzhaf grids (``plot_banzhaf_grid.py``).

Usage:
    uv run python paper_plot_scripts/plot_sii_grid.py [--output DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "plot"))

from plot_budget_mse import GameData  # noqa: E402
from plot_NMSE_selection import (  # noqa: E402
    DEFAULT_OUTPUT,
    DEFAULT_SUMMARY,
    _draw_game,
    _legend_handles,
    dataset_table_games,
    load_main_games,
)
from plot_style import (  # noqa: E402
    FONT,
    LINE_WIDTH,
    W_BOLD,
    W_SEMIBOLD,
    W_THIN,
    apply_tick_style,
)

# The datasets of the paper's dataset table, ordered by the number of players. Games
# outside the table are not drawn, even if the summaries hold them.
GRID_GAMES = dataset_table_games()

# Five columns keep the 23 panels on one page. The panels are narrower than those of
# the main figure, so the titles are set smaller.
NCOLS = 5
ROW_HEIGHT = 1.22
TITLE_FONTSIZE = 6.0


def draw_grid(
    games: list[GameData],
    names: list[str],
    out: Path,
    *,
    order: int = 2,
    ylabel_x: float | None = None,
    best_strategy: dict[str, str] | None = None,
) -> set[str]:
    """Draw one NMSE-vs-budget panel per game and save the grid as PDF and PNG.

    Args:
        games: Loaded games; a game of ``names`` that is missing leaves its cell blank.
        names: Games to draw, in panel order.
        out: Path of the PDF; the PNG is written next to it.
        order: Interaction order of the rows (see ``_draw_game``).
        ylabel_x: Horizontal position of the y-label as a figure fraction; ``None``
            keeps the position that matplotlib assigns.
        best_strategy: Overrides of ``BEST_STRATEGY`` (see ``_draw_game``).

    Returns:
        The base methods that were drawn, for :func:`draw_legend`.
    """
    by_name = {game.game_name: game for game in games}
    nrows = -(-len(names) // NCOLS)
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        fig, axes = plt.subplots(
            nrows, NCOLS, figsize=(7.2, ROW_HEIGHT * nrows), sharex=False, squeeze=False
        )
        present: set[str] = set()
        for idx, ax in enumerate(axes.flat):
            game = by_name.get(names[idx]) if idx < len(names) else None
            if game is None:
                if idx < len(names):
                    print(f"  ! no data for {names[idx]} at k={order}; its cell is left blank")
                ax.set_visible(False)
                continue
            present |= _draw_game(ax, game, order=order, best_strategy=best_strategy)
            ax.title.set_fontsize(TITLE_FONTSIZE)
        fig.supxlabel("Model Evaluations", fontsize=9, fontweight=W_SEMIBOLD, fontfamily=FONT)
        fig.supylabel("NMSE", fontsize=9, fontweight=W_SEMIBOLD, fontfamily=FONT)
        fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.7)
        if ylabel_x is not None:
            # tight_layout leaves the label on the tick labels of the first column
            fig.supylabel("NMSE", x=ylabel_x, fontsize=9, fontweight=W_SEMIBOLD, fontfamily=FONT)
        apply_tick_style(*axes.flat, tick_label_fontsize=6)
        # A y-axis that spans less than a decade also labels its minor ticks, which
        # apply_tick_style does not reach.
        for ax in axes.flat:
            for label in ax.yaxis.get_minorticklabels():
                label.set_fontfamily(FONT)
                label.set_fontweight(W_THIN)
                label.set_fontsize(6)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=220)
        print(f"  grid -> {out}")
        plt.close(fig)
    return present


def draw_legend(present_bases: set[str], out: Path, ncol: int = 7) -> None:
    """Save the method legend of a grid as a separate strip (PDF and PNG).

    Args:
        present_bases: Base methods to list.
        out: Path of the PDF; the PNG is written next to it.
        ncol: Number of legend columns.
    """
    handles, labels = _legend_handles(present_bases, LINE_WIDTH)
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        legfig = plt.figure(figsize=(7.2, 0.5))
        legfig.legend(
            handles,
            labels,
            loc="center",
            ncol=ncol,
            frameon=False,
            handlelength=1.8,
            columnspacing=1.2,
            handletextpad=0.4,
            prop={"family": FONT, "weight": W_BOLD, "size": 7},
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        legfig.savefig(out, bbox_inches="tight")
        legfig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=220)
        print(f"  legend -> {out}")
        plt.close(legfig)


def main() -> None:
    """Write the order-2 SII grid and its legend."""
    p = argparse.ArgumentParser(description="Appendix SII NMSE grid at order 2.")
    p.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY,
        metavar="FILE",
        help="Order-2 summary of the tree games (default: %(default)s).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="DIR",
        help="Output directory (default: %(default)s).",
    )
    args = p.parse_args()
    games = load_main_games(args.summary_csv, GRID_GAMES)
    present = draw_grid(games, GRID_GAMES, args.output / "sii_nmse_grid.pdf")
    draw_legend(present, args.output / "sii_nmse_legend.pdf")
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()

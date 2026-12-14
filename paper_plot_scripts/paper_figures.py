"""Appendix figure: the sampling-strategy ablation of the Selection estimators.

Writes:
    strategy_ablation_grid.{pdf,png}    one column per estimator, one row per dataset;
                                        a panel shows the NMSE against the budget of
                                        the estimator's sampling strategies, coloured
                                        by strategy, over the grey joint baselines
    strategy_ablation_legend.{pdf,png}  the strategy legend as a separate strip

Reads:
    results/benchmark_budget_mse/summary.csv  order 2, all sampling strategies

The last column is ShaplEIG. Its two variants are its two feasible strategies (one
Gaussian process on the full game = global, one per sub-game = per-target). ShaplEIG is
run only up to 32 players and 500 evaluations, so this column has datasets of its own,
named inside its panels, and a shorter budget axis.

Usage:
    uv run python paper_plot_scripts/paper_figures.py [--output DIR]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the 'science' style)
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments" / "plot"))

from compute_best_strategy import NO_GLOBAL_RUN  # noqa: E402
from plot_budget_mse import (  # noqa: E402
    BASELINE_STYLES,
    METHOD_LABELS,
    STRATEGY_LABELS,
    STRATEGY_ORDER,
    GameData,
    parse_method_id,
)
from plot_NMSE_selection import (  # noqa: E402
    DEFAULT_OUTPUT,
    DEFAULT_SUMMARY,
    GAME_DISPLAY,
    _exact_budget,
    _kernelshapiq_min_budget,
    load_main_games,
)
from plot_style import (  # noqa: E402
    FONT,
    W_BOLD,
    W_REGULAR,
    W_SEMIBOLD,
    apply_tick_style,
)

# All curves of a panel belong to one method, so the colour encodes the sampling
# strategy. The four colours are categorical (Tol bright, colour-blind safe). Two of
# them are close to a method colour of the other figures, which is accepted: this figure
# has no method-coloured curves, and telling the strategies apart matters more here.
STRATEGY_COLORS: dict[str, str] = {
    "global": "#4477AA",  # blue
    "per_target": "#EE6677",  # red
    "max_sharing": "#228833",  # green
    "clustered": "#AA3377",  # purple
}

# global and per_target are the strategies the other figures use most, so they are
# drawn on top of max_sharing and clustered. The error bands lie at 2 and the baselines
# at 1, so a band never covers the curve of another strategy.
_STRATEGY_ZORDER: dict[str, int] = {
    "max_sharing": 3,
    "clustered": 3,
    "global": 5,
    "per_target": 5,
}

# Columns: the estimators whose sampling strategy is ablated. Rows: the datasets.
ABLATION_METHODS = [
    "SelectionKernelSHAP-set",
    "SelectionLeverageSHAP-set",
    "SelectionSVARM-set",
    "SelectionMonteCarlo-set",
    "SelectionProxySHAP-set",
    "SelectionOddSHAP-set",
]
ABLATION_DATASETS = ["BreastCancer", "NHANESI", "CommunitiesAndCrime"]

# The ShaplEIG column. ShaplEIG chooses its own coalitions, so it cannot use the
# factored max_sharing / clustered samples; its two variants are the two strategies
# that remain. The datasets are the three largest games on which ShaplEIG is run.
SHAPLEIG_LABEL = "Decomp-ShaplEIG"
SHAPLEIG_VARIANTS: dict[str, str] = {  # strategy -> method id in the summary
    "global": "SelectionCentralShaplEIG-set",
    "per_target": "SelectionShaplEIG-set",
}
SHAPLEIG_DATASETS = ["heloc", "marketing_campaign", "BreastCancer"]

# Stroke width (pt) of the strategy curves. The curves carry no markers and are told
# apart by colour alone; in the small panels a wider stroke merges them into bands.
ABLATION_LINE_WIDTH: float = 1.4

# Figure height in inches at the 7.2in text width, set so that the panels of the
# seven-column, three-row grid are close to square.
GRID_HEIGHT: float = 3.14


def _draw_baselines(ax, game: GameData, budget_cap: float | None = None) -> None:
    """Draw the joint baselines as thin grey reference curves.

    Args:
        ax: Axes to draw on.
        game: Summary rows of the game.
        budget_cap: Largest budget to draw. The ShaplEIG column passes the end of its
            shorter budget axis, so that the baselines do not stretch the x-axis.
    """
    df = game.df
    for method in df["method"].unique():
        base, _ = parse_method_id(method)
        if base not in BASELINE_STYLES:
            continue
        sub = df[df["method"] == method].sort_values("budget")
        m = sub["mean_mse"].to_numpy(float)
        bud = sub["budget"].to_numpy(float)
        ok = np.isfinite(m) & (bud < _exact_budget(game.n_players))
        if budget_cap is not None:
            ok &= bud <= budget_cap
        if base == "KernelSHAPIQ":
            ok &= bud >= _kernelshapiq_min_budget(game.n_players)
        if ok.any():
            ax.plot(
                bud[ok],
                m[ok],
                color="#BBBBBB",
                linewidth=0.7,
                linestyle=BASELINE_STYLES[base][1],
                label="_nolegend_",
                zorder=1,
            )


def _draw_strategy_curve(ax, game: GameData, method: str, strategy: str) -> bool:
    """Draw the curve of ``method`` in the colour of ``strategy``, with a SEM band.

    Returns:
        Whether a curve was drawn (the method has finite rows below the exact budget).
    """
    sub = game.df[game.df["method"] == method].sort_values("budget")
    m = sub["mean_mse"].to_numpy(float)
    s = sub["std_mse"].to_numpy(float)
    bud = sub["budget"].to_numpy(float)
    ok = np.isfinite(m) & np.isfinite(s) & (bud < _exact_budget(game.n_players))
    if not ok.any():
        return False
    bud, m, s = bud[ok], m[ok], s[ok]
    se = s / math.sqrt(max(game.n_samples, 1))
    color = STRATEGY_COLORS[strategy]
    ax.plot(
        bud,
        m,
        color=color,
        linewidth=ABLATION_LINE_WIDTH,
        label="_nolegend_",
        zorder=_STRATEGY_ZORDER[strategy],
    )
    ax.fill_between(bud, m - se, m + se, color=color, alpha=0.12, linewidth=0, zorder=2)
    return True


def _style_axes(ax) -> None:
    """Apply the log-log axes and the small ticks of the ablation panels."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.tick_params(axis="both", labelsize=6, length=2)
    ax.grid(False)


def _draw_method_strategies(ax, game: GameData, base: str) -> set[str]:
    """Draw the sampling strategies of ``base`` over the baselines.

    Returns:
        The strategies that were drawn.
    """
    drawn: set[str] = set()
    _draw_baselines(ax, game)
    for strategy in STRATEGY_ORDER:
        # The untagged id of a method without a global variant repeats its per-target
        # curve and is not drawn as "global".
        if strategy == "global" and base in NO_GLOBAL_RUN:
            continue
        method = base if strategy == "global" else f"{base}@{strategy}"
        if _draw_strategy_curve(ax, game, method, strategy):
            drawn.add(strategy)
    _style_axes(ax)
    return drawn


def _draw_shapleig_strategies(ax, game: GameData) -> set[str]:
    """Draw the two ShaplEIG variants as the strategies they stand for.

    The baselines are cut at the largest ShaplEIG budget. The per-target variant has no
    estimate below the budget at which each of its Gaussian processes has its initial
    design, so its curve starts later.

    Returns:
        The strategies that were drawn.
    """
    drawn: set[str] = set()
    budgets = game.df.loc[game.df["method"].isin(SHAPLEIG_VARIANTS.values()), "budget"]
    if not budgets.empty:
        _draw_baselines(ax, game, budget_cap=float(budgets.max()))
        for strategy, method in SHAPLEIG_VARIANTS.items():
            if _draw_strategy_curve(ax, game, method, strategy):
                drawn.add(strategy)
    _style_axes(ax)
    return drawn


def _two_line_label(label: str) -> str:
    """Break a method label after ``Decomp-``; one line is wider than a panel."""
    return label.replace(" [our]", "").replace("Decomp-", "Decomp-\n")


def fig_strategy_ablation_grid(summary_csv: Path, output: Path) -> set[str]:
    """Draw the ablation grid: one column per estimator, one row per dataset.

    Args:
        summary_csv: Order-2 summary holding all sampling strategies.
        output: Directory the figure is written to.

    Returns:
        The strategies that were drawn, for :func:`render_strategy_legend`.
    """
    wanted = list(dict.fromkeys([*ABLATION_DATASETS, *SHAPLEIG_DATASETS]))
    games = {g.game_name: g for g in load_main_games(summary_csv, wanted)}
    drawn: set[str] = set()
    nrows = len(ABLATION_DATASETS)
    ncols = len(ABLATION_METHODS) + 1
    title_kw = dict(fontsize=6.5, fontweight=W_SEMIBOLD, fontfamily=FONT, pad=3)

    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(7.2, GRID_HEIGHT), sharex=False, squeeze=False
        )
        for c, base in enumerate(ABLATION_METHODS):
            for r, dataset in enumerate(ABLATION_DATASETS):
                ax = axes[r][c]
                game = games.get(dataset)
                if game is None:
                    ax.set_visible(False)
                    continue
                drawn |= _draw_method_strategies(ax, game, base)
                if r == 0:  # the method names the column
                    ax.set_title(_two_line_label(METHOD_LABELS.get(base, base)), **title_kw)
                if c == 0:  # the dataset names the row
                    name = GAME_DISPLAY.get(game.game_name, game.game_name)
                    ax.set_ylabel(
                        f"{name}\n($n{{=}}{game.n_players}$)",
                        fontsize=6.5,
                        fontweight=W_REGULAR,
                        fontfamily=FONT,
                    )
        # ShaplEIG column: its datasets differ from the row labels, so each panel
        # carries the name of its dataset.
        for r in range(nrows):
            ax = axes[r][ncols - 1]
            game = games.get(SHAPLEIG_DATASETS[r]) if r < len(SHAPLEIG_DATASETS) else None
            if game is None:
                ax.set_visible(False)
                continue
            drawn |= _draw_shapleig_strategies(ax, game)
            name = GAME_DISPLAY.get(game.game_name, game.game_name)
            ax.text(
                0.05,
                0.05,
                f"{name}\n($n{{=}}{game.n_players}$)",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=5.2,
                color="#555555",
                fontfamily=FONT,
                linespacing=1.15,
                path_effects=[patheffects.withStroke(linewidth=1.4, foreground="white")],
            )
            if r == 0:
                ax.set_title(_two_line_label(SHAPLEIG_LABEL), **title_kw)
        # one x label for the grid; the budgets differ per panel
        fig.supxlabel("Model Evaluations", fontsize=9, fontweight=W_SEMIBOLD, fontfamily=FONT)
        fig.tight_layout(pad=0.4, w_pad=0.35, h_pad=0.4)
        apply_tick_style(*axes.flat, tick_label_fontsize=5.5)
        output.mkdir(parents=True, exist_ok=True)
        out = output / "strategy_ablation_grid.pdf"
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=200)
        print(f"  ablation grid -> {out}")
        plt.close(fig)
    return drawn


def render_strategy_legend(present_strategies: set[str], output: Path) -> None:
    """Write the legend strip: the sampling strategies and the baselines.

    Args:
        present_strategies: Strategies to list.
        output: Directory the strip is written to.
    """
    handles, labels = [], []
    for strategy in STRATEGY_ORDER:
        if strategy not in present_strategies:
            continue
        handles.append(
            Line2D([], [], color=STRATEGY_COLORS[strategy], linewidth=ABLATION_LINE_WIDTH)
        )
        labels.append(STRATEGY_LABELS[strategy])
    handles.append(Line2D([], [], color="#BBBBBB", linewidth=1.0))
    labels.append("IQ baselines")
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        # The strip is saved on its full 7.2in canvas, not cropped to its entries: it
        # and the grid are both included at the text width, so they need the same
        # native width to print at the same type size. The 'science' style sets
        # savefig.bbox to "tight", which is reset here.
        plt.rcParams["savefig.bbox"] = "standard"
        legfig = plt.figure(figsize=(7.2, 0.30))
        legfig.legend(
            handles,
            labels,
            loc="center",
            ncol=len(labels),
            frameon=False,
            handlelength=1.8,
            columnspacing=1.4,
            handletextpad=0.4,
            prop={"family": FONT, "weight": W_BOLD, "size": 7},
        )
        output.mkdir(parents=True, exist_ok=True)
        out = output / "strategy_ablation_legend.pdf"
        legfig.savefig(out)
        legfig.savefig(out.with_suffix(".png"), dpi=220)
        print(f"  ablation legend -> {out}")
        plt.close(legfig)


def main() -> None:
    """Write the strategy-ablation grid and its legend."""
    p = argparse.ArgumentParser(description="Appendix sampling-strategy ablation grid.")
    p.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY,
        metavar="FILE",
        help="Order-2 summary with all sampling strategies (default: %(default)s).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="DIR",
        help="Output directory (default: %(default)s).",
    )
    args = p.parse_args()
    drawn = fig_strategy_ablation_grid(args.summary_csv, args.output)
    render_strategy_legend(drawn, args.output)
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()

"""Main-paper accuracy figure: NMSE against the evaluation budget at orders 2, 3 and 4.

Writes:
    budget_nmse_grid.{pdf,png}    three rows (interaction order k = 2, 3, 4) of five
                                  panels (TabPFN on Bike, ViT on ImageNet, GNN on
                                  Mutagenicity, XGB on CG60, XGB on Crime; ordered by
                                  the number of players), top-10 targets
    budget_nmse_legend.{pdf,png}  the method legend as a separate strip

Reads:
    results/benchmark_budget_mse/summary.csv                   order 2, tree games
    results/benchmark_budget_mse_modalities/summary.csv        order 2, non-tree games
    results/benchmark_higher_order_mse/order{3,4}/summary.csv  orders 3 and 4, all games

A panel shows each Selection estimator at its best sampling strategy and the grey joint
baselines. The exact budget 2**n is not drawn, because its near-zero NMSE would stretch
the log axis, and KernelSHAP-IQ is drawn only where its regression is determined.

The module also holds what the other accuracy figures share with this one: the panel
drawing (``_draw_game``), the loading of the order-2 games (``load_main_games``), the
dataset names and the list of datasets in the paper's dataset table.

Usage:
    uv run python paper_plot_scripts/plot_NMSE_selection.py [--output DIR]
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401  (registers the 'science' style)
from matplotlib.lines import Line2D

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "experiments" / "plot"))

from plot_budget_mse import (  # noqa: E402
    BASELINE_STYLES,
    BEST_STRATEGY,
    METHOD_LABELS,
    METHOD_ORDER,
    SIQ_COLORS,
    SKIP_METHODS,
    GameData,
    games_from_frame,
    load_games_from_csv,
    method_zorder,
    parse_method_id,
    read_summary,
)
from plot_style import (  # noqa: E402
    FONT,
    W_BOLD,
    W_REGULAR,
    W_SEMIBOLD,
    apply_tick_style,
    setup_fonts,
)

setup_fonts()

# ---------------------------------------------------------------------------
# Results layout
# ---------------------------------------------------------------------------

RESULTS_DIR = _REPO_ROOT / "results"
DEFAULT_OUTPUT = _REPO_ROOT / "figures"

# SII at order 2: the tree games (all sampling strategies) and, aggregated on their
# own, the non-tree games (TabPFN, image classifiers, GNN).
DEFAULT_SUMMARY = RESULTS_DIR / "benchmark_budget_mse" / "summary.csv"
MODALITY_SUMMARY = RESULTS_DIR / "benchmark_budget_mse_modalities" / "summary.csv"


def higher_order_summary(order: int) -> Path:
    """Return the summary of the SII benchmark at ``order`` (3 or 4; all games)."""
    return RESULTS_DIR / "benchmark_higher_order_mse" / f"order{order}" / "summary.csv"


# ---------------------------------------------------------------------------
# Figure configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Panel:
    """One cell of the main grid: a game at an interaction order."""

    game: str
    order: int = 2


# One row per interaction order, one column per game. The five games grow in the number
# of players (12, 16, 30, 60, 101) and cover four model classes. The game is named above
# the top row, the order at the right edge of each row.
MAIN_GAMES: list[str] = [
    "BikeSharingTabPFN",
    "ImageClassifierViT16",
    "Mutagenicity_GIN2_n30",
    "Corrgroups60",
    "CommunitiesAndCrime",
]
MAIN_ORDERS: tuple[int, ...] = (2, 3, 4)
PANELS: list[Panel] = [Panel(game, order=k) for k in MAIN_ORDERS for game in MAIN_GAMES]
NROWS: int = len(MAIN_ORDERS)
NCOLS: int = len(MAIN_GAMES)

# At orders 3 and 4 a curve is drawn only if it averages at least this many explained
# instances (a slow baseline may have finished a single one). Three is the instance
# count of the non-tree games, the smallest complete run.
MIN_INSTANCES: int = 3

# Size of one panel in inches; the figure is (NCOLS * PANEL_WIDTH, NROWS * PANEL_HEIGHT).
# Five columns of 1.4in fill the 7.0in text width.
PANEL_WIDTH: float = 1.4
PANEL_HEIGHT: float = 1.22

# Space between the panels as a fraction of the panel size (GridSpec wspace / hspace),
# and the figure margins as fractions of the figure size. The margins hold the shared
# axis labels, the outer tick labels and, at the right edge, the row labels. They are
# applied as given: the figure does not run tight_layout.
WSPACE: float = 0.24
HSPACE: float = 0.24
MARGIN_LEFT: float = 0.055
MARGIN_RIGHT: float = 0.03
MARGIN_BOTTOM: float = 0.085
MARGIN_TOP: float = 0.045

# Stroke width (pt) of the curves in the NMSE grids. It is thinner than
# plot_style.LINE_WIDTH, because a panel of 1.4in holds up to a dozen curves.
CURVE_WIDTH: float = 1.4

# Type sizes (pt).
TITLE_FONTSIZE: float = 6.6
AXIS_LABEL_FONTSIZE: float = 7
TICK_FONTSIZE: float = 6
LEGEND_FONTSIZE: float = 9

# Methods of the main figure: the strongest Selection estimators and the joint
# baselines, so that the small panels stay readable. The appendix grids draw all
# methods. Decomp-ShaplEIG is left to the appendix, because it is run only up to 32
# players and 500 evaluations and would be a short stub in three panels.
MAIN_METHODS: set[str] = {
    "SelectionKernelSHAP-set",
    "SelectionLeverageSHAP-set",
    "SelectionProxySHAP-set",
    "SelectionOddSHAP-set",
    "KernelSHAPIQ",
    "SHAPIQ",
    "ProxySHAP",
    "ProxySPEX",
}

# Model class named in the panel title, "<Model> on <Dataset> (n=<players>)". A game
# without an entry is titled by its dataset alone.
GAME_MODEL: dict[str, str] = {
    # non-tree games
    "BikeSharingTabPFN": "TabPFN",
    "CaliforniaHousingTabPFN": "TabPFN",
    "ForestFiresTabPFN": "TabPFN",
    "AdultCensusTabPFN": "TabPFN",
    "RealEstateTabPFN": "TabPFN",
    "CreditGTabPFN": "TabPFN",
    "ImageClassifierViT16": "ViT",
    "ImageClassifierViT9": "ViT",
    "ImageClassifierResNet18": "ResNet",
    "Mutagenicity_GIN2_n20": "GNN",
    "Mutagenicity_GIN2_n25": "GNN",
    "Mutagenicity_GIN2_n30": "GNN",
    "Mutagenicity_GIN2_n35": "GNN",
    "Mutagenicity_GIN2_n40": "GNN",
    # Tree games. The benchmark builds them with model_name="gradient_boosting", which
    # the shapiq benchmark setup resolves to XGBoost.
    "CaliforniaHousing": "XGB",
    "BikeSharing": "XGB",
    "AdultCensus": "XGB",
    "BreastCancer": "XGB",
    "Corrgroups60": "XGB",
    "IndependentLinear60": "XGB",
    "NHANESI": "XGB",
    "CommunitiesAndCrime": "XGB",
    "tabarena_students_dropout": "XGB",
    "tabarena_anneal": "XGB",
    "tabarena_qsar_biodeg": "XGB",
    "tabarena_diabetes130us": "XGB",
    "tabarena_splice": "XGB",
    "tabarena_bankruptcy": "XGB",
    "tabarena_superconductivity": "XGB",
    "tabarena_coil2000": "XGB",
    "tabarena_naticusdroid": "XGB",
    "tabarena_taiwanese_bankruptcy": "XGB",
    "tabarena_mic": "XGB",
    "tabarena_aps_failure": "XGB",
}

# Dataset names shown in the figures. The non-tree game ids carry the model and the
# size, which the title states separately, so only the dataset is kept here.
GAME_DISPLAY: dict[str, str] = {
    "BikeSharingTabPFN": "Bike",
    "CaliforniaHousingTabPFN": "CaliforniaHousing",
    "ForestFiresTabPFN": "ForestFires",
    "AdultCensusTabPFN": "AdultCensus",
    "RealEstateTabPFN": "RealEstate",
    "CreditGTabPFN": "CreditG",
    # The image games explain the predicted-class probability of an ImageNet
    # classifier; their players are super-patches (ViT) or superpixels (ResNet).
    "ImageClassifierViT16": "ImageNet",
    "ImageClassifierViT9": "ImageNet",
    "ImageClassifierResNet18": "ImageNet",
    "Mutagenicity_GIN2_n20": "Mutagenicity",
    "Mutagenicity_GIN2_n25": "Mutagenicity",
    "Mutagenicity_GIN2_n30": "Mutagenicity",
    "Mutagenicity_GIN2_n35": "Mutagenicity",
    "Mutagenicity_GIN2_n40": "Mutagenicity",
    # same short name as the TabPFN game on this dataset
    "BikeSharing": "Bike",
    "Corrgroups60": "CG60",
    "IndependentLinear60": "IL60",
    "CommunitiesAndCrime": "Crime",
    "tabarena_diabetes130us": "Diabetes130US",
    "tabarena_qsar_biodeg": "QSAR Biodeg",
    "tabarena_bankruptcy": "Bankruptcy",
    "tabarena_students_dropout": "Students Dropout",
    "tabarena_anneal": "Anneal",
    "tabarena_coil2000": "Coil2000",
    "tabarena_mic": "Mic",
    "tabarena_aps_failure": "APS Failure",
    "tabarena_splice": "Splice",
    "tabarena_superconductivity": "Superconductivity",
    "tabarena_naticusdroid": "Naticusdroid",
    # abbreviated: the full name is wider than a panel of the five-column grids
    "tabarena_taiwanese_bankruptcy": "Taiwanese Bankr.",
}

# The datasets of the paper's dataset table, ordered by the number of players. The
# appendix grids draw exactly these, so a dataset is plotted if and only if the table
# lists it.
DATASET_TABLE_TREE_GAMES: list[str] = [
    "CaliforniaHousing",
    "BikeSharing",
    "AdultCensus",
    "BreastCancer",
    "tabarena_students_dropout",
    "tabarena_anneal",
    "tabarena_qsar_biodeg",
    "tabarena_diabetes130us",
    "Corrgroups60",
    "IndependentLinear60",
    "tabarena_splice",
    "tabarena_bankruptcy",
    "NHANESI",
    "tabarena_superconductivity",
    "tabarena_coil2000",
    "tabarena_naticusdroid",
    "tabarena_taiwanese_bankruptcy",
    "CommunitiesAndCrime",
    "tabarena_mic",
    "tabarena_aps_failure",
]
DATASET_TABLE_NON_TREE_GAMES: list[str] = [
    "BikeSharingTabPFN",
    "ImageClassifierViT16",
    "Mutagenicity_GIN2_n30",
]
# non-tree game -> the tree game it follows in the panel order (same or next-lower n)
_NON_TREE_AFTER: dict[str, str] = {
    "BikeSharingTabPFN": "BikeSharing",
    "ImageClassifierViT16": "AdultCensus",
    "Mutagenicity_GIN2_n30": "BreastCancer",
}


def dataset_table_games(non_tree: bool = True) -> list[str]:
    """Return the games of the dataset table in panel order.

    Args:
        non_tree: Whether to include the three non-tree games.

    Returns:
        The game ids ordered by the number of players, a tree game before the
        non-tree game of the same size.
    """
    games = list(DATASET_TABLE_TREE_GAMES)
    if non_tree:
        for game in DATASET_TABLE_NON_TREE_GAMES:
            games.insert(games.index(_NON_TREE_AFTER[game]) + 1, game)
    return games


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_main_games(summary_csv: Path, game_whitelist: list[str] | None) -> list[GameData]:
    """Load the order-2 games: ``summary_csv`` plus the non-tree games.

    The non-tree games are read from :data:`MODALITY_SUMMARY` if that file exists; a
    game that is already in ``summary_csv`` is not read a second time.

    Args:
        summary_csv: Order-2 summary of the tree games.
        game_whitelist: Games to keep; ``None`` keeps all.

    Returns:
        The games, sorted by number of players.
    """
    df = read_summary(summary_csv)
    if MODALITY_SUMMARY.exists():
        extra = pd.read_csv(MODALITY_SUMMARY)
        df = pd.concat([df, extra[~extra["game"].isin(df["game"])]], ignore_index=True)
    return games_from_frame(df, game_whitelist, source=str(summary_csv))


def _load_panels(summary_csv: Path, panels: list[Panel]) -> dict[Panel, GameData]:
    """Load the data of ``panels``; a panel without data is reported and left out."""
    loaded: dict[Panel, GameData] = {}
    for order in sorted({panel.order for panel in panels}):
        names = [panel.game for panel in panels if panel.order == order]
        if order == 2:
            games = load_main_games(summary_csv, names)
        elif (csv := higher_order_summary(order)).exists():
            games = load_games_from_csv(csv, names)
        else:
            games = []
        loaded.update({Panel(g.game_name, order): g for g in games})
    for panel in panels:
        if panel not in loaded:
            print(f"  ! no data for {panel.game} at k={panel.order}")
    return loaded


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def _panel_title(game_name: str, n_players: int) -> str:
    """Return the panel title ``"<Model> on <Dataset> ($n{=}<players>$)"``.

    A game without a :data:`GAME_MODEL` entry is titled ``"<Dataset> ($n{=}...$)"``.
    """
    dataset = GAME_DISPLAY.get(game_name, game_name)
    model = GAME_MODEL.get(game_name)
    tail = f"{dataset} ($n{{=}}{n_players}$)"
    return f"{model} on {tail}" if model else tail


def _exact_budget(n: int) -> float:
    """Return the budget 2**n at which every estimator is exact (inf for n >= 1000)."""
    return 2.0**n if n < 1000 else float("inf")


def _kernelshapiq_min_budget(n: int, order: int = 2) -> int:
    """Return the smallest budget that determines the KernelSHAP-IQ regression.

    The regression has one coefficient per coalition of size 1 to ``order`` and an
    intercept.
    """
    return 1 + sum(math.comb(n, size) for size in range(1, order + 1))


def _method_style(base: str, strategy: str) -> tuple[str, object, str | None]:
    """Return ``(colour, line style, marker)`` of a method's curve.

    Every method is drawn as one curve, so the colour identifies it and the marker is
    ``None`` for every ``strategy``. Baselines are grey and differ in line style.
    """
    if base in BASELINE_STYLES:
        color, linestyle = BASELINE_STYLES[base]
        return color, linestyle, None
    return SIQ_COLORS.get(base, "#333333"), "-", None


def _draw_game(
    ax,
    game: GameData,
    *,
    methods: set[str] | None = None,
    order: int = 2,
    title: str | None = None,
    best_strategy: dict[str, str] | None = None,
) -> set[str]:
    """Draw the NMSE-vs-budget curves of one game, each with a band of one SEM.

    Every Selection estimator is drawn at one sampling strategy. At orders 3 and 4 a
    curve averaged over fewer than :data:`MIN_INSTANCES` instances is reported and not
    drawn. No legend is drawn.

    Args:
        ax: Axes to draw on.
        game: Summary rows of the game.
        methods: Base methods to draw; ``None`` draws every method in the summary.
        order: Interaction order of the rows. It sets the KernelSHAP-IQ determinacy
            floor.
        title: Panel title; ``None`` uses :func:`_panel_title`.
        best_strategy: Further overrides of ``BEST_STRATEGY`` (base method -> strategy).

    Returns:
        The base methods that were drawn, for a legend shared by all panels.
    """
    df = game.df
    present: set[str] = set()
    strategy_of = {**BEST_STRATEGY, **(best_strategy or {})}
    min_instances = MIN_INSTANCES if order > 2 else 1
    for method in sorted(df["method"].unique(), key=parse_method_id):
        base, strategy = parse_method_id(method)
        if base in SKIP_METHODS:
            continue
        if methods is not None and base not in methods:
            continue
        if base in strategy_of and strategy != strategy_of[base]:
            continue
        sub = df[df["method"] == method].sort_values("budget")
        n_instances = int(sub["n_samples"].max())
        if n_instances < min_instances:
            print(
                f"  - {game.game_name} k={order}: {method} not drawn (< {min_instances} instances)"
            )
            continue
        budgets = sub["budget"].to_numpy(float)
        means = sub["mean_mse"].to_numpy(float)
        stds = sub["std_mse"].to_numpy(float)
        valid = np.isfinite(means) & np.isfinite(stds) & (budgets < _exact_budget(game.n_players))
        if base == "KernelSHAPIQ":
            valid &= budgets >= _kernelshapiq_min_budget(game.n_players, order)
        if not valid.any():
            continue
        budgets, means, stds = budgets[valid], means[valid], stds[valid]
        # The standard error uses the instance count of this method, because the methods
        # of a game can differ in the number of finished instances.
        se = stds / math.sqrt(max(n_instances, 1))
        color, linestyle, marker = _method_style(base, strategy)
        z = method_zorder(base)
        ax.plot(
            budgets,
            means,
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=CURVE_WIDTH,
            label="_nolegend_",
            zorder=z + 2.0,
        )
        ax.fill_between(
            budgets, means - se, means + se, color=color, alpha=0.12, linewidth=0, zorder=z + 1.0
        )
        present.add(base)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(
        _panel_title(game.game_name, game.n_players) if title is None else title,
        fontsize=TITLE_FONTSIZE,
        fontweight=W_REGULAR,
        fontfamily=FONT,
        pad=3,
    )
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=2)
    ax.grid(False)
    return present


def _legend_handles(present_bases: set[str], linewidth: float) -> tuple[list[Line2D], list[str]]:
    """Return the legend handles and labels of ``present_bases`` in legend order."""
    handles, labels = [], []
    for base in METHOD_ORDER:
        if base not in present_bases:
            continue
        color, linestyle, marker = _method_style(base, BEST_STRATEGY.get(base, "global"))
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                linestyle=linestyle,
                marker=marker,
                linewidth=linewidth,
            )
        )
        labels.append(METHOD_LABELS.get(base, base))
    return handles, labels


def fig_budget_nmse_grid(summary_csv: Path, output: Path) -> set[str]:
    """Draw the grid over :data:`PANELS` at the full text width.

    The budgets scale with the number of players, so every panel keeps its own x-range
    and the grid shares one label per axis. A panel without data keeps its frame and is
    marked "no data".

    Args:
        summary_csv: Order-2 summary of the tree games.
        output: Directory the figure is written to.

    Returns:
        The base methods that were drawn, for :func:`render_legend`.
    """
    loaded = _load_panels(summary_csv, PANELS)
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        fig, axes = plt.subplots(
            NROWS,
            NCOLS,
            figsize=(NCOLS * PANEL_WIDTH, NROWS * PANEL_HEIGHT),
            sharex=False,
            squeeze=False,
            gridspec_kw={
                "wspace": WSPACE,
                "hspace": HSPACE,
                "left": MARGIN_LEFT,
                "right": 1.0 - MARGIN_RIGHT,
                "bottom": MARGIN_BOTTOM,
                "top": 1.0 - MARGIN_TOP,
            },
        )
        present: set[str] = set()
        for idx, panel in enumerate(PANELS):
            row, col = divmod(idx, NCOLS)
            ax = axes[row][col]
            game = loaded.get(panel)
            if col == NCOLS - 1:
                ax.text(
                    1.05,
                    0.5,
                    f"$k{{=}}{panel.order}$",
                    transform=ax.transAxes,
                    rotation=270,
                    ha="left",
                    va="center",
                    fontsize=AXIS_LABEL_FONTSIZE + 2,
                    fontweight=W_SEMIBOLD,
                    fontfamily=FONT,
                )
            if game is None:
                ax.set_title(
                    GAME_DISPLAY.get(panel.game, panel.game) if row == 0 else "",
                    fontsize=TITLE_FONTSIZE,
                    fontweight=W_REGULAR,
                    fontfamily=FONT,
                    pad=3,
                )
                ax.text(
                    0.5,
                    0.5,
                    "no data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="#999999",
                    fontsize=TICK_FONTSIZE,
                    fontfamily=FONT,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            # only the top row is titled: a game keeps its column in every row
            title = _panel_title(panel.game, game.n_players) if row == 0 else ""
            present |= _draw_game(ax, game, methods=MAIN_METHODS, order=panel.order, title=title)
        fig.supxlabel(
            "Model Evaluations",
            y=0.01,
            fontsize=AXIS_LABEL_FONTSIZE,
            fontweight=W_SEMIBOLD,
            fontfamily=FONT,
        )
        fig.supylabel(
            "NMSE $\\pm$ SEM",
            x=0.008,
            fontsize=AXIS_LABEL_FONTSIZE,
            fontweight=W_SEMIBOLD,
            fontfamily=FONT,
        )
        apply_tick_style(*axes.flat, tick_label_fontsize=TICK_FONTSIZE)
        output.mkdir(parents=True, exist_ok=True)
        out = output / "budget_nmse_grid.pdf"
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=220)
        print(f"  grid -> {out}")
        plt.close(fig)
    return present


def render_legend(present_bases: set[str], output: Path) -> None:
    """Write the method legend as a strip with all entries in one row.

    Args:
        present_bases: Base methods to list.
        output: Directory the strip is written to.
    """
    handles, labels = _legend_handles(present_bases, CURVE_WIDTH)
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        legfig = plt.figure(figsize=(10.5, 0.32))
        legfig.legend(
            handles,
            labels,
            loc="center",
            ncol=max(1, len(handles)),
            frameon=False,
            handlelength=1.8,
            columnspacing=1.7,
            handletextpad=0.5,
            prop={"family": FONT, "weight": W_BOLD, "size": LEGEND_FONTSIZE},
        )
        output.mkdir(parents=True, exist_ok=True)
        out = output / "budget_nmse_legend.pdf"
        # The padding keeps the strip from touching the panel titles when it is
        # stacked above the grid.
        legfig.savefig(out, bbox_inches="tight", pad_inches=0.04)
        legfig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.04, dpi=220)
        print(f"  legend -> {out}")
        plt.close(legfig)


def main() -> None:
    """Write the main accuracy grid and its legend."""
    p = argparse.ArgumentParser(description="Main-paper NMSE-vs-budget grid and its legend.")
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
    present = fig_budget_nmse_grid(args.summary_csv, args.output)
    render_legend(present, args.output)
    print(f"Done -> {args.output}")


if __name__ == "__main__":
    main()

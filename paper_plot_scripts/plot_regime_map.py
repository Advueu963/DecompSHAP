r"""Where the decomposition applies: a tile map over (players, targets) per order.

Writes ``regime_map.pdf`` (+ ``.png``): one panel per interaction order k = 2, 3, 4 at
:data:`BUDGET` model evaluations.

Every panel has one column per game of the regime benchmark (ordered by its number of
players n) and one row per number of target interactions m. A tile's colour is how
many times more accurate the better side is at that budget, comparing the best Decomp
estimator with the best joint baseline (lowest mean MSE within each family; both are
scored on the same top-m targets, so the ratio needs no normalisation):

    green    Decomp more accurate        red      baseline more accurate
    white    on par                      grey     no data for one of the sides

The colour scale is logarithmic in the accuracy factor and runs through a near-white
midpoint, because the quantity is diverging: equal factors in favour of either side get
the same depth of colour. A (method, m, budget) cell counts only if all of its
instances x runs returned an estimate, so both sides average the same instances.

Reads ``<results-root>/benchmark_interaction_tradeoff{,_order3,_order4}/shards``, one
folder per order, each holding the six Decomp estimators (greedy pivots) and the joint
baselines on AdultCensus, BreastCancer, tabarena_diabetes130us, Corrgroups60, NHANESI
and CommunitiesAndCrime (n = 14 ... 101). One driver task writes one (game, method)
shard, with the driver's defaults of 10 explained instances, 3 runs and seed 0:

    for order in 2 3 4; do for task in $(seq 0 71); do
        uv run python experiments/benchmark_interaction_tradeoff.py --task-id $task \
            --order $order --pivot-selection greedy \
            --k-values 2 3 5 8 12 18 27 40 60 80 100 --budget-values 1000 5000 10000
    done; done

Usage:
    uv run python paper_plot_scripts/plot_regime_map.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "experiments" / "plot"))

import matplotlib.pyplot as plt  # noqa: E402
import scienceplots  # noqa: E402, F401  (registers the 'science' style)
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm  # noqa: E402
from plot_style import FONT, W_SEMIBOLD, setup_fonts  # noqa: E402

BUDGET: int = 5000               # model evaluations at which the tiles are compared
ORDERS: tuple[int, ...] = (2, 3, 4)
CLIP: float = 30.0               # accuracy factors beyond this take the end colour
GREEN, RED = "#1B7837", "#C62828"                # pole colours, also used for labels
# Colour stops per accuracy factor: par is near-white, a factor of 2 already carries a
# clear tint, 10 the pole colour, CLIP the darkest shade. Each factor is a colour-bar tick.
STOPS: tuple[tuple[float, str, str], ...] = (    # (factor, baseline-better, Decomp-better)
    (2.0, "#F2B8B0", "#A6DBA0"),
    (10.0, RED, GREEN),
    (CLIP, "#7F1010", "#00441B"),
)
PAR_COLOR: str = "#F7F7F7"
NO_DATA: str = "#E6E6E6"
FIGSIZE: tuple[float, float] = (6.0, 2.3)
TICK_FONTSIZE: float = 8.5


def _cmap() -> LinearSegmentedColormap:
    """Baseline better -> par -> Decomp better, with the stops placed on a log scale."""
    lim = np.log10(CLIP)
    pos = [np.log10(factor) / lim for factor, _, _ in STOPS]
    points = ([(0.5 - 0.5 * x, red) for x, (_, red, _) in zip(pos, STOPS)][::-1]
              + [(0.5, PAR_COLOR)]
              + [(0.5 + 0.5 * x, green) for x, (_, _, green) in zip(pos, STOPS)])
    return LinearSegmentedColormap.from_list("RdWtGn", points)


CMAP = _cmap()


def shard_dir(results_root: Path, order: int) -> Path:
    """The folder the regime benchmark driver writes its order-``order`` shards to."""
    suffix = "" if order == 2 else f"_order{order}"
    return results_root / f"benchmark_interaction_tradeoff{suffix}" / "shards"


def regime_cells(results_root: Path, order: int, budget: int = BUDGET) -> pd.DataFrame:
    """Best Decomp vs. best baseline MSE per (game, m) at ``budget``.

    Args:
        results_root: Folder holding the ``benchmark_interaction_tradeoff*`` results.
        order: Interaction order of the targets (2, 3 or 4).
        budget: Number of model evaluations.

    Returns:
        One row per (game, m) with the columns ``k, game, n, m, decomp, baseline,
        ratio``, where ``ratio = decomp / baseline`` (below 1: Decomp more accurate). A
        side without a finite result is NaN, and so is the ratio.

    Raises:
        SystemExit: If the order has no shards.
        ValueError: If a shard of another order is found in the folder.
    """
    # The driver keeps a ``<shard>.partial.json`` checkpoint next to an unfinished shard.
    paths = [path for path in sorted(shard_dir(results_root, order).glob("*.json"))
             if not path.name.endswith(".partial.json")]
    if not paths:
        raise SystemExit(f"no k={order} regime shards in {shard_dir(results_root, order)}")
    per_game: dict[str, dict] = {}
    for path in paths:
        shard = json.loads(path.read_text())
        if int(shard.get("order", 2)) != order:
            raise ValueError(f"{path}: order {shard.get('order')} shard in the k={order} dir")
        side = "baseline" if shard["is_baseline"] else "decomp"
        entry = per_game.setdefault(shard["game"], {"n": int(shard["n_players"]), "cells": {}})
        n_full = int(shard["n_runs"]) * int(shard["n_x_explains"])
        for m, cell in shard["results"].get(str(budget), {}).items():
            best = entry["cells"].setdefault(int(m), {})
            value = cell.get("mean_mse")
            if (value is not None and np.isfinite(value)
                    and int(cell.get("n_samples", n_full)) == n_full):
                best[side] = min(best.get(side, np.inf), float(value))
    rows = []
    for game, entry in per_game.items():
        for m, best in entry["cells"].items():
            decomp, baseline = best.get("decomp", np.nan), best.get("baseline", np.nan)
            ratio = decomp / baseline if baseline > 0 else np.nan
            rows.append({"k": order, "game": game, "n": entry["n"], "m": m,
                         "decomp": decomp, "baseline": baseline, "ratio": ratio})
    return pd.DataFrame(rows, columns=["k", "game", "n", "m", "decomp", "baseline", "ratio"])


def _draw_panel(ax, cells: pd.DataFrame, ns: list[int], ms: list[int]):
    """Draw one tile map over the shared (n columns, m rows) frame; returns its mesh."""
    edges_x, edges_y = np.arange(len(ns) + 1), np.arange(len(ms) + 1)
    ax.pcolormesh(edges_x, edges_y, np.zeros((len(ms), len(ns))), vmin=0, vmax=1,
                  cmap=ListedColormap([NO_DATA]), edgecolors="white", linewidth=1.2)
    pivot = cells.pivot(index="m", columns="n", values="ratio").reindex(index=ms, columns=ns)
    gain = -np.log10(pivot.to_numpy(float))          # > 0: Decomp more accurate
    lim = float(np.log10(CLIP))
    mesh = ax.pcolormesh(edges_x, edges_y, np.ma.masked_invalid(gain), cmap=CMAP,
                         norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim),
                         edgecolors="white", linewidth=1.2)
    ax.set_xticks(np.arange(len(ns)) + 0.5)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_yticks(np.arange(len(ms)) + 0.5)
    ax.set_yticklabels([str(m) for m in ms])
    ax.tick_params(axis="both", which="both", length=0, labelsize=TICK_FONTSIZE)
    ax.minorticks_off()
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    return mesh


def _colorbar(fig, mesh, box: tuple[float, float, float, float]) -> None:
    """The shared accuracy-factor scale with its two pole labels."""
    cax = fig.add_axes(box)
    marks = [np.log10(factor) for factor, _, _ in STOPS]
    names = [f"{factor:g}x" for factor, _, _ in STOPS]
    cbar = fig.colorbar(mesh, cax=cax, ticks=[-x for x in marks[::-1]] + [0.0] + marks)
    cbar.ax.set_yticklabels(names[::-1] + ["par"] + names, fontsize=8, fontfamily=FONT)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0)
    cbar.ax.minorticks_off()
    x = box[0] + box[2] / 2 + 0.006
    fig.text(x, box[1] + box[3] + 0.02, "Decomp\nbetter", ha="center", va="bottom",
             fontsize=8, color=GREEN, fontweight=W_SEMIBOLD, fontfamily=FONT)
    fig.text(x, box[1] - 0.02, "baseline\nbetter", ha="center", va="top", fontsize=8,
             color=RED, fontweight=W_SEMIBOLD, fontfamily=FONT)


def plot_regime_map(cells: dict[int, pd.DataFrame], output: Path) -> Path:
    """Draw one row of tile maps, one per order, and save it as ``regime_map``.

    Args:
        cells: ``{order: regime_cells(...)}`` for every order in :data:`ORDERS`.
        output: Directory the figure is written to.

    Returns:
        Path of the written PDF.
    """
    # All panels share the columns and rows that any order has data for.
    both = pd.concat(list(cells.values()), ignore_index=True)
    ns, ms = sorted(both.n.unique()), sorted(both.m.unique())
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        fig, axes = plt.subplots(1, len(ORDERS), figsize=FIGSIZE, sharey=True)
        for ax, order in zip(axes, ORDERS):
            mesh = _draw_panel(ax, cells[order], ns, ms)
            ax.set_title(f"$k{{=}}{order}$", fontsize=11, fontweight=W_SEMIBOLD,
                         fontfamily=FONT, pad=3)
        axes[0].set_ylabel("Number of targets $m$", fontsize=10, fontweight=W_SEMIBOLD,
                           fontfamily=FONT)
        fig.supxlabel("Number of Players $n$ (one column per dataset)", fontsize=10,
                      fontweight=W_SEMIBOLD, fontfamily=FONT)
        fig.tight_layout(w_pad=0.5, rect=(0, 0, 0.9, 1))
        _colorbar(fig, mesh, (0.915, 0.27, 0.016, 0.56))
        output.mkdir(parents=True, exist_ok=True)
        out = output / "regime_map.pdf"
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
        plt.close(fig)
    print(f"  figure -> {out}")
    return out


def main() -> None:
    """Parse the command line, print the tile statistics and write the figure."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-root", type=Path, default=_REPO / "results", metavar="DIR",
                   help="Folder holding benchmark_interaction_tradeoff{,_order3,_order4}.")
    p.add_argument("--output", type=Path, default=_REPO / "figures", metavar="DIR",
                   help="Directory the figure is written to.")
    p.add_argument("--table", action="store_true", help="Print the ratio tables.")
    args = p.parse_args()
    setup_fonts()
    cells = {order: regime_cells(args.results_root, order) for order in ORDERS}
    for order, sub in cells.items():
        r = sub.ratio.dropna()
        print(f"  k={order} @ {BUDGET}: {len(sub)} tiles, Decomp more accurate on "
              f"{int((r < 1).sum())}, baseline on {int((r > 1).sum())}, "
              f"no data on {int(sub.ratio.isna().sum())}")
        if args.table:
            print(sub.pivot(index="m", columns="n", values="ratio").sort_index(
                ascending=False).round(2).to_string())
    plot_regime_map(cells, args.output)


if __name__ == "__main__":
    main()

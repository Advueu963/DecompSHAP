r"""Greedy versus random pivot selection as a heat map over (n, m).

Writes ``pivot_heatmap.pdf`` (+ ``.png``) with two panels, NMSE and runtime. Each cell is
one dataset (row, n growing upward) at one number of target interactions m (column), and
shows

    ratio = greedy / random,

as a geometric mean over the Decomp estimators and the budgets. Green means greedy is
better (ratio < 1), red means random is better (ratio > 1), and the neutral midpoint
is a ratio of exactly 1. The colour scale is logarithmic and symmetric around 1, so
"twice as good" and "twice as bad" get the same intensity; every cell also prints its
ratio. The two panels have their own scales (the error ratios span a much wider range
than the runtime ratios), each with its own colour bar.

A ratio only enters a cell if both rules return a finite estimate on every explained
instance and repetition of that (estimator, budget): a rule that fails on some instances
would otherwise be averaged over a different subset than the other rule. The excluded
configurations are counted and printed, split by which rule was incomplete.

Reads ``<results-root>/benchmark_pivot_heatmap_{greedy,random}/shards``: the six Decomp
estimators under either pivot rule, with the driver's defaults of 10 explained
instances, 3 runs and seed 0. The games are those of the regime benchmark, except that
credit_g (n = 20) replaces AdultCensus (n = 14), whose 91 pairs leave the m = 100 column
empty:

    for rule in greedy random; do for game in 0 1 2 3 4 5; do for method in 0 1 2 3 4 5; do
        uv run python experiments/benchmark_interaction_tradeoff.py \
            --task-id $((12 * game + method)) --pivot-selection $rule \
            --games credit_g BreastCancer tabarena_diabetes130us Corrgroups60 NHANESI \
                CommunitiesAndCrime \
            --k-values 2 3 5 8 12 18 27 40 60 80 100 --budget-values 1000 5000 10000 \
            --results-dir results/benchmark_pivot_heatmap_$rule
    done; done; done

Usage:
    uv run python paper_plot_scripts/plot_pivot_heatmap.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "experiments" / "plot"))

import matplotlib.pyplot as plt  # noqa: E402
import scienceplots  # noqa: E402, F401  (registers the 'science' style)
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
from plot_style import FONT, W_SEMIBOLD, W_THIN, apply_tick_style, setup_fonts  # noqa: E402

FIGSIZE = (7.0, 2.05)
# Row labels where they differ from the game id; as in the main NMSE figure.
GAME_DISPLAY: dict[str, str] = {
    "credit_g": "CreditG",
    "tabarena_diabetes130us": "Diabetes130US",
    "Corrgroups60": "CG60",
    "CommunitiesAndCrime": "Crime",
}
# Green (greedy better) -> neutral at exactly 1 -> red (random better), as
# (position on the scale, colour). The scale leaves the neutral in a step: a ratio just
# below 1 is already tinted green and one just above already tinted red, so the sign of
# every cell is readable even where the effect is small; the depth then encodes its size.
CMAP_STOPS = [
    (0.0, "#00573F"), (0.22, "#009E73"), (0.497, "#CBE9DF"), (0.5, "#F3F3F1"),
    (0.503, "#F6C7C0"), (0.78, "#D9382B"), (1.0, "#7F1710"),
]
MISSING_COLOR = "#E4E4E4"         # (n, m) combinations that were not run
# Per panel: (title, colour-bar extent V so the scale runs 1/V .. V, colour-bar ticks).
PANELS = [
    ("NMSE", 20.0, [0.05, 0.2, 1, 5, 20]),
    ("Runtime", 2.0, [0.5, 0.7, 1, 1.4, 2]),
]
CELL_FONTSIZE = 5.6
WHITE_TEXT_FROM = 0.62            # |position on the colour scale| above which text is white


def _load(results_root: Path, rule: str) -> tuple[dict, dict[str, int]]:
    """Read the shards of one pivot rule.

    Returns:
        ``{(game, method, budget, m): (mean NMSE, mean runtime in s, complete)}`` and
        ``{game: n}``. ``complete`` is True when all ``n_runs * n_x_explains`` samples of
        the cell are finite.

    Raises:
        SystemExit: If the folder is empty or holds a shard of the other pivot rule.
    """
    shard_dir = results_root / f"benchmark_pivot_heatmap_{rule}" / "shards"
    # The driver keeps a ``<shard>.partial.json`` checkpoint next to an unfinished shard.
    paths = [path for path in sorted(shard_dir.glob("*.json"))
             if not path.name.endswith(".partial.json")]
    if not paths:
        raise SystemExit(f"no shards under {shard_dir}")
    cells: dict = {}
    players: dict[str, int] = {}
    for path in paths:
        shard = json.loads(path.read_text())
        # A shard filed under the wrong rule would compare a rule against itself.
        if shard.get("pivot_selection") != rule:
            raise SystemExit(f"{path}: pivot_selection={shard.get('pivot_selection')!r} "
                             f"in the {rule} directory")
        players[shard["game"]] = int(shard["n_players"])
        for budget, by_m in shard["results"].items():
            for m, c in by_m.items():
                cells[(shard["game"], shard["method"], int(budget), int(m))] = (
                    c["mean_nmse"], c["mean_time_s"],
                    c["n_samples"] == shard["n_runs"] * shard["n_x_explains"])
    return cells, players


def ratio_grids(results_root: Path) -> tuple[list[str], list[int], list[np.ndarray], dict]:
    """Compute the greedy/random ratio grids of both panels.

    Returns:
        The games (sorted by n), the m values, the [NMSE, runtime] grids of shape
        (games, m values) and ``{game: n}``. A grid entry is the geometric mean of
        greedy/random over the matched (estimator, budget) pairs of that (game, m); NaN
        where there is none.
    """
    greedy, players = _load(results_root, "greedy")
    random, _ = _load(results_root, "random")
    games = sorted(players, key=players.get)
    ms = sorted({key[3] for key in greedy})
    logs: dict = {}
    only_one = sorted({(k[0], k[1]) for k in set(greedy) ^ set(random)})
    if only_one:
        print(f"  WARNING: shards present under one rule only (left out): {only_one}")

    def usable(cell: tuple) -> bool:
        return bool(cell[2]) and all(np.isfinite(v) and v > 0 for v in cell[:2])

    count = dict(used=0, random_incomplete=0, greedy_incomplete=0, both_incomplete=0)
    for key in sorted(set(greedy) & set(random)):
        game, _method, _budget, m = key
        g_ok, r_ok = usable(greedy[key]), usable(random[key])
        count["used" if g_ok and r_ok else "both_incomplete" if not (g_ok or r_ok)
              else "random_incomplete" if g_ok else "greedy_incomplete"] += 1
        if not (g_ok and r_ok):
            continue
        for idx in (0, 1):
            logs.setdefault((idx, game, m), []).append(
                math.log(greedy[key][idx] / random[key][idx]))
    grids = []
    for idx in (0, 1):
        grid = np.full((len(games), len(ms)), np.nan)
        for i, game in enumerate(games):
            for j, m in enumerate(ms):
                if (idx, game, m) in logs:
                    grid[i, j] = math.exp(float(np.mean(logs[(idx, game, m)])))
        grids.append(grid)
    print(f"  configurations: {count}")
    return games, ms, grids, players


def _draw(ax, grid: np.ndarray, extent: float, cmap) -> object:
    norm = LogNorm(vmin=1 / extent, vmax=extent, clip=True)
    ax.set_facecolor(MISSING_COLOR)
    mesh = ax.pcolormesh(np.ma.masked_invalid(grid), cmap=cmap, norm=norm,
                         edgecolors="white", linewidth=1.0)
    for (i, j), value in np.ndenumerate(grid):
        if not np.isfinite(value):
            continue
        strength = abs(math.log(min(max(value, 1 / extent), extent)) / math.log(extent))
        ax.text(j + 0.5, i + 0.5, f"{value:.2f}", ha="center", va="center",
                fontsize=CELL_FONTSIZE, fontfamily=FONT,
                color="white" if strength > WHITE_TEXT_FROM else "#1A1A1A")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(which="both", length=0)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    return mesh


def main(results_root: Path, output_dir: Path) -> None:
    """Draw the figure from the two pivot arms under ``results_root`` into ``output_dir``."""
    setup_fonts()
    games, ms, grids, players = ratio_grids(results_root)
    cmap = LinearSegmentedColormap.from_list("greedy_random", CMAP_STOPS)
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
        for ax, grid, (title, extent, ticks) in zip(axes, grids, PANELS):
            mesh = _draw(ax, grid, extent, cmap)
            ax.set_title(title, fontsize=8.5, fontfamily=FONT, fontweight=W_SEMIBOLD, pad=4)
            ax.set_xticks(np.arange(len(ms)) + 0.5, [str(m) for m in ms])
            ax.set_xlabel("Number of target interactions  $m$", fontsize=8.5,
                          fontweight=W_SEMIBOLD, fontfamily=FONT)
            cbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.05, aspect=14)
            cbar.ax.yaxis.set_major_locator(FixedLocator(ticks))
            cbar.ax.yaxis.set_minor_locator(NullLocator())
            cbar.ax.set_yticklabels([f"{t:g}" for t in ticks])
            cbar.ax.tick_params(length=2, width=0.5, labelsize=6.0)
            cbar.outline.set_visible(False)
            cbar.ax.set_title("greedy /\nrandom", fontsize=5.6, fontfamily=FONT,
                              fontweight=W_SEMIBOLD, pad=3, linespacing=0.95)
            for label in cbar.ax.get_yticklabels():
                label.set_fontfamily(FONT)
                label.set_fontweight(W_THIN)
        axes[0].set_yticks(np.arange(len(games)) + 0.5,
                           [f"{GAME_DISPLAY.get(g, g)}  ($n{{=}}{players[g]}$)" for g in games])
        apply_tick_style(*axes, tick_label_fontsize=6.5)
        fig.tight_layout(pad=0.3, w_pad=1.2)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / "pivot_heatmap.pdf"
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=220)
        plt.close(fig)

    # Summary statistics of the two panels.
    for name, grid in zip(("NMSE", "runtime"), grids):
        vals = grid[np.isfinite(grid)]
        print(f"  {name} (all budgets): {vals.size} cells, greedy better in {(vals < 1).sum()}, "
              f"range {vals.min():.2f}-{vals.max():.2f}, "
              f"geometric mean {math.exp(np.log(vals).mean()):.2f}")
        for i, j in zip(*np.where(grid >= 1)):
            print(f"    random better: {games[i]} (n={players[games[i]]}) m={ms[j]} "
                  f"-> {grid[i, j]:.2f}")
    print(f"  pivot heatmap -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-root", type=Path, default=_REPO / "results", metavar="DIR",
                   help="Folder holding benchmark_pivot_heatmap_{greedy,random}.")
    p.add_argument("--output", type=Path, default=_REPO / "figures", metavar="DIR",
                   help="Directory the figure is written to.")
    a = p.parse_args()
    main(a.results_root, a.output)

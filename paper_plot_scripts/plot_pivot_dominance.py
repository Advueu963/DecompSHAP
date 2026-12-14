r"""Greedy versus random pivot selection in one panel of greedy/random ratios.

Writes ``pivot_dominance.pdf`` (+ ``.png``).

Both axes are dimensionless ratios greedy / random, runtime on x and MSE on y (log
scales), so all six regime datasets share one pair of axes and random pivots collapse to
the reference point (1, 1). For each dataset an L-shaped arrow leaves that point,
dropping in MSE and then moving left in runtime to the dataset's average operating
point (geometric mean over the Decomp estimators, budgets and target counts m), one leg
per metric. The faint cloud behind the arrows is one point per (dataset, estimator, m),
a geometric mean over the budgets, with the marker shape encoding the range of m; it
shows the distribution the arrows summarise. Colour encodes the dataset. Everything to
the lower left of (1, 1) is a strict Pareto win for greedy (faster and more accurate);
the green arrow marks that direction.

Reads the Decomp shards of ``<results-root>/benchmark_interaction_tradeoff/shards``
(greedy pivots) and ``<results-root>/benchmark_interaction_tradeoff_random/shards``
(random pivots): six Decomp estimators on AdultCensus, BreastCancer,
tabarena_diabetes130us, Corrgroups60, NHANESI and CommunitiesAndCrime, with the driver's
defaults of 10 explained instances, 3 runs and seed 0. The greedy folder is the full
regime benchmark (task ids 0-71, joint baselines included); the random folder repeats
the six Decomp tasks of every game:

    for task in $(seq 0 71); do
        uv run python experiments/benchmark_interaction_tradeoff.py --task-id $task \
            --pivot-selection greedy \
            --k-values 2 3 5 8 12 18 27 40 60 80 100 --budget-values 1000 5000 10000
    done
    for game in 0 1 2 3 4 5; do for method in 0 1 2 3 4 5; do
        uv run python experiments/benchmark_interaction_tradeoff.py \
            --task-id $((12 * game + method)) --pivot-selection random \
            --k-values 2 3 5 8 12 18 27 40 60 80 100 --budget-values 1000 5000 10000 \
            --results-dir results/benchmark_interaction_tradeoff_random
    done; done

Usage:
    uv run python paper_plot_scripts/plot_pivot_dominance.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the 'science' style)
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, LogLocator, NullFormatter

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "experiments" / "plot"))
from plot_style import (  # noqa: E402
    FONT,
    W_BOLD,
    W_SEMIBOLD,
    W_THIN,
    apply_tick_style,
    setup_fonts,
)

# (game id, number of players), in drawing and legend order.
GAMES = [("AdultCensus", 14), ("BreastCancer", 30), ("tabarena_diabetes130us", 47),
         ("Corrgroups60", 60), ("NHANESI", 79), ("CommunitiesAndCrime", 101)]
# Legend names where they differ from the game id; as in the main NMSE figure.
DISP = {
    "tabarena_diabetes130us": "Diabetes130US",
    "Corrgroups60": "CG60",
    "CommunitiesAndCrime": "Crime",
}
# (lowest m, highest m, marker, legend label): three ranges of the target count m.
MBINS = [(0, 8, "o", r"$m\leq 8$"), (9, 30, "^", r"$9\leq m\leq 30$"),
         (31, 10**9, "s", r"$m\geq 31$")]
XLIM, YLIM = (0.42, 1.18), (0.03, 2.4)
# Labelled runtime ratios: half and the same runtime as random pivots.
X_TICKS: dict[float, str] = {0.5: "1/2", 1.0: "1"}
FIGSIZE = (2.3, 2.0)


def _marker(m: int) -> str:
    for lo, hi, marker, _ in MBINS:
        if lo <= m <= hi:
            return marker
    return "o"


def _load(shard_dir: Path) -> dict:
    """Read the Decomp shards of one pivot rule.

    Returns:
        ``{game: {method: {(budget, m): (mean MSE, mean runtime in s)}}}``.
    """
    games: dict = {}
    for path in sorted(shard_dir.glob("*.json")):
        # The driver keeps a ``<shard>.partial.json`` checkpoint next to an unfinished shard.
        if path.name.endswith(".partial.json"):
            continue
        shard = json.loads(path.read_text())
        if shard["is_baseline"]:      # the joint baselines have no pivots
            continue
        cells = games.setdefault(shard["game"], {})
        for budget, by_m in shard["results"].items():
            for m, cell in by_m.items():
                cells.setdefault(shard["method"], {})[(int(budget), int(m))] = (
                    cell["mean_mse"], cell["mean_time_s"])
    return games


def _ratio(a, b):
    return (a / b) if (a and b and np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0) else None


def main(results_root: Path, output_dir: Path) -> None:
    """Draw the figure from the two pivot arms under ``results_root`` into ``output_dir``."""
    setup_fonts()
    greedy_dir = results_root / "benchmark_interaction_tradeoff" / "shards"
    random_dir = results_root / "benchmark_interaction_tradeoff_random" / "shards"
    greedy, random = _load(greedy_dir), _load(random_dir)
    if not greedy or not random:
        raise SystemExit(f"missing shards in {greedy_dir} or {random_dir}")

    cmap = plt.get_cmap("plasma")
    samples = np.linspace(0.0, 0.72, len(GAMES))
    color = {game: cmap(samples[i]) for i, (game, _) in enumerate(GAMES)}

    # Cloud: per (dataset, method, m) the geometric mean over the budgets. Arrow head:
    # per dataset the geometric mean over all matched (method, budget, m).
    points, arrow = [], {}
    for game, _n in GAMES:
        all_x, all_y = [], []
        for method in greedy.get(game, {}):
            if method not in random.get(game, {}):
                continue
            by_m: dict = {}
            for (budget, m), g_cell in greedy[game][method].items():
                r_cell = random[game][method].get((budget, m))
                if not r_cell:
                    continue
                rx, ry = _ratio(g_cell[1], r_cell[1]), _ratio(g_cell[0], r_cell[0])
                if rx and ry:
                    by_m.setdefault(m, [[], []])
                    by_m[m][0].append(math.log(rx))
                    by_m[m][1].append(math.log(ry))
                    all_x.append(math.log(rx))
                    all_y.append(math.log(ry))
            for m, (log_x, log_y) in by_m.items():
                points.append((math.exp(np.mean(log_x)), math.exp(np.mean(log_y)), game, m))
        arrow[game] = (math.exp(np.mean(all_x)), math.exp(np.mean(all_y)))

    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        fig, ax = plt.subplots(figsize=FIGSIZE)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(False)
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)

        # green below the y=1 line (greedy more accurate), red above (greedy worse)
        ax.axhspan(1, YLIM[1], color="#D55E00", alpha=0.05, zorder=0)
        ax.axhspan(YLIM[0], 1, color="#009E73", alpha=0.05, zorder=0)
        ax.axhline(1, color="#666", lw=0.8, ls="--", zorder=1)
        ax.axvline(1, color="#666", lw=0.8, ls="--", zorder=1)
        # reference: half the runtime of random pivots, drawn up to the baseline error
        ax.plot([0.5, 0.5], [YLIM[0], 1], color="#666", lw=0.6, ls=":", zorder=1)

        for x, y, game, m in points:
            ax.plot(x, y, _marker(m), ms=3.0, color=color[game], alpha=0.16,
                    mec="none", zorder=3)

        for game, _n in GAMES:
            x, y = arrow[game]
            col = color[game]
            ax.plot([1, 1], [1, y], color=col, lw=2.2, solid_capstyle="round", zorder=5)
            ax.annotate("", xy=(x, y), xytext=(1, y),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2,
                                        shrinkA=0, shrinkB=0), zorder=5)
            ax.plot(x, y, "o", ms=4, color=col, mec="white", mew=0.8, zorder=6)

        ax.plot(1, 1, marker="X", ms=8, mfc="#333", mec="white", mew=1.0, zorder=7)
        ax.text(0.96, 1.03, "random", fontsize=4, fontfamily=FONT,
                fontweight=W_SEMIBOLD, color="#333", ha="right", va="bottom")

        # dominance-direction indicator into the bottom-left corner
        ax.annotate("greedy\ndominates", xy=(0.025, 0.025), xytext=(0.235, 0.175),
                    xycoords="axes fraction", textcoords="axes fraction",
                    fontsize=5, color="#006B4F", fontweight=W_SEMIBOLD,
                    ha="left", va="bottom", linespacing=1.05,
                    arrowprops=dict(arrowstyle="-|>", color="#006B4F", lw=1.6,
                                    shrinkA=4, shrinkB=1))

        # runtime axis: labelled reference ratios; error axis: powers of ten plus one
        # labelled 0.5 mid-decade reference
        ax.xaxis.set_major_locator(FixedLocator(list(X_TICKS)))
        ax.xaxis.set_major_formatter(FixedFormatter(list(X_TICKS.values())))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=100))
        ax.yaxis.set_minor_formatter(
            FuncFormatter(lambda v, _: "0.5" if abs(v - 0.5) < 1e-9 else ""))

        ax.set_xlabel("Runtime ratio   greedy / random", fontsize=6,
                      fontweight=W_SEMIBOLD, fontfamily=FONT)
        ax.set_ylabel("MSE ratio   greedy / random", fontsize=6,
                      fontweight=W_SEMIBOLD, fontfamily=FONT)

        ds_handles = [plt.Line2D([], [], marker="o", ls="", ms=2, color=color[game],
                                 label=f"{DISP.get(game, game)} ($n{{=}}{n}$)")
                      for game, n in GAMES]
        m_handles = [plt.Line2D([], [], marker=marker, ls="", ms=2, color="#555", label=label)
                     for _, _, marker, label in MBINS]
        leg1 = ax.legend(handles=ds_handles, loc="upper left", ncol=2, frameon=False,
                         prop={"family": FONT, "weight": W_BOLD, "size": 3.5},
                         borderaxespad=0.3, handletextpad=0.25, labelspacing=0.2,
                         columnspacing=0.8)
        ax.add_artist(leg1)
        ax.legend(handles=m_handles, loc="lower right", bbox_to_anchor=(0.78, 0.02),
                  frameon=False, title="interactions $m$", alignment="left",
                  prop={"family": FONT, "weight": W_BOLD, "size": 4.0},
                  title_fontsize=5.0, borderaxespad=0.0, handletextpad=0.25, labelspacing=0.2)

        apply_tick_style(ax, tick_label_fontsize=6.5)
        # apply_tick_style only reaches the major labels; style the 0.5 minor label
        # the same way so the whole y-axis reads coherently.
        for lab in ax.get_yticklabels(minor=True):
            lab.set_fontfamily(FONT)
            lab.set_fontweight(W_THIN)
            lab.set_fontsize(6.5)

        fig.tight_layout(pad=0.2)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / "pivot_dominance.pdf"
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=220)
        plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results-root", type=Path, default=_REPO / "results", metavar="DIR",
                   help="Folder holding benchmark_interaction_tradeoff{,_random}.")
    p.add_argument("--output", type=Path, default=_REPO / "figures", metavar="DIR",
                   help="Directory the figure is written to.")
    a = p.parse_args()
    main(a.results_root, a.output)

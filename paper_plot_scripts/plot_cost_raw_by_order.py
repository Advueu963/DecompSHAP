"""Runtime and peak memory of the Decomp estimators and of the joint estimators they replace.

    cost_raw_by_order.pdf   2 x 3 grid
                            rows     runtime per 1,000 model evaluations, peak memory
                            columns  interaction order k = 2, 3, 4
                            x = number of players n

One colour per estimator family (:data:`FAMILIES`): the solid line is the Decomp estimator,
the dashed line the joint baseline it is paired with.

    Regression      Decomp-KernelSHAP, Decomp-LeverageSHAP   vs. KernelSHAP-IQ
    Monte Carlo     Decomp-MonteCarlo                        vs. SHAP-IQ restricted to the
                                                             targets (``SelectedSHAPIQ``)
    RegressionMSR   Decomp-RegressionMSR                     vs. ProxySHAP

A family with several Decomp estimators is drawn as their geometric mean. A curve ends at
the largest game its method completed; the only marker is a cross at the end of a baseline
curve where the Decomp estimator runs on larger games still. The costs are shown as they
are and not as ratios: a ratio exists only where the baseline finished, so it cannot show
that the Decomp estimators keep running where the baselines no longer do.

What a point is
    The mean over the explained instances at the game's largest non-exact budget (the
    largest grid budget below 2^n; 35,000 model evaluations for every game with n >= 16
    under the drivers' default grid). Runtime is divided by that budget (seconds per 1,000
    evaluations) so that the small games sit on the same scale; peak memory is left in MB.
    Games sharing an n are combined by their geometric mean. At orders 3 and 4 a point
    needs :data:`MIN_X` completed instances, so a baseline that ran out of time part-way
    still counts.

Reads (``--summary-csv`` and ``--shards-root`` select other locations)
    k=2     results/benchmark_budget_mse/summary.csv
    k=3,4   results/benchmark_higher_order_mse/order{3,4}/shards/*.json

Producing the data
    experiments/benchmark_budget_mse.py --strategies global per_target --include-selected
        followed by experiments/plot/aggregate_budget_mse.py (writes the summary)
    experiments/benchmark_higher_order_mse.py --order {3,4} --include-selected

    ``--include-selected`` adds SHAP-IQ and SVARM-IQ restricted to the targets, of which
    the figure reads ``SelectedSHAPIQ``. ``--strategies`` has to cover the best sampling
    strategy of every Decomp estimator (``BEST_STRATEGY`` of ``plot_budget_mse``); the
    higher-order driver runs each estimator at that strategy by itself. Runtime and
    memory are comparable only between methods measured on the same hardware (between
    two runs the cost of an unchanged estimator can differ by an order of magnitude), so
    the methods of a family, at best all methods of an order, should be timed in one run.

    uv run python paper_plot_scripts/plot_cost_raw_by_order.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parent
sys.path.insert(0, str(_CODE / "experiments" / "plot"))

import matplotlib.pyplot as plt  # noqa: E402
import scienceplots  # noqa: E402, F401  (registers the 'science' style)
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, ScalarFormatter  # noqa: E402
from plot_budget_mse import BEST_STRATEGY, SIQ_COLORS  # noqa: E402
from plot_style import (  # noqa: E402
    FONT,
    LINE_WIDTH,
    W_BOLD,
    W_SEMIBOLD,
    apply_tick_style,
    setup_fonts,
)


@dataclass(frozen=True)
class Family:
    """Decomp estimators drawn as one curve against the joint baseline they are paired with.

    Attributes:
        label: Legend entry.
        decomp: Base names of the Decomp estimators; the family's colour is that of the
            first one.
        baseline: Method id of the joint baseline.
    """

    label: str
    decomp: tuple[str, ...]
    baseline: str

    @property
    def color(self) -> str:
        """Colour of both curves of the family."""
        return SIQ_COLORS[self.decomp[0]]

    @property
    def decomp_ids(self) -> tuple[str, ...]:
        """Method ids of the Decomp estimators, each at its best sampling strategy."""
        return tuple(_method_id(base) for base in self.decomp)


def _method_id(base: str) -> str:
    """Method id of a Decomp estimator at its best strategy (``global`` carries no tag)."""
    strategy = BEST_STRATEGY.get(base, "global")
    return base if strategy == "global" else f"{base}@{strategy}"


# ============================ manual knobs ====================================
ORDERS: tuple[int, ...] = (2, 3, 4)
# The Monte Carlo baseline is SHAP-IQ restricted to the targets: the same coalitions and
# the same estimates of the targets, without the estimation of the non-target interactions.
# Plain SHAP-IQ computes all O(n^k) interactions, so its runtime measures the number of
# interactions and not the estimator; the Decomp estimators compute the targets only.
FAMILIES: list[Family] = [
    Family("Regression / KernelSHAP-IQ",
           ("SelectionKernelSHAP-set", "SelectionLeverageSHAP-set"), "KernelSHAPIQ"),
    Family("Monte Carlo / SHAP-IQ", ("SelectionMonteCarlo-set",), "SelectedSHAPIQ"),
    Family("RegressionMSR / ProxySHAP", ("SelectionProxySHAP-set",), "ProxySHAP"),
]
# (summary column at k=2, shard field at k>=3, row label)
METRICS: list[tuple[str, str, str]] = [
    ("mean_time_s", "time_s", "Runtime (s) per\n1,000 evaluations"),
    ("mean_peak_mb", "peak_mb", "Peak memory\n(MB)"),
]
PER_EVALUATION: set[str] = {"mean_time_s"}   # metrics divided by budget / 1000
MIN_X: int = 3                   # completed instances a higher-order point needs
MAX_N: int = 220                 # x-axis reach; larger games are not drawn
FIGSIZE: tuple[float, float] = (6.0, 3.2)
# Figure-fraction margins of the panel block; the x-label and the legend sit in "bottom".
MARGINS: dict[str, float] = {"left": 0.14, "right": 0.995, "top": 0.925, "bottom": 0.235,
                             "wspace": 0.07, "hspace": 0.13}
XLABEL_Y: float = 0.125          # figure fraction, centre of the x-label
LEGEND_Y: float = 0.1            # figure fraction, top edge of the legend
YLIM_PAD: float = 0.09           # log-span fraction of headroom above and below the data
XTICKS: list[int] = [10, 20, 50, 100, 200]
TICK_FONTSIZE: float = 9.5
CURVE_WIDTH: float = LINE_WIDTH * 0.75
BASELINE_DASH: tuple = (0, (2.2, 1.3))
CROSS_KW: dict = {"linestyle": "", "marker": "x", "markersize": 4.8, "markeredgewidth": 1.4}
# ==============================================================================

_DEFAULT_SUMMARY = _CODE / "results" / "benchmark_budget_mse" / "summary.csv"
_DEFAULT_SHARDS = _CODE / "results" / "benchmark_higher_order_mse"
_DEFAULT_OUTPUT = _CODE / "figures"
# White halo under the Decomp curves, so they stay readable where they cross a baseline.
_CURVE_HALO = [patheffects.withStroke(linewidth=CURVE_WIDTH + 0.9, foreground="white")]


# ----------------------------------------------------------------------------- data
def load_costs(shards_dir: Path) -> dict[tuple[str, str], dict]:
    """Read the shards of one higher-order run.

    Only runs that completed (no recorded exception) with a positive, finite runtime and
    peak memory are kept. A Decomp estimator that raises below its budget floor returns
    after almost no work, so its timing would make the decomposition look cheaper than
    it is. The instances of a (game, method) may be spread over several shard files.

    Args:
        shards_dir: Directory holding the ``*.json`` shards of one order.

    Returns:
        ``{(game, method): {"n": n_players, "x": {instance: {budget: {field: value}}}}}``
        with the shard fields of :data:`METRICS`.
    """
    fields = [field for _, field, _ in METRICS]
    out: dict[tuple[str, str], dict] = {}
    for path in sorted(shards_dir.glob("*.json")):
        try:
            shard = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if shard.get("skipped"):
            continue
        instances: dict[int, dict[int, dict[str, float]]] = {}
        for x_id, x_data in shard.get("x_explains", {}).items():
            per_budget: dict[int, dict[str, float]] = {}
            for budget, run in x_data.get("data", {}).items():
                if any(run.get("exceptions", [])):
                    continue
                values = {field: float(run.get(field, [math.nan])[0]) for field in fields}
                if all(math.isfinite(v) and v > 0 for v in values.values()):
                    per_budget[int(budget)] = values
            if per_budget:
                instances[int(x_id)] = per_budget
        if instances:
            entry = out.setdefault((shard["game"], shard["method"]),
                                   {"n": int(shard["n_players"]), "x": {}})
            entry["x"].update(instances)
    return out


def load_sources(summary_csv: Path, shards_root: Path) -> dict[int, object]:
    """Load one source per order.

    Args:
        summary_csv: Order-2 summary written by ``aggregate_budget_mse.py``.
        shards_root: Directory holding ``order{k}/shards`` for the higher orders.

    Returns:
        ``{order: source}``: the summary frame at order 2, the dict of
        :func:`load_costs` at the higher orders.

    Raises:
        FileNotFoundError: If the summary or a shard directory does not exist.
    """
    sources: dict[int, object] = {}
    for order in ORDERS:
        path = summary_csv if order == 2 else shards_root / f"order{order}" / "shards"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found (order {order}); the module docstring lists the runs "
                "that produce it.")
        sources[order] = pd.read_csv(path) if order == 2 else load_costs(path)
    return sources


def _reference_budget(grid, n: int) -> float | None:
    """Largest non-exact budget of a grid; ``None`` when every budget reaches 2^n."""
    grid = np.asarray(sorted({float(b) for b in grid}), dtype=float)
    if n < 1000:                                   # 2**n overflows a float beyond that
        grid = grid[grid < 2.0**n]
    return float(grid.max()) if grid.size else None


def _geometric_mean(values: list[float]) -> float:
    """Geometric mean; combines the games that share a number of players."""
    return values[0] if len(values) == 1 else float(np.exp(np.mean(np.log(values))))


def _points_order2(df: pd.DataFrame, method: str, column: str) -> dict[int, float]:
    """``{n: value}`` at each game's largest non-exact budget (order-2 summary frame)."""
    scale = column in PER_EVALUATION
    acc: dict[int, list[float]] = {}
    for _, sub in df.groupby("game", sort=False):
        n = int(sub["n_players"].iloc[0])
        if n > MAX_N:
            continue
        ref = _reference_budget(sub["budget"].to_numpy(float), n)
        if ref is None:
            continue
        row = sub[(sub["method"] == method) & (sub["budget"] == ref)]
        if row.empty:
            continue
        value = float(row[column].iloc[0]) / (ref / 1000.0 if scale else 1.0)
        if math.isfinite(value) and value > 0:
            acc.setdefault(n, []).append(value)
    return {n: _geometric_mean(v) for n, v in acc.items()}


def _points_higher(costs: dict, method: str, field: str, column: str) -> dict[int, float]:
    """``{n: value}`` at each game's largest non-exact budget (higher-order cost dicts)."""
    scale = column in PER_EVALUATION
    grids: dict[str, set[int]] = {}
    sizes: dict[str, int] = {}
    for (game, _), entry in costs.items():
        grids.setdefault(game, set()).update(b for x in entry["x"].values() for b in x)
        sizes[game] = entry["n"]
    game_budget = {game: _reference_budget(grid, sizes[game]) for game, grid in grids.items()}
    acc: dict[int, list[float]] = {}
    for (game, m), entry in costs.items():
        if m != method or entry["n"] > MAX_N:
            continue
        ref = game_budget[game]
        if ref is None:
            continue
        ref = int(ref)
        values = [x[ref][field] for x in entry["x"].values() if ref in x]
        if len(values) >= MIN_X:
            acc.setdefault(entry["n"], []).append(
                float(np.mean(values)) / (ref / 1000.0 if scale else 1.0))
    return {n: _geometric_mean(v) for n, v in acc.items()}


def method_points(source, order: int, method: str,
                  metric: tuple[str, str, str]) -> dict[int, float]:
    """``{n: cost}`` of one method at one order."""
    column, field, _ = metric
    if order == 2:
        return _points_order2(source, method, column)
    return _points_higher(source, method, field, column)


def family_curves(source, order: int, family: Family,
                  metric: tuple[str, str, str]) -> tuple[dict[int, float], dict[int, float]]:
    """``(decomp, baseline)`` curves of a family; Decomp = geometric mean of its members."""
    members = [method_points(source, order, method, metric) for method in family.decomp_ids]
    decomp = {
        n: float(np.exp(np.mean([math.log(m[n]) for m in members if n in m])))
        for n in sorted(set().union(*members))
    }
    return decomp, method_points(source, order, family.baseline, metric)


def end_gap(decomp: dict[int, float], baseline: dict[int, float]) -> dict | None:
    """Where the baseline curve ends and how many times cheaper the Decomp estimator is there."""
    both = sorted(set(decomp) & set(baseline))
    if not both:
        return None
    n = both[-1]
    return {"n": n, "decomp": decomp[n], "baseline": baseline[n],
            "factor": baseline[n] / decomp[n], "stops": n < max(decomp)}


# -------------------------------------------------------------------------- drawing
def plot(sources: dict[int, object], output: Path) -> Path:
    """Render the metrics x orders grid with one shared legend below.

    Args:
        sources: ``{order: source}`` of :func:`load_sources`.
        output: Directory the PDF and PNG are written to (created if missing).

    Returns:
        Path of the PDF.
    """
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        fig, axes = plt.subplots(len(METRICS), len(ORDERS), figsize=FIGSIZE, sharex=True,
                                 sharey="row", squeeze=False)
        fig.subplots_adjust(**MARGINS)
        for r, metric in enumerate(METRICS):
            row_values: list[float] = []
            for c, order in enumerate(ORDERS):
                ax = axes[r, c]
                for family in FAMILIES:
                    decomp, baseline = family_curves(sources[order], order, family, metric)
                    for curve, dashed in ((baseline, True), (decomp, False)):
                        ns = sorted(curve)
                        ax.plot(ns, [curve[n] for n in ns], color=family.color,
                                linewidth=CURVE_WIDTH, dash_capstyle="butt",
                                linestyle=BASELINE_DASH if dashed else "-",
                                zorder=2.0 if dashed else 3.0,
                                path_effects=None if dashed else _CURVE_HALO)
                        row_values.extend(curve.values())
                    gap = end_gap(decomp, baseline)
                    if gap is None:
                        print(f"  ! k={order} {family.label} ({metric[1]}): "
                              "baseline never completes")
                        continue
                    if gap["stops"]:
                        ax.plot([gap["n"]], [gap["baseline"]], color=family.color, zorder=4.5,
                                **CROSS_KW)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.grid(False)
                if r == 0:
                    ax.set_title(f"Order $k{{=}}{order}$", fontsize=10.5,
                                 fontweight=W_SEMIBOLD, fontfamily=FONT, pad=3)
            lo, hi = min(row_values), max(row_values)
            pad = (hi / lo) ** YLIM_PAD
            axes[r, 0].set_ylim(lo / pad, hi * pad)
            axes[r, 0].set_ylabel(metric[2], fontsize=10, fontweight=W_SEMIBOLD,
                                  fontfamily=FONT, linespacing=1.05)
        axes[0, 0].set_xlim(7, MAX_N * 1.08)
        apply_tick_style(*axes.flat, tick_label_fontsize=TICK_FONTSIZE)
        for ax in axes.flat:
            ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=2)
            ax.xaxis.set_major_locator(FixedLocator(XTICKS))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
            ax.yaxis.set_minor_formatter(NullFormatter())

        panels_mid = (MARGINS["left"] + MARGINS["right"]) / 2
        fig.text(panels_mid, XLABEL_Y, "Number of Players $n$", ha="center", va="center",
                 fontsize=10, fontweight=W_SEMIBOLD, fontfamily=FONT)
        family_handles = [Line2D([], [], color=f.color, linewidth=CURVE_WIDTH) for f in FAMILIES]
        style_handles = [
            Line2D([], [], color="#333333", linewidth=CURVE_WIDTH),
            Line2D([], [], color="#333333", linewidth=CURVE_WIDTH, linestyle=BASELINE_DASH),
            Line2D([], [], color="#333333", **CROSS_KW),
        ]
        handles = family_handles + style_handles
        names = [f.label for f in FAMILIES] + [
            "Decomp (ours)", "joint baseline", "baseline's largest game"]
        column_first = [0, 3, 1, 4, 2, 5]      # legend fills columns: families on top
        leg = fig.legend([handles[i] for i in column_first], [names[i] for i in column_first],
                         loc="upper center", bbox_to_anchor=(0.5, LEGEND_Y), ncol=3,
                         frameon=False, handlelength=2.0, columnspacing=1.4,
                         handletextpad=0.5, borderaxespad=0.0, labelspacing=0.25,
                         prop={"family": FONT, "weight": W_BOLD, "size": 8.5})
        output.mkdir(parents=True, exist_ok=True)
        out = output / "cost_raw_by_order.pdf"
        save_kw = {"bbox_inches": "tight", "pad_inches": 0.02, "bbox_extra_artists": [leg]}
        fig.savefig(out, **save_kw)
        fig.savefig(out.with_suffix(".png"), dpi=220, **save_kw)
        print(f"  figure -> {out}")
        plt.close(fig)
    return out


def print_table(sources: dict[int, object]) -> None:
    """Print where every baseline curve ends and the gap to the Decomp estimator there."""
    for metric in METRICS:
        print(f"\n=== {metric[2].replace(chr(10), ' ')}")
        for order in ORDERS:
            for family in FAMILIES:
                decomp, baseline = family_curves(sources[order], order, family, metric)
                gap = end_gap(decomp, baseline)
                if gap is None:
                    print(f"  k={order} {family.label:28s} baseline never completes")
                    continue
                print(f"  k={order} {family.label:28s} baseline to n={gap['n']:3d}, Decomp to "
                      f"n={max(decomp):3d}: {gap['baseline']:9.3g} vs {gap['decomp']:8.3g}"
                      f"  -> {gap['factor']:6.1f}x   Decomp range "
                      f"{min(decomp.values()):.3g}-{max(decomp.values()):.3g}")


def main() -> None:
    """Parse the command line and draw the figure."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--summary-csv", type=Path, default=_DEFAULT_SUMMARY, metavar="FILE",
                   help="Order-2 summary of the main benchmark.")
    p.add_argument("--shards-root", type=Path, default=_DEFAULT_SHARDS, metavar="DIR",
                   help="Directory holding order3/shards and order4/shards.")
    p.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT, metavar="DIR")
    p.add_argument("--table", action="store_true",
                   help="Print where each baseline ends and its cost gap there.")
    args = p.parse_args()
    setup_fonts()
    sources = load_sources(args.summary_csv, args.shards_root)
    if args.table:
        print_table(sources)
    plot(sources, args.output)


if __name__ == "__main__":
    main()

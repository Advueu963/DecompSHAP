"""Best Decomp estimator vs. best joint baseline across orders and target rules.

    gap_ratio_by_order.pdf  one panel per budget; x = interaction order k, y = median
                            NMSE of the best joint baseline divided by the median NMSE
                            of the best Decomp estimator (above 1: Decomp is more
                            accurate), one line per target rule
    gap_by_order_grid.pdf   budgets (rows) x target rules (columns): the two medians
                            themselves, the single datasets as faint dots, and above
                            each order the number of datasets on which the best Decomp
                            estimator is the more accurate one

Target rules: the ten largest order-k interactions of the instance (top-10), ten drawn
uniformly from the non-zero ones (random), and five of the top-10 plus five drawn
uniformly (mixed). "Best" is the lowest mean NMSE within the family at the budget-grid
point nearest the budget; a method counts only if that point is within a factor
:data:`BUDGET_TOLERANCE` of it, and the budget is capped at 2**n / 4. Every rule is
normalised by the mean squared ground truth of the instance's top-10, so the three
share one error scale (the random targets' own energy is a few percent of it, which
would reward predicting zero).

Reads
    k=2, top-10      results/benchmark_budget_mse/summary.csv
                     (experiments/benchmark_budget_mse.py)
    everything else  results/benchmark_target_rules/order<k>/<rule>/{shards,targets}
                     (experiments/benchmark_target_rules.py, instances 0-2)

    uv run python paper_plot_scripts/plot_gap_by_order.py [--table]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parent
sys.path.insert(0, str(_CODE / "experiments" / "plot"))
sys.path.insert(0, str(_HERE))

import matplotlib.pyplot as plt  # noqa: E402
import scienceplots  # noqa: E402, F401  (registers the 'science' style)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

from plot_budget_mse import (  # noqa: E402
    BASELINE_STYLES,
    BEST_STRATEGY,
    SKIP_METHODS,
    parse_method_id,
)
from plot_NMSE_selection import (  # noqa: E402
    _exact_budget,
    _kernelshapiq_min_budget,
    load_main_games,
)
from plot_sii_grid import GRID_GAMES  # noqa: E402
from plot_style import (  # noqa: E402
    FONT,
    LINE_WIDTH,
    W_BOLD,
    W_SEMIBOLD,
    apply_tick_style,
    setup_fonts,
)

# ============================ manual knobs ====================================
# The six datasets of the regime map, so both main-text figures share one dataset set.
GAP_GAMES: tuple[str, ...] = (
    "AdultCensus", "BreastCancer", "tabarena_diabetes130us", "Corrgroups60", "NHANESI",
    "CommunitiesAndCrime",
)
INSTANCES: tuple[str, ...] = ("0", "1", "2")     # explained instances of the target-rule runs
BUDGETS: tuple[int, ...] = (1000, 5000, 10000)
BUDGET_TOLERANCE: float = 1.5    # a run counts for a budget if within this factor of it
ORDERS: tuple[int, ...] = (2, 3, 4)
TARGETS: tuple[str, ...] = ("top", "random", "mixed")
TARGET_TITLE: dict[str, str] = {
    "top": "Top-10 targets", "random": "Random targets", "mixed": "Mixed targets",
}
# Not part of "best" at order 2: ShaplEIG is capped at 500 evaluations and n <= 32, and
# PolySHAP has no counterpart at the higher orders.
EXCLUDED: frozenset[str] = frozenset({
    "SelectionCentralShaplEIG-set", "SelectionShaplEIG-set",
    "SelectionPolySHAP-deg3-set", "SelectionPolySHAP-set",
})
# Same pair in every "who is better" figure: green = Decomp, red = joint baseline.
DECOMP_COLOR, BASELINE_COLOR = "#1B7837", "#C62828"
# Ratio figure: one line per target rule. Hue, marker and line style all differ, so the
# rules stay apart without colour; the hues are not method colours (no method is drawn).
TARGET_STYLE: dict[str, tuple[str, str, object]] = {
    "top":    ("#4A35C8", "o", "-"),
    "random": ("#B5367A", "s", (0, (4, 2))),
    "mixed":  ("#D96A1F", "^", (0, (1, 1.5))),
}
RATIO_FIGSIZE: tuple[float, float] = (6.0, 2.1)
RATIO_YLIM: tuple[float, float] = (0.4, 1500.0)
RATIO_YTICKS: list[float] = [1, 10, 100, 1000]
GRID_FIGSIZE: tuple[float, float] = (6.0, 5.2)
YLIM: tuple[float, float] = (1e-5, 12.0)
YTICKS: list[float] = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
TICK_FONTSIZE: float = 9.5
# ==============================================================================

_DEFAULT_SUMMARY = _CODE / "results" / "benchmark_budget_mse" / "summary.csv"
_DEFAULT_RULES = _CODE / "results" / "benchmark_target_rules"
_DEFAULT_OUTPUT = _CODE / "figures"


def _within(budget: float, reference: float) -> bool:
    return abs(math.log(budget / reference)) <= math.log(BUDGET_TOLERANCE)


def _paper_top_cells(summary_csv: Path, budget: float) -> list[dict]:
    """Order-2 top-10 cells from the main benchmark, at each method's best strategy.

    Same filters as the accuracy figures: skipped methods, the exact 2**n budget and
    the undetermined KernelSHAP-IQ range are dropped.
    """
    rows = []
    for game in load_main_games(summary_csv, game_whitelist=GRID_GAMES):
        if game.game_name not in GAP_GAMES:
            continue
        reference = min(float(budget), 2.0 ** game.n_players / 4)
        cell: dict = {"n": game.n_players}
        for method in game.df["method"].unique():
            base, strategy = parse_method_id(method)
            if base in SKIP_METHODS or method in SKIP_METHODS or base in EXCLUDED:
                continue
            if base in BEST_STRATEGY and strategy != BEST_STRATEGY[base]:
                continue
            sub = game.df[game.df["method"] == method].sort_values("budget")
            b = sub["budget"].to_numpy(float)
            mu = sub["mean_mse"].to_numpy(float)
            ok = np.isfinite(mu) & (mu > 0) & (b < _exact_budget(game.n_players))
            if base == "KernelSHAPIQ":
                ok &= b >= _kernelshapiq_min_budget(game.n_players, 2)
            if not ok.any():
                continue
            b, mu = b[ok], mu[ok]
            i = int(np.argmin(np.abs(np.log(b / reference))))
            side = "baseline" if base in BASELINE_STYLES else "decomp"
            if _within(b[i], reference) and mu[i] < cell.get(side, math.inf):
                cell[side], cell[f"best_{side}"] = float(mu[i]), base
        if "decomp" in cell and "baseline" in cell:
            rows.append({"k": 2, "targets": "top", "budget": int(budget),
                         "game": game.game_name, **cell})
    return rows


def _rule_runs(rule_dir: Path) -> dict[tuple[str, str], dict]:
    """``{(game, method): {"n": n_players, "x": {instance: {budget: NMSE}}}}`` of one rule.

    A shard stores the plain MSE over the rule's targets; ``targets/<game>_<x>.json``
    holds the instance's top-10 energy it is divided by. Whole-game and per-instance
    shards share the schema and are merged on the instance id.
    """
    energy: dict[tuple[str, str], float] = {}
    for path in sorted((rule_dir / "targets").glob("*.json")):
        info = json.loads(path.read_text())
        energy[info["game"], str(info["x_id"])] = float(info["top10_energy"])
    runs: dict[tuple[str, str], dict] = {}
    for path in sorted((rule_dir / "shards").glob("*.json")):
        shard = json.loads(path.read_text())
        if shard.get("skipped", False) or shard["game"] not in GAP_GAMES:
            continue
        entry = runs.setdefault((shard["game"], shard["method"]),
                                {"n": int(shard["n_players"]), "x": {}})
        for x_id, block in shard.get("x_explains", {}).items():
            denom = energy.get((shard["game"], x_id))
            if x_id not in INSTANCES or not denom:
                continue
            for budget, data in block.get("data", {}).items():
                errors = data.get("errors", [])
                if errors and all(e is not None and np.isfinite(float(e)) for e in errors):
                    entry["x"].setdefault(x_id, {})[budget] = float(np.mean(errors)) / denom
    return runs


def _rule_cells(rules_root: Path, order: int, targets: str, budget: float) -> list[dict]:
    """Best Decomp vs. best baseline per dataset for one (order, target rule, budget)."""
    per_game: dict[str, dict] = {}
    runs = _rule_runs(rules_root / f"order{order}" / targets)
    for (game, method), entry in runs.items():
        reference = min(float(budget), 2.0 ** entry["n"] / 4)
        values = []
        for by_budget in entry["x"].values():
            nearest = min(by_budget, key=lambda b: abs(math.log(float(b) / reference)))
            if _within(float(nearest), reference):
                values.append(by_budget[nearest])
        if not values:
            continue
        side = "decomp" if method.startswith("Selection") else "baseline"
        cell = per_game.setdefault(game, {"n": entry["n"]})
        value = float(np.mean(values))
        if value < cell.get(side, math.inf):
            cell[side], cell[f"best_{side}"] = value, method
    return [{"k": order, "targets": targets, "budget": int(budget), "game": game, **cell}
            for game, cell in per_game.items() if "decomp" in cell and "baseline" in cell]


def cell_table(summary_csv: Path, rules_root: Path) -> pd.DataFrame:
    """One row per (order, target rule, budget, dataset): best Decomp and best baseline."""
    rows: list[dict] = []
    for budget in BUDGETS:
        for targets in TARGETS:
            for order in ORDERS:
                if order == 2 and targets == "top":
                    rows += _paper_top_cells(summary_csv, budget)
                else:
                    rows += _rule_cells(rules_root, order, targets, budget)
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Medians and wins per (budget, target rule, order)."""
    grouped = table.assign(win=table.decomp < table.baseline).groupby(
        ["budget", "targets", "k"])
    return grouped.agg(decomp=("decomp", "median"), baseline=("baseline", "median"),
                       wins=("win", "sum"), games=("win", "size")).reset_index()


def _draw_panel(ax, table: pd.DataFrame, summary: pd.DataFrame) -> None:
    """One (budget, target rule) panel: per-dataset dots, the two medians, the wins."""
    lo, hi = YLIM
    xs = np.array(ORDERS, float)
    for side, color, shift in (("baseline", BASELINE_COLOR, 0.07),
                               ("decomp", DECOMP_COLOR, -0.07)):
        ax.scatter(table.k + shift, table[side].clip(lower=lo * 1.3, upper=hi / 1.3), s=7,
                   color=color, alpha=0.28, linewidths=0, zorder=2)
        med = summary.set_index("k")[side].reindex(ORDERS).to_numpy(float)
        ax.plot(xs, med, color=color, linewidth=LINE_WIDTH,
                linestyle="-" if side == "decomp" else (0, (4, 2)), marker="o",
                markersize=5, markerfacecolor=color, markeredgecolor="white",
                markeredgewidth=0.9, zorder=4)
    for row in summary.itertuples():
        top = max(row.decomp, row.baseline)
        ax.text(row.k, top * 2.0, f"{int(row.wins)}/{int(row.games)}",
                ha="center", va="bottom", fontsize=8.5, fontfamily=FONT,
                color=DECOMP_COLOR if row.decomp < row.baseline else BASELINE_COLOR,
                fontweight=W_SEMIBOLD, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.set_xlim(ORDERS[0] - 0.4, ORDERS[-1] + 0.4)
    ax.grid(False)


def _finish(fig, axes, output: Path, name: str, legend_y: float) -> Path:
    apply_tick_style(*axes.flat, tick_label_fontsize=TICK_FONTSIZE)
    for ax in axes.flat:
        ax.set_xticks(list(ORDERS))
        ax.set_xticklabels([f"$k{{=}}{k}$" for k in ORDERS])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
        ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=2)
        ax.yaxis.set_major_locator(FixedLocator(YTICKS))
        ax.yaxis.set_minor_formatter(NullFormatter())
    handles = [
        Line2D([], [], color=DECOMP_COLOR, linewidth=LINE_WIDTH, marker="o", markersize=5,
               markeredgecolor="white"),
        Line2D([], [], color=BASELINE_COLOR, linewidth=LINE_WIDTH, linestyle=(0, (4, 2)),
               marker="o", markersize=5, markeredgecolor="white"),
        Line2D([], [], linestyle="", marker="o", markersize=3, color="#888888", alpha=0.6),
        Line2D([], [], linestyle="", marker="$5/6$", markersize=13, color=DECOMP_COLOR),
    ]
    labels = ["best Decomp (median)", "best baseline (median)", "single dataset",
              "datasets won by Decomp"]
    leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, legend_y),
                     ncol=4, frameon=False, handlelength=2.0, columnspacing=1.1,
                     handletextpad=0.5, prop={"family": FONT, "weight": W_BOLD, "size": 8.5})
    output.mkdir(parents=True, exist_ok=True)
    out = output / f"{name}.pdf"
    save_kw = dict(bbox_inches="tight", bbox_extra_artists=[leg])
    fig.savefig(out, **save_kw)
    fig.savefig(out.with_suffix(".png"), dpi=220, **save_kw)
    print(f"  figure -> {out}")
    plt.close(fig)
    return out


def plot_ratio(table: pd.DataFrame, output: Path) -> Path:
    """Baseline/Decomp ratio of the median NMSEs against the order."""
    summary = summarise(table)
    summary["ratio"] = summary.baseline / summary.decomp
    lo, hi = RATIO_YLIM
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        fig, axes = plt.subplots(1, len(BUDGETS), figsize=RATIO_FIGSIZE, sharey=True,
                                 squeeze=False)
        for ax, budget in zip(axes[0], BUDGETS):
            ax.axhspan(1.0, hi, color=DECOMP_COLOR, alpha=0.06, linewidth=0, zorder=0)
            ax.axhspan(lo, 1.0, color=BASELINE_COLOR, alpha=0.07, linewidth=0,
                       zorder=0)
            ax.axhline(1.0, color="#000000", linestyle=(0, (4, 3)), linewidth=0.8, zorder=1)
            for targets in TARGETS:
                color, marker, style = TARGET_STYLE[targets]
                sub = summary[(summary.budget == budget) & (summary.targets == targets)]
                y = sub.set_index("k").ratio.reindex(ORDERS).to_numpy(float)
                ax.plot(ORDERS, np.clip(y, lo * 1.1, hi / 1.1), color=color, linestyle=style,
                        linewidth=LINE_WIDTH, marker=marker, markersize=5.5,
                        markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.9,
                        zorder=3)
            ax.set_yscale("log")
            ax.set_ylim(lo, hi)
            ax.set_xlim(ORDERS[0] - 0.35, ORDERS[-1] + 0.35)
            ax.set_title(f"{budget:,} evaluations", fontsize=10.5, fontweight=W_SEMIBOLD,
                         fontfamily=FONT, pad=3)
            ax.grid(False)
        axes[0, 0].set_ylabel("NMSE ratio\nbaseline / Decomp", fontsize=10,
                              fontweight=W_SEMIBOLD, fontfamily=FONT)
        # region words in the last panel: its lines leave both corners free
        last = axes[0, -1]
        last.text(0.04, 0.95, "Decomp better", transform=last.transAxes, ha="left",
                  va="top", fontsize=9, color=DECOMP_COLOR, fontweight=W_SEMIBOLD,
                  fontfamily=FONT)
        last.text(0.96, 0.025, "baseline better", transform=last.transAxes, ha="right",
                  va="bottom", fontsize=9, color=BASELINE_COLOR,
                  fontweight=W_SEMIBOLD, fontfamily=FONT)
        fig.tight_layout(w_pad=0.6)
        apply_tick_style(*axes.flat, tick_label_fontsize=TICK_FONTSIZE)
        for ax in axes.flat:
            ax.set_xticks(list(ORDERS))
            ax.set_xticklabels([f"$k{{=}}{k}$" for k in ORDERS])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="x", which="minor", length=0)
            ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=2)
            ax.yaxis.set_major_locator(FixedLocator(RATIO_YTICKS))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        handles = [Line2D([], [], color=c, linestyle=ls, linewidth=LINE_WIDTH, marker=m,
                          markersize=5.5, markeredgecolor="white")
                   for c, m, ls in (TARGET_STYLE[t] for t in TARGETS)]
        leg = fig.legend(handles, [TARGET_TITLE[t] for t in TARGETS], loc="upper center",
                         bbox_to_anchor=(0.54, 0.04), ncol=len(TARGETS), frameon=False,
                         handlelength=2.6, columnspacing=1.6, handletextpad=0.5,
                         prop={"family": FONT, "weight": W_BOLD, "size": 9})
        output.mkdir(parents=True, exist_ok=True)
        out = output / "gap_ratio_by_order.pdf"
        save_kw = dict(bbox_inches="tight", bbox_extra_artists=[leg])
        fig.savefig(out, **save_kw)
        fig.savefig(out.with_suffix(".png"), dpi=220, **save_kw)
        print(f"  figure -> {out}")
        plt.close(fig)
    return out


def plot_grid(table: pd.DataFrame, output: Path) -> Path:
    """Budgets (rows) x target rules (columns): the two medians."""
    summary = summarise(table)
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams["font.family"] = FONT
        fig, axes = plt.subplots(len(BUDGETS), len(TARGETS), figsize=GRID_FIGSIZE,
                                 sharex=True, sharey=True, squeeze=False)
        for r, budget in enumerate(BUDGETS):
            for c, targets in enumerate(TARGETS):
                _draw_panel(
                    axes[r, c], table[(table.budget == budget) & (table.targets == targets)],
                    summary[(summary.budget == budget) & (summary.targets == targets)])
                if r == 0:
                    axes[r, c].set_title(TARGET_TITLE[targets], fontsize=10.5,
                                         fontweight=W_SEMIBOLD, fontfamily=FONT, pad=3)
            axes[r, 0].set_ylabel(f"NMSE\n{budget:,} evaluations", fontsize=10,
                                  fontweight=W_SEMIBOLD, fontfamily=FONT)
        fig.tight_layout(w_pad=0.6, h_pad=0.6)
        return _finish(fig, axes, output, "gap_by_order_grid", 0.02)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--summary-csv", type=Path, default=_DEFAULT_SUMMARY, metavar="FILE",
                   help="Order-2 summary of the main benchmark.")
    p.add_argument("--rules-root", type=Path, default=_DEFAULT_RULES, metavar="DIR",
                   help="Results root of benchmark_target_rules.py.")
    p.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT, metavar="DIR")
    p.add_argument("--table", action="store_true", help="Print medians and wins.")
    args = p.parse_args()
    setup_fonts()
    table = cell_table(args.summary_csv, args.rules_root)
    if args.table:
        with pd.option_context("display.width", 200, "display.float_format", "{:.2g}".format):
            print(summarise(table).to_string(index=False))
    plot_ratio(table, args.output)
    plot_grid(table, args.output)


if __name__ == "__main__":
    main()

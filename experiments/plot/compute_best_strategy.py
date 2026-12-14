"""Rank the sampling strategies of each Selection estimator on the order-2 benchmark.

Reads ``results/benchmark_budget_mse/summary.csv`` and prints, per estimator and
sampling strategy (global / per_target / max_sharing / clustered), three statistics over
the (game, budget) cells in which all strategies of the estimator have a finite NMSE:

  * geo-NMSE      geometric-mean NMSE over the cells,
  * win-fraction  share of cells in which the strategy attains the lowest NMSE,
  * mean rank     average rank (1 = best).

The lowest geo-NMSE is the estimator's best strategy, the one the accuracy figures draw
(``BEST_STRATEGY`` in ``plot_budget_mse.py``). ``--latex`` prints the geo-NMSE table of
the appendix; ``--check`` exits non-zero if the computed picks, ``BEST_STRATEGY`` and
its copies in the benchmark drivers disagree.

Usage:
    uv run python experiments/plot/compute_best_strategy.py [--latex | --check]
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_budget_mse import (  # noqa: E402
    BEST_STRATEGY,
    METHOD_LABELS,
    STRATEGY_LABELS,
    STRATEGY_ORDER,
    parse_method_id,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_SUMMARY = _REPO_ROOT / "results" / "benchmark_budget_mse" / "summary.csv"

# The estimators that are ranked. Only their rows enter the computation.
METHODS = [
    "SelectionKernelSHAP-set",
    "SelectionLeverageSHAP-set",
    "SelectionSVARM-set",
    "SelectionMonteCarlo-set",
    "SelectionProxySHAP-set",
    "SelectionPolySHAP-deg3-set",
    "SelectionOddSHAP-set",
    "SelectionCentralShaplEIG-set",
]

# ShaplEIG chooses its own coalitions, so it cannot consume the factored max_sharing /
# clustered samples. Its two feasible strategies are two method ids in the summary
# instead of ``@strategy`` tags: one Gaussian process on the full game (global) and one
# per sub-game (per_target). Both are folded onto the central-GP id before the ranking.
SHAPLEIG_STRATEGY_IDS: dict[str, str] = {
    "SelectionCentralShaplEIG-set": "global",
    "SelectionShaplEIG-set": "per_target",
}
SHAPLEIG_BASE = "SelectionCentralShaplEIG-set"

# The mid-size games (n = 20..33) of the benchmark's ``midsize`` game set, which are
# not in the paper's dataset table (see ``--exclude-midsize``).
MIDSIZE_GAMES: frozenset[str] = frozenset(
    {
        "credit_g",
        "jm1",
        "airline_satisfaction",
        "thyroid",
        "mushroom",
        "credit_card_default",
        "heloc",
        "coupon_recommendation",
        "marketing_campaign",
        "ionosphere",
    }
)

# Estimators without a global variant. OddSHAP is only valid on paired coalitions, so
# SelectionOddSHAP always samples per target and its untagged id repeats the
# ``@per_target`` numbers. Ranked as a strategy of its own, that copy would tie with
# per_target in every cell and distort win-fraction and mean rank, so it is left out.
NO_GLOBAL_RUN: set[str] = {"SelectionOddSHAP-set"}

# Benchmark drivers that hold a copy of BEST_STRATEGY because they must not import
# matplotlib. The copies decide which strategy is run, so ``check`` compares them too.
MIRRORED_BEST_STRATEGY: list[Path] = [
    _REPO_ROOT / "experiments" / "benchmark_higher_order_mse.py",
]


def compute(
    summary_csv: Path,
    max_n: int | None = None,
    exclude_games: frozenset[str] = frozenset(),
) -> dict[str, dict]:
    """Rank the sampling strategies of every estimator in :data:`METHODS`.

    The pick is the strategy with the lowest geometric-mean NMSE. Win-fraction and mean
    rank weight every cell equally, so the many low-budget cells, in which the
    strategies are close together, would outvote the high-budget cells, in which they
    differ by orders of magnitude. The geometric mean follows the log-scale gap that
    the ablation figure shows.

    Args:
        summary_csv: Order-2 summary holding all sampling strategies.
        max_n: Keep only games with at most this many players.
        exclude_games: Games to leave out.

    Returns:
        Per estimator: ``strats`` (per strategy ``winfrac``, ``meanrank`` and
        ``geonmse``), ``pick``, the number of cells ``n`` and of games ``n_games``.
    """
    df = pd.read_csv(summary_csv)
    df = df[np.isfinite(df.mean_mse) & (df.n_samples > 0)].copy()
    if max_n is not None:
        df = df[df.n_players <= max_n]
    df = df[~df.game.isin(exclude_games)]
    df["base"], df["strat"] = zip(*df.method.map(parse_method_id), strict=True)
    for method_id, strat in SHAPLEIG_STRATEGY_IDS.items():
        df.loc[df.method == method_id, ["base", "strat"]] = [SHAPLEIG_BASE, strat]
    out: dict[str, dict] = {}
    for base in METHODS:
        piv = df[df.base == base].pivot_table(
            index=["game", "budget"], columns="strat", values="mean_mse"
        )
        cols = [s for s in STRATEGY_ORDER if s in piv.columns]
        if base in NO_GLOBAL_RUN:
            cols = [s for s in cols if s != "global"]
        piv = piv.dropna(subset=cols)
        if len(piv) == 0:
            continue
        ranks = piv[cols].rank(axis=1)
        best = piv[cols].min(axis=1)
        rec = {
            s: {
                # a tie counts as a win for every strategy that attains the minimum
                "winfrac": float((piv[s] == best).mean()),
                "meanrank": float(ranks[s].mean()),
                "geonmse": float(np.exp(np.log(piv[s]).mean())),
            }
            for s in cols
        }
        out[base] = {
            "strats": rec,
            "pick": min(cols, key=lambda s: rec[s]["geonmse"]),
            "n": len(piv),
            "n_games": piv.index.get_level_values("game").nunique(),
        }
    return out


def print_table(res: dict[str, dict]) -> None:
    """Print the three statistics per estimator and strategy."""

    def _row(r: dict, key: str, fmt: str) -> str:
        nan = float("nan")
        return "".join(f"{r['strats'].get(s, {}).get(key, nan):{fmt}}" for s in STRATEGY_ORDER)

    print("(* geo-NMSE decides the pick; win-frac and mean-rank are reported for context)")
    print(
        f"{'method':<28}{'criterion':<11}"
        + "".join(f"{s[:9]:>10}" for s in STRATEGY_ORDER)
        + "   pick (n)"
    )
    for base, r in res.items():
        print(f"{base:<28}{'win-frac':<11}{_row(r, 'winfrac', '>10.2f')}   {r['pick']} ({r['n']})")
        print(f"{'':<28}{'mean-rank':<11}{_row(r, 'meanrank', '>10.2f')}")
        print(f"{'':<28}{'geo-NMSE*':<11}{_row(r, 'geonmse', '>10.4f')}")


def print_latex(res: dict[str, dict]) -> None:
    """Print the appendix table: strategies (rows) by estimators (columns).

    Each cell is the geo-NMSE with the pick in bold; the row below the estimator names
    gives the number of datasets a column pools.
    """
    short = {b: METHOD_LABELS.get(b, b).replace(" [our]", "").replace("Decomp-", "") for b in res}
    print(r"\begin{tabular}{l" + "c" * len(res) + "}")
    print(r"\toprule")
    print(rf" & \multicolumn{{{len(res)}}}{{c}}{{\texttt{{Decomp}} estimator}} \\")
    print(rf"\cmidrule(l){{2-{len(res) + 1}}}")
    print(" & " + " & ".join(short.values()) + r" \\")
    print(
        r"\textit{Datasets} & "
        + " & ".join(rf"\textit{{{r['n_games']}}}" for r in res.values())
        + r" \\"
    )
    print(r"\midrule")
    for s in STRATEGY_ORDER:
        cells = []
        for r in res.values():
            if s not in r["strats"]:
                cells.append("--")
                continue
            value = f"{r['strats'][s]['geonmse']:.4f}"
            cells.append(rf"\textbf{{{value}}}" if s == r["pick"] else value)
        print(f"{STRATEGY_LABELS[s]} & " + " & ".join(cells) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def _parse_mirror(path: Path) -> dict[str, str] | None:
    """Read the ``BEST_STRATEGY = {...}`` literal of ``path`` without importing it."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError) as exc:
        print(f"  ! could not read {path.name}: {exc}")
        return None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.Assign):
            targets = node.targets
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "BEST_STRATEGY" for t in targets):
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                return None
    print(f"  ! no BEST_STRATEGY literal found in {path.name}")
    return None


def check(res: dict[str, dict]) -> int:
    """Compare the picks with ``BEST_STRATEGY`` and its copies; return the mismatches."""
    n_bad = 0
    for base, r in res.items():
        used = BEST_STRATEGY.get(base, "global")
        if r["pick"] != used:
            n_bad += 1
            print(f"  MISMATCH {base}: computed={r['pick']} but BEST_STRATEGY={used}")

    for path in MIRRORED_BEST_STRATEGY:
        mirror = _parse_mirror(path)
        if mirror is None:
            n_bad += 1
            continue
        for base, used in BEST_STRATEGY.items():
            if mirror.get(base, used) != used:
                n_bad += 1
                print(
                    f"  MISMATCH {path.name} {base}: copy={mirror[base]} but BEST_STRATEGY={used}"
                )

    if n_bad == 0:
        print("  OK: the computed picks, BEST_STRATEGY and its copies agree.")
    return n_bad


def main() -> None:
    """Print the ranking (or the LaTeX table) and run the consistency check."""
    p = argparse.ArgumentParser(description="Best sampling strategy per Selection estimator.")
    p.add_argument(
        "--summary-csv",
        type=Path,
        default=_DEFAULT_SUMMARY,
        metavar="FILE",
        help="Order-2 summary with all sampling strategies (default: %(default)s).",
    )
    p.add_argument(
        "--check", action="store_true", help="Exit with status 1 if BEST_STRATEGY disagrees."
    )
    p.add_argument("--latex", action="store_true", help="Print the appendix LaTeX table.")
    p.add_argument(
        "--max-n", type=int, default=None, metavar="N", help="Only games with at most N players."
    )
    p.add_argument(
        "--exclude-midsize",
        action="store_true",
        help="Leave out the mid-size games, which are not in the paper's dataset table.",
    )
    args = p.parse_args()
    res = compute(
        args.summary_csv,
        max_n=args.max_n,
        exclude_games=MIDSIZE_GAMES if args.exclude_midsize else frozenset(),
    )
    if args.latex:
        print_latex(res)
        return
    print_table(res)
    print("\nConsistency with BEST_STRATEGY:")
    n_bad = check(res)
    if args.check:
        sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()

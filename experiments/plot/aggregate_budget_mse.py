"""Aggregate the shards of a budget-vs-NMSE benchmark into one flat ``summary.csv``.

Reads every ``<results-dir>/shards/*.json`` (one shard per game and method, written by
``benchmark_budget_mse.py``, ``benchmark_higher_order_mse.py`` or
``benchmark_banzhaf_mse.py``), pools the runs over the explained instances and writes
``<results-dir>/summary.csv`` with one row per (game, method, budget):

    game,method,strategy,approximator,budget,mean_mse,std_mse,mean_time_s,std_time_s,
    mean_peak_mb,std_peak_mb,n_samples,n_players

``mean_mse`` is the normalised MSE: each squared error is divided by the mean squared
ground-truth value of its instance. ``method`` is the full method id (for example
``SelectionOddSHAP-set@max_sharing``); ``approximator`` and ``strategy`` are its two
parts (``strategy`` is ``none`` for the baselines and ``global`` for an untagged
Selection method). Running the script again overwrites the summary.

Usage:
    uv run python experiments/plot/aggregate_budget_mse.py --results-dir results/<benchmark>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_RESULTS_DIR = _REPO_ROOT / "results" / "benchmark_budget_mse"

# Game sets that make up the non-tree "modalities" benchmark.
_MODALITY_GAME_SETS = ("graph", "tabpfn", "image")

# The joint baselines carry no sampling strategy (strategy == "none").
BASELINE_METHODS: frozenset[str] = frozenset(
    {"KernelSHAPIQ", "SHAPIQ", "SVARMIQ", "ProxySHAP", "ProxySPEX"}
)


def split_method(method: str) -> tuple[str, str]:
    """Split a method id into ``(approximator, strategy)``.

    Args:
        method: Method id of a shard, for example ``SelectionOddSHAP-set@max_sharing``.

    Returns:
        The base approximator and its sampling strategy: the ``@strategy`` tag if there
        is one, otherwise ``none`` for a baseline and ``global`` for a Selection method.
    """
    if "@" in method:
        base, strategy = method.split("@", 1)
        return base, strategy
    if method in BASELINE_METHODS:
        return method, "none"
    return method, "global"


def accumulate_shards(
    shard_paths: list[Path],
    game_set_filter: str,
) -> dict[str, dict[str, dict[str, dict]]]:
    """Pool the runs of all shards per (game, method, budget).

    Shards marked ``skipped`` are ignored.

    Args:
        shard_paths: Shard JSON files.
        game_set_filter: Keep only shards of this game set; ``"modalities"`` keeps the
            three non-tree game sets and ``"all"`` keeps every shard.

    Returns:
        ``accumulated[game][method][budget]`` with the lists ``errors`` (normalised
        squared errors), ``time_s`` and ``peak_mb``, and the game's ``n_players``.
    """
    accumulated: dict[str, dict[str, dict[str, dict]]] = {}
    n_loaded = 0
    n_skipped = 0

    for shard_path in sorted(shard_paths):
        shard: dict = json.loads(shard_path.read_text())

        if shard.get("skipped", False):
            n_skipped += 1
            continue

        if game_set_filter == "modalities":
            if shard.get("game_set") not in _MODALITY_GAME_SETS:
                continue
        elif game_set_filter != "all" and shard.get("game_set") != game_set_filter:
            continue

        game: str = shard["game"]
        method: str = shard["method"]
        n_players: int = shard.get("n_players", 0)
        by_budget = accumulated.setdefault(game, {}).setdefault(method, {})

        for x_data in shard.get("x_explains", {}).values():
            # Normaliser of this instance: the mean squared ground-truth value, which
            # turns the MSE into the scale-free NMSE = MSE / mean(gt^2).
            gt_sq = [
                float(v) ** 2 for v in x_data.get("gt_values", {}).values() if np.isfinite(float(v))
            ]
            denom = float(np.mean(gt_sq)) if gt_sq else 0.0

            for budget_str, bdata in x_data.get("data", {}).items():
                entry = by_budget.setdefault(
                    budget_str, {"errors": [], "time_s": [], "peak_mb": []}
                )
                raw_errors = bdata.get("errors", [])
                if denom > 0:
                    entry["errors"].extend(
                        float(e) / denom if np.isfinite(float(e)) else float("nan")
                        for e in raw_errors
                    )
                else:
                    entry["errors"].extend([float("nan")] * len(raw_errors))
                for key in ("time_s", "peak_mb"):
                    entry[key].extend(bdata.get(key, []))
                entry["n_players"] = n_players

        n_loaded += 1

    print(f"Loaded {n_loaded} shard file(s), skipped {n_skipped}.")
    return accumulated


def compute_summary(accumulated: dict[str, dict[str, dict[str, dict]]]) -> list[dict]:
    """Compute the summary statistics per (game, method, budget).

    NaN entries are dropped before the mean and the standard deviation are taken.

    Args:
        accumulated: The pooled runs returned by :func:`accumulate_shards`.

    Returns:
        One row dict per (game, method, budget) with the columns of the summary,
        sorted by game, method and budget.
    """

    # ``cap`` maps values above 1000 to inf. It is meant for the normalised MSE, where
    # an error of more than 1000 times the ground truth marks a diverged estimate.
    # Runtime and memory are measurements and are aggregated without a cap.
    def _mean(lst: list[float], cap: bool = True) -> float:
        v = float(np.mean(lst)) if lst else float("nan")
        return float("inf") if (cap and v > 1000) else v

    def _std(lst: list[float], cap: bool = True) -> float:
        v = float(np.std(lst)) if lst else float("nan")
        return float("inf") if (cap and v > 1000) else v

    rows: list[dict] = []
    for game, by_method in accumulated.items():
        for method, by_budget in by_method.items():
            approximator, strategy = split_method(method)
            for budget_str, data in by_budget.items():
                errors = [e for e in data.get("errors", []) if not np.isnan(e)]
                times = [t for t in data.get("time_s", []) if not np.isnan(t)]
                mems = [m for m in data.get("peak_mb", []) if not np.isnan(m)]
                rows.append(
                    {
                        "game": game,
                        "method": method,
                        "strategy": strategy,
                        "approximator": approximator,
                        "budget": int(budget_str),
                        "mean_mse": _mean(errors),
                        "std_mse": _std(errors),
                        "mean_time_s": _mean(times, cap=False),
                        "std_time_s": _std(times, cap=False),
                        "mean_peak_mb": _mean(mems, cap=False),
                        "std_peak_mb": _std(mems, cap=False),
                        "n_samples": len(errors),
                        "n_players": data.get("n_players", 0),
                    }
                )

    rows.sort(key=lambda r: (r["game"], r["method"], r["budget"]))
    return rows


def save_summary_csv(rows: list[dict], out_path: Path) -> None:
    """Write the summary rows to ``out_path``.

    The file is written under a temporary name and then renamed, so a concurrent
    reader never sees a partial file.

    Args:
        rows: Summary rows returned by :func:`compute_summary`.
        out_path: Destination CSV file.
    """
    header = (
        "game,method,strategy,approximator,budget,"
        "mean_mse,std_mse,"
        "mean_time_s,std_time_s,"
        "mean_peak_mb,std_peak_mb,"
        "n_samples,n_players"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"{r['game']},{r['method']},{r['strategy']},{r['approximator']},{r['budget']},"
            f"{r['mean_mse']},{r['std_mse']},"
            f"{r['mean_time_s']},{r['std_time_s']},"
            f"{r['mean_peak_mb']},{r['std_peak_mb']},"
            f"{r['n_samples']},{r['n_players']}"
        )

    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text("\n".join(lines) + "\n")
    os.replace(tmp_path, out_path)


def print_summary_table(rows: list[dict]) -> None:
    """Print one section per game: NMSE, runtime and memory per method and budget.

    Args:
        rows: Summary rows returned by :func:`compute_summary`.
    """
    games: list[str] = []
    for r in rows:
        if r["game"] not in games:
            games.append(r["game"])

    col_w = 14
    method_w = 32

    for game in games:
        game_rows = [r for r in rows if r["game"] == game]
        methods = sorted({r["method"] for r in game_rows})
        budgets = sorted({r["budget"] for r in game_rows})
        idx = {(r["method"], r["budget"]): r for r in game_rows}

        n_total = sum(r["n_samples"] for r in game_rows)
        print(f"\n=== {game} ({n_total} total samples) ===")

        for metric_key, metric_label in [
            ("mean_mse", "Mean NMSE"),
            ("mean_time_s", "Mean Time (s)"),
            ("mean_peak_mb", "Mean Peak Memory (MB)"),
        ]:
            print(f"\n  --- {metric_label} ---")
            print(f"  {'Method':<{method_w}}" + "".join(f"{b:>{col_w}}" for b in budgets))
            for method in methods:
                row_str = f"  {method:<{method_w}}"
                for budget in budgets:
                    val = idx.get((method, budget), {}).get(metric_key, float("nan"))
                    if np.isnan(val):
                        row_str += f"{'nan':>{col_w}}"
                    elif np.isinf(val):
                        row_str += f"{'inf':>{col_w}}"
                    else:
                        row_str += f"{val:>{col_w}.4f}"
                print(row_str)


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Aggregate budget-vs-NMSE benchmark shards into a flat summary.csv.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_DEFAULT_RESULTS_DIR,
        metavar="DIR",
        help="Results directory with a shards/ subdirectory (default: %(default)s).",
    )
    parser.add_argument(
        "--game-set",
        choices=["local_xai", "tabarena", "midsize", *_MODALITY_GAME_SETS, "modalities", "all"],
        default="all",
        help="Aggregate only the shards of this game set (default: %(default)s).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        metavar="FILE",
        help="Destination CSV (default: <results-dir>/summary.csv).",
    )
    return parser.parse_args()


def main() -> None:
    """Aggregate the shards of one results directory and write its summary."""
    args = parse_args()
    results_dir: Path = args.results_dir.resolve()
    shard_dir = results_dir / "shards"
    output_csv: Path = (
        args.output_csv.resolve() if args.output_csv is not None else results_dir / "summary.csv"
    )

    shard_files = sorted(shard_dir.glob("*.json"))
    if not shard_files:
        raise FileNotFoundError(
            f"No shard files (*.json) found in {shard_dir}. Run the benchmark driver first."
        )
    print(f"Found {len(shard_files)} shard file(s) in {shard_dir}.")
    print(f"Game-set filter: {args.game_set}")

    accumulated = accumulate_shards(shard_files, game_set_filter=args.game_set)
    n_pairs = sum(
        len(by_budget) for by_method in accumulated.values() for by_budget in by_method.values()
    )
    print(f"Accumulated {len(accumulated)} game(s), {n_pairs} (method, budget) pair(s).")

    rows = compute_summary(accumulated)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    save_summary_csv(rows, output_csv)
    print(f"\nSaved summary CSV -> {output_csv}  ({len(rows)} rows)")

    print_summary_table(rows)


if __name__ == "__main__":
    main()

"""Interaction-count trade-off benchmark: runtime and MSE vs. number of target interactions.

Sweeps the number of target interactions ``k`` (default 10/50/100) at a few fixed
sample budgets, on six datasets spanning the player-count range (``TRADEOFF_GAME_NAMES``,
n = 14 ... 101; other games via ``--games``).

It contrasts the Selection-decomposition methods (each at one sampling strategy) with
the joint baselines, which estimate all interactions of the order at once:

  (a) the decomposition runtime grows with k (one sub-game problem per pivot),
  (b) the joint baselines have a runtime that is flat in k, so they become relatively
      more competitive as k grows, and
  (c) past some k they are faster than the decomposition.

The benchmark thus answers up to how many target interactions the decomposition pays
off.

Runtime semantics:
  The recorded time is the algorithm's own runtime with the game (model evaluation)
  cost removed (see ``_TimedGame``): at a fixed budget the model-evaluation cost is
  roughly constant and would otherwise hide how the decomposition scales with k.
  Decomposition (``*-SIQ``): one estimator run per k, so the time grows with k.
  Joint baselines: one call estimates all interactions, independently of k, so the
      call is timed once per (budget, instance, run) and that time is recorded for
      every k; only the MSE (evaluated on the top-k targets) varies.

Tasks: one task per (dataset, method),
  task_id = game_idx * len(METHOD_NAMES) + method_idx
  6 datasets x 12 methods = 72 tasks.
``--games`` and ``--methods`` replace the dataset list and restrict the method list;
task ids then index the resulting lists. Each task writes one shard:
  results/benchmark_interaction_tradeoff/shards/{game}_{method}.json

Higher orders (``--order 3`` / ``--order 4``): the same sweep on the top-k order-3/4
SII interactions. The joint baselines then estimate all interactions up to that order
and are skipped where this is infeasible (``HIGHER_ORDER_MAX_N``, ``REG_ORDER_MAX_N``).
Results and ground truth go to order-specific directories:
    results/benchmark_interaction_tradeoff_order{order}/shards/{game}_{method}.json
    ground_truths_tradeoff_order{order}/{game_set}/{game}.json
Fill the ground-truth cache first, one task per game (``--mode gt --task-id <game
index>``): method tasks that start on an empty cache would each recompute it.

Resume: after every explained instance the raw per-call numbers are written to
``{shard}.partial.json``; a restarted task continues after the last finished instance.

Usage:
    # Task table:
    uv run python experiments/benchmark_interaction_tradeoff.py --mode info

    # One (dataset, method) task with a reduced configuration:
    uv run python experiments/benchmark_interaction_tradeoff.py --task-id 0 \\
        --k-values 10 50 --budget-values 1000 --n-x-explains 2

    # Selected methods on one game (task ids index the restricted lists):
    uv run python experiments/benchmark_interaction_tradeoff.py --games AdultCensus \\
        --methods KernelSHAP-SIQ SHAPIQ --task-id 1 --k-values 5 10 \\
        --budget-values 300 --n-runs 1 --n-x-explains 1

    # Ground-truth cache of the first dataset at order 3:
    uv run python experiments/benchmark_interaction_tradeoff.py --mode gt --order 3 \\
        --task-id 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Module handle: the pivot rule is a module-level setting of benchmark_budget_mse.
import benchmark_budget_mse as _budget_mse  # noqa: E402
from benchmark_budget_mse import (  # noqa: E402
    LOCAL_XAI_GAMES,
    MIDSIZE_GAMES,
    TABARENA_GAMES,
    _load_game_setup,
    _load_or_compute_gt,
    _make_base_estimator,
    _make_estimator,
    _regression_skip_reason,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message="Not all budget is required")

from shapiq.tree import InterventionalGame, InterventionalTreeExplainer  # noqa: E402

_REPO_ROOT = Path(__file__).parent.parent

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
# Datasets spanning the player-count range (small -> large n), selected by name from
# the game lists of benchmark_budget_mse.py. The low end is n=14: 2^n must exceed the
# largest budget (10000 by default), otherwise the game would be solved exactly.
# CommunitiesAndCrime (n=101) is the high end. The midsize games are not in the default
# list; they are available through ``--games``.
_GAME_BY_NAME = {g["name"]: g for g in (*LOCAL_XAI_GAMES, *TABARENA_GAMES, *MIDSIZE_GAMES)}
TRADEOFF_GAME_NAMES: list[str] = [
    "AdultCensus",             # n=14
    "BreastCancer",            # n=30
    "tabarena_diabetes130us",  # n=47
    "Corrgroups60",            # n=60
    "NHANESI",                 # n=79
    "CommunitiesAndCrime",     # n=101
]
TRADEOFF_GAMES: list[dict] = [_GAME_BY_NAME[name] for name in TRADEOFF_GAME_NAMES]

# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
# The Selection-decomposition methods. The label maps to the method id consumed by
# ``_make_estimator`` (``@strategy`` tag; the bare name is the "global" strategy).
# Each method runs at one strategy, the better of global and per_target in the
# budget-vs-MSE benchmark: per_target for KernelSHAP / Leverage / SVARM / MonteCarlo
# (and OddSHAP, a tie), global for ProxySHAP. The clustered / max_sharing strategies
# are left out: their enumeration cost grows quickly with k and is infeasible on the
# larger games. PolySHAP is left out as well: degree 2 coincides with KernelSHAP /
# LeverageSHAP at the Shapley-value level, and degree 3 is only feasible below n=79.
OUR_METHODS: dict[str, str] = {
    "KernelSHAP-SIQ":  "SelectionKernelSHAP-set@per_target",
    "Leverage-SIQ":    "SelectionLeverageSHAP-set@per_target",
    "SVARM-SIQ":       "SelectionSVARM-set@per_target",
    "MonteCarlo-SIQ":  "SelectionMonteCarlo-set@per_target",
    "OddSHAP-SIQ":     "SelectionOddSHAP-set@per_target",
    "ProxySHAP-SIQ":   "SelectionProxySHAP-set",  # global (bare name)
}

# Joint baselines: one call estimates all interactions of the order (k-agnostic).
BASELINE_METHODS: list[str] = [
    "KernelSHAPIQ",
    "SHAPIQ",
    "SVARMIQ",
    "ProxySHAP",
    "ProxySPEX",
    "PermutationSamplingSII",
]

METHOD_NAMES: list[str] = list(OUR_METHODS.keys()) + BASELINE_METHODS
N_TASKS = len(TRADEOFF_GAMES) * len(METHOD_NAMES)

# Player counts of the datasets above, for the task table (``--mode info``) only; a run
# always uses the count of the loaded game.
TRADEOFF_N: dict[str, int] = {
    "AdultCensus": 14, "BreastCancer": 30, "tabarena_diabetes130us": 47,
    "Corrgroups60": 60, "NHANESI": 79, "CommunitiesAndCrime": 101,
    "credit_g": 20,
}
# Largest n at which a joint baseline is run at orders 3 / 4. These baselines
# enumerate all C(n, order) interactions: KernelSHAP-IQ and SHAP-IQ take more than a
# day above their limit, and SVARM-IQ is capped at n=30 as a precaution. ProxySHAP /
# ProxySPEX / PermutationSamplingSII have no cut-off.
HIGHER_ORDER_MAX_N: dict[str, dict[int, int]] = {
    "KernelSHAPIQ": {3: 30, 4: 14},
    "SHAPIQ":       {3: 60, 4: 30},
    "SVARMIQ":      {3: 30, 4: 30},
}


def skip_reason(method_label: str, n: int, order: int) -> str:
    """Non-empty when ``method_label`` is infeasible on an ``n``-player game at ``order``.

    Order 2 never skips (KernelSHAP-IQ is run on the n=101 game as well).
    """
    if order == 2 or method_label not in BASELINE_METHODS:
        return ""
    max_n = HIGHER_ORDER_MAX_N.get(method_label, {}).get(order)
    if max_n is not None and n > max_n:
        return f"n={n} > {max_n} (order-{order} cut-off, see HIGHER_ORDER_MAX_N)"
    return _regression_skip_reason(method_label, n, order)


def _task_to_game_method(task_id: int) -> tuple[dict, str]:
    """Map a flat task_id to (game_cfg, method_label)."""
    n_methods = len(METHOD_NAMES)
    return TRADEOFF_GAMES[task_id // n_methods], METHOD_NAMES[task_id % n_methods]


def _safe(name: str) -> str:
    """Make a method label usable in a file name."""
    return name.replace("/", "_").replace(" ", "_")


class _TimedGame:
    """Callable proxy that accumulates the wall-time spent evaluating the game.

    The Selection framework and the baselines call ``game(coalitions)`` directly, so
    wrapping the base game here captures the model-evaluation cost across every
    sub-game. Subtracting it isolates the *algorithm's own* runtime (regression /
    enumeration / sampling overhead), which is what should grow with k. All other
    attribute access is delegated to the wrapped game.
    """

    def __init__(self, game) -> None:
        object.__setattr__(self, "_game", game)
        object.__setattr__(self, "eval_time", 0.0)

    def __call__(self, coalitions):
        t0 = time.perf_counter()
        out = self._game(coalitions)
        object.__setattr__(self, "eval_time", self.eval_time + (time.perf_counter() - t0))
        return out

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_game"), name)


def _time_call(make_estimator, budget: int, game) -> tuple[object, float, float]:
    """Run one estimator call, returning (interaction_values, algo_s, peak_mb).

    ``algo_s`` is the wall time MINUS the game-evaluation (model inference) cost, i.e.
    the raw algorithm runtime. The game cost is ~constant at fixed budget and would
    otherwise dominate and hide how the decomposition scales with the target count.
    """
    timed = _TimedGame(game)
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        iv = make_estimator().approximate(budget=budget, game=timed)
        wall_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        return iv, max(wall_s - timed.eval_time, 0.0), peak_bytes / 1024**2
    finally:
        tracemalloc.stop()


def _nmse(mse: float, gt: dict, targets: list) -> float:
    """``mse`` over ``targets`` normalised by their mean squared ground truth.

    The paper's NMSE: sum of squared errors over the target set divided by the sum of
    squared exact values over the same set, per explained instance. The all-zeros
    estimate scores exactly 1. NaN when ``mse`` is NaN or the targets are all zero.
    """
    denom = float(np.mean([float(gt[p]) ** 2 for p in targets]))
    return mse / denom if np.isfinite(mse) and denom > 0 else float("nan")


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Write ``payload`` to ``path`` via a temp file, so a kill never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def _load_partial(path: Path, config: dict) -> tuple[int, dict] | None:
    """Return ``(n_x_done, raw)`` from a checkpoint written under the same ``config``."""
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data.get("config") != config:
        print(f"  Checkpoint {path.name} was written under another config; ignoring it.")
        return None
    raw = {int(b): {int(k): cell for k, cell in per_k.items()}
           for b, per_k in data["raw"].items()}
    return int(data["n_x_done"]), raw


# ---------------------------------------------------------------------------
# Ground truth only — one dataset
# ---------------------------------------------------------------------------
def fill_ground_truth(
    game_cfg: dict, n_x_explains: int, top_k_gt: int, seed: int, gt_dir: Path, order: int
) -> None:
    """Compute and cache the top-``top_k_gt`` order-``order`` ground truth of one dataset."""
    model, x_train, x_test, n, class_index = _load_game_setup(game_cfg, seed)
    explainer = InterventionalTreeExplainer(
        model, x_train, index="SII", max_order=order, class_index=class_index
    )
    for x_id in range(min(n_x_explains, len(x_test))):
        t0 = time.perf_counter()
        targets, _ = _load_or_compute_gt(
            game_cfg=game_cfg, x_id=x_id, x_explain=x_test[x_id], explainer=explainer,
            top_k=top_k_gt, gt_dir=gt_dir, compute_gt=True, order=order,
        )
        print(f"  GT {game_cfg['name']} order={order} x_id={x_id}: {len(targets)} targets "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Core run function — one method, one dataset
# ---------------------------------------------------------------------------
def run_one_method(
    game_cfg: dict,
    method_label: str,
    k_values: list[int],
    budget_values: list[int],
    n_runs: int,
    n_x_explains: int,
    top_k_gt: int,
    seed: int,
    gt_dir: Path,
    results_dir: Path,
    override: bool = False,
    *,
    k_fractions: list[float] | None = None,
    order: int = 2,
) -> None:
    """Run the (budget, k)-sweep for one dataset x method and write a shard.

    Note the naming: ``k`` in this script is the number of target interactions, not
    their order.

    Args:
        game_cfg: Game config dict of benchmark_budget_mse.py.
        method_label: A label from ``METHOD_NAMES``.
        k_values: Numbers of target interactions (those above ``C(n, order)`` are
            dropped).
        budget_values: Sample budgets.
        n_runs: Independent runs per (instance, budget).
        n_x_explains: Maximum number of explained instances.
        top_k_gt: Number of top interactions in the ground truth; must cover the
            largest ``k``.
        seed: Base random seed.
        gt_dir: Root directory of the ground-truth cache.
        results_dir: Root directory of the shard output.
        override: Recompute an existing shard and ignore its checkpoint.
        k_fractions: Target fractions ``f``; when given, the target counts are derived
            per dataset as ``k = round(f * C(n, order))``, so every dataset is
            evaluated at the same fractions (this overrides ``k_values``).
        order: Interaction order of the targets (2 = pairs).
    """
    shard_dir = results_dir / "shards"
    shard_path = shard_dir / f"{game_cfg['name']}_{_safe(method_label)}.json"
    if shard_path.exists() and not override:
        print(f"  Shard {shard_path} exists; use --override to recompute.")
        return

    is_baseline = method_label in BASELINE_METHODS
    print(f"  Loading game setup for {game_cfg['name']} ...")
    model, x_train, x_test, n, class_index = _load_game_setup(game_cfg, seed)
    n_x = min(n_x_explains, len(x_test))
    reason = skip_reason(method_label, n, order)
    if reason:
        print(f"  SKIP {game_cfg['name']} / {method_label}: {reason}")
        return
    C2 = math.comb(n, order)  # number of order-``order`` interactions (pairs at order 2)
    if k_fractions:
        # Same target fractions for every dataset -> per-dataset k = round(f * C(n, order)).
        k_values_eff = sorted({min(max(2, round(f * C2)), C2) for f in k_fractions})
        top_k_gt = k_values_eff[-1]  # GT must cover this dataset's largest target count
    else:
        k_values_eff = [k for k in k_values if k <= C2]

    explainer = InterventionalTreeExplainer(
        model, x_train, index="SII", max_order=order, class_index=class_index
    )

    # raw[budget][k] = {"time_s": [], "peak_mb": [], "mse": [], "nmse": []}
    raw: dict[int, dict[int, dict[str, list]]] = {
        b: {k: {"time_s": [], "peak_mb": [], "mse": [], "nmse": []} for k in k_values_eff}
        for b in budget_values
    }

    # Resume from the per-instance checkpoint of an interrupted run of this task.
    partial_path = shard_path.with_name(shard_path.name + ".partial.json")
    partial_config = {
        "k_values": k_values_eff, "budget_values": list(budget_values), "n_runs": n_runs,
        "seed": seed, "order": order, "pivot_selection": _budget_mse._PIVOT_SELECTION,
    }
    x_start = 0
    resumed = None if override else _load_partial(partial_path, partial_config)
    if resumed is not None:
        x_start, raw = resumed
        print(f"  Resuming after {x_start} finished instance(s) from {partial_path.name}")
    # A checkpoint without "nmse" lists cannot be completed for its finished instances,
    # so such a task writes a shard without mean_nmse (rather than one averaged over
    # fewer instances).
    record_nmse = all("nmse" in cell for per_k in raw.values() for cell in per_k.values())
    if not record_nmse:
        print("  Checkpoint has no NMSE records; this shard will carry MSE only.")

    t_start = time.perf_counter()
    for x_id in range(x_start, n_x):
        x_explain = x_test[x_id]
        all_pairs, all_gt = _load_or_compute_gt(
            game_cfg=game_cfg, x_id=x_id, x_explain=x_explain, explainer=explainer,
            top_k=top_k_gt, gt_dir=gt_dir, compute_gt=True, order=order,
        )
        game = InterventionalGame(model, x_train, x_explain, class_index=class_index)

        for budget in budget_values:
            for run_idx in range(n_runs):
                run_seed = seed + x_id * n_runs + run_idx
                if is_baseline:
                    # One k-agnostic call covers all interactions; time once, score per k.
                    try:
                        iv, wall_s, peak_mb = _time_call(
                            lambda: _make_base_estimator(
                                method_label, n, all_pairs, run_seed, order=order
                            ),
                            budget, game,
                        )
                        for k in k_values_eff:
                            tp = all_pairs[:k]
                            mse = float(np.mean([(iv[p] - all_gt[p]) ** 2 for p in tp]))
                            cell = raw[budget][k]
                            cell["time_s"].append(wall_s)
                            cell["peak_mb"].append(peak_mb)
                            cell["mse"].append(mse)
                            if record_nmse:
                                cell["nmse"].append(_nmse(mse, all_gt, tp))
                    except Exception as exc:  # noqa: BLE001
                        print(f"  WARNING baseline {method_label} B={budget} x={x_id}: {exc}")
                else:
                    # Decomposition: a separate run per k; cost grows with k.
                    method_id = OUR_METHODS[method_label]
                    for k in k_values_eff:
                        tp = all_pairs[:k]
                        try:
                            iv, wall_s, peak_mb = _time_call(
                                lambda: _make_estimator(
                                    method_id, n, tp, run_seed, order=order
                                ),
                                budget, game,
                            )
                            mse = float(np.mean([(iv[p] - all_gt[p]) ** 2 for p in tp]))
                        except Exception as exc:  # noqa: BLE001
                            print(f"  WARNING {method_label} B={budget} k={k} x={x_id}: {exc}")
                            wall_s = peak_mb = mse = float("nan")
                        cell = raw[budget][k]
                        cell["time_s"].append(wall_s)
                        cell["peak_mb"].append(peak_mb)
                        cell["mse"].append(mse)
                        if record_nmse:
                            cell["nmse"].append(_nmse(mse, all_gt, tp))

        shard_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(
            partial_path, {"config": partial_config, "n_x_done": x_id + 1, "raw": raw}
        )
        print(f"  x_id {x_id + 1}/{n_x} ({time.perf_counter() - t_start:.1f}s)", flush=True)

    # Aggregate
    def _agg(vals: list[float]) -> tuple[float, float]:
        fin = [v for v in vals if np.isfinite(v)]
        return (float(np.mean(fin)), float(np.std(fin))) if fin else (float("nan"), float("nan"))

    summary: dict[str, dict[str, dict]] = {}
    for budget in budget_values:
        summary[str(budget)] = {}
        for k in k_values_eff:
            cell = raw[budget][k]
            mean_t, std_t = _agg(cell["time_s"])
            mean_m, std_m = _agg(cell["peak_mb"])
            mean_e, std_e = _agg(cell["mse"])
            summary[str(budget)][str(k)] = {
                "mean_time_s": mean_t, "std_time_s": std_t,
                "mean_peak_mb": mean_m, "std_peak_mb": std_m,
                "mean_mse": mean_e, "std_mse": std_e,
                **({"mean_nmse": _agg(cell["nmse"])[0], "std_nmse": _agg(cell["nmse"])[1]}
                   if record_nmse else {}),
                "n_samples": len([v for v in cell["time_s"] if np.isfinite(v)]),
            }

    shard = {
        "schema_version": 1, "game": game_cfg["name"], "game_set": game_cfg["game_set"],
        "method": method_label, "is_baseline": is_baseline, "n_players": n,
        "order": order, "k_values": k_values_eff, "budget_values": budget_values,
        "n_runs": n_runs, "n_x_explains": n_x, "seed": seed,
        # Pivot rule used by the Selection estimators (the baselines ignore it).
        "pivot_selection": _budget_mse._PIVOT_SELECTION,
        "results": summary,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(shard_path, shard)
    partial_path.unlink(missing_ok=True)
    print(f"  Shard -> {shard_path}")

    print(f"\n=== {game_cfg['name']} / {method_label} (n={n}) ===")
    for budget in budget_values:
        print(f"--- budget={budget} ---   {'k':>5} {'time_s':>10} {'mse':>12}")
        for k in k_values_eff:
            d = summary[str(budget)][str(k)]
            print(f"{'':>16}{k:>5} {d['mean_time_s']:>10.4f} {d['mean_mse']:>12.6f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse the CLI arguments of one trade-off task."""
    p = argparse.ArgumentParser(
        description="Interaction-count trade-off: runtime/MSE vs. number of target interactions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["run", "info", "gt"], default="run",
                   help="run: one (dataset, method) task. gt: only fill the ground-truth "
                        "cache of dataset --task-id (index into the game list). info: "
                        "print the task table.")
    p.add_argument("--order", type=int, default=2, choices=[2, 3, 4],
                   help="Interaction order of the targets (default 2 = pairs).")
    p.add_argument("--task-id", type=int, default=None,
                   help="Flat task index; falls back to SLURM_ARRAY_TASK_ID, then 0.")
    p.add_argument("--k-values", type=int, nargs="+", default=[10, 50, 100])
    p.add_argument("--k-fractions", type=float, nargs="+", default=None,
                   help="Per-dataset target fractions f; k=round(f*C(n,order)) for each. "
                        "Overrides --k-values so every dataset is evaluated at the same "
                        "fractions. E.g. --k-fractions 0.01 0.02 0.05 0.1 0.2")
    p.add_argument("--budget-values", type=int, nargs="+", default=[1000, 5000, 10000])
    p.add_argument("--n-runs", type=int, default=3)
    p.add_argument("--n-x-explains", type=int, default=10)
    p.add_argument("--top-k-gt", type=int, default=None,
                   help="Top-K interactions in the ground truth (default: max(k-values)).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pivot-selection", choices=["random", "greedy"], default="greedy",
                   help="Pivot rule of the Selection estimators. 'greedy' assigns the "
                        "pivots by a drop-one set cover, which minimises the number of "
                        "distinct pivots; 'random' draws the pivot of each target at "
                        "random and is the ablation arm.")
    p.add_argument("--games", nargs="+", default=None, metavar="NAME",
                   help="Run on these games instead of the default dataset list (names "
                        "from the local_xai / tabarena / midsize lists of "
                        "benchmark_budget_mse.py); task ids then index (these games) x "
                        "methods.")
    p.add_argument("--methods", nargs="+", default=None, metavar="M", choices=METHOD_NAMES,
                   help="Restrict the method list to these labels (kept in the default "
                        "order); task ids then index games x (these methods). Valid "
                        f"labels: {', '.join(METHOD_NAMES)}.")
    p.add_argument("--override", action="store_true",
                   help="Recompute an existing shard and ignore its checkpoint.")
    p.add_argument("--results-dir", type=Path, default=None,
                   help="Root directory for shard output (default: "
                        "results/benchmark_interaction_tradeoff, with an _order{k} suffix "
                        "at orders 3 and 4).")
    p.add_argument("--gt-dir", type=Path, default=None,
                   help="Root directory for the ground-truth cache (default: ground_truths "
                        "at order 2, ground_truths_tradeoff_order{k} otherwise).")
    return p.parse_args()


def main() -> None:
    """Run one trade-off task (or print the task table / fill the ground-truth cache)."""
    args = parse_args()
    # Publish the pivot rule to the shared estimator factory (read at call time).
    _budget_mse._PIVOT_SELECTION = args.pivot_selection
    global N_TASKS  # noqa: PLW0603
    if args.games:
        # Replace the dataset list for this invocation: task ids then enumerate
        # (these games) x METHOD_NAMES.
        unknown = [name for name in args.games if name not in _GAME_BY_NAME]
        if unknown:
            raise SystemExit(f"--games: unknown game(s) {unknown}")
        TRADEOFF_GAMES[:] = [_GAME_BY_NAME[name] for name in args.games]
    if args.methods:
        # Restrict the method list for this invocation, keeping its order.
        chosen = set(args.methods)
        METHOD_NAMES[:] = [m for m in METHOD_NAMES if m in chosen]
    N_TASKS = len(TRADEOFF_GAMES) * len(METHOD_NAMES)

    if args.mode == "info":
        rows = []
        for tid in range(N_TASKS):
            g, m = _task_to_game_method(tid)
            n_info = TRADEOFF_N.get(g["name"])
            rows.append((tid, g["name"], m,
                         skip_reason(m, n_info, args.order) if n_info else ""))
        n_run = sum(not r[3] for r in rows)
        print(f"Total tasks: {N_TASKS}  (--array=0-{N_TASKS - 1}); order {args.order}: "
              f"{n_run} run, {N_TASKS - n_run} skipped")
        for tid, game, method, reason in rows:
            print(f"{tid:>4}  {game:<22}  {method}" + (f"   SKIP: {reason}" if reason else ""))
        return

    task_id = (
        args.task_id if args.task_id is not None
        else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    )
    suffix = "" if args.order == 2 else f"_order{args.order}"
    results_dir = args.results_dir or (
        _REPO_ROOT / "results" / f"benchmark_interaction_tradeoff{suffix}"
    )
    gt_dir = args.gt_dir or (
        _REPO_ROOT / ("ground_truths" if args.order == 2 else f"ground_truths_tradeoff{suffix}")
    )
    if args.mode == "gt":
        game_cfg = TRADEOFF_GAMES[task_id]
        print(f"Tradeoff GT | {game_cfg['name']} | order={args.order} | "
              f"top-{args.top_k_gt or max(args.k_values)} | n_x={args.n_x_explains}")
        fill_ground_truth(
            game_cfg, args.n_x_explains, args.top_k_gt or max(args.k_values), args.seed,
            gt_dir, args.order,
        )
        return
    game_cfg, method_label = _task_to_game_method(task_id)
    if args.k_fractions:
        top_k_gt = args.top_k_gt or 0  # recomputed per-dataset inside run_one_method
    else:
        top_k_gt = args.top_k_gt if args.top_k_gt is not None else max(args.k_values)
        if top_k_gt < max(args.k_values):
            raise ValueError(f"--top-k-gt ({top_k_gt}) must be >= max(--k-values)")

    k_desc = f"fractions={args.k_fractions}" if args.k_fractions else f"k={args.k_values}"
    print(f"Tradeoff | task={task_id} | {game_cfg['name']} | {method_label} | "
          f"order={args.order} | {k_desc} | budgets={args.budget_values} | n_x={args.n_x_explains}")
    run_one_method(
        game_cfg=game_cfg, method_label=method_label, k_values=args.k_values,
        budget_values=args.budget_values, n_runs=args.n_runs,
        n_x_explains=args.n_x_explains, top_k_gt=top_k_gt, seed=args.seed,
        gt_dir=gt_dir, results_dir=results_dir, override=args.override,
        k_fractions=args.k_fractions, order=args.order,
    )
    print(f"\nResults -> {results_dir}")


if __name__ == "__main__":
    main()

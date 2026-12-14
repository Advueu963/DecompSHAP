"""Higher-order (order-3 / order-4) budget-vs-MSE benchmark.

The higher-order companion to ``benchmark_budget_mse.py``, which benchmarks pairwise
SII. It measures how accurately each method approximates the top-K order-``k`` SII
interactions as the budget grows, for ``k`` in ``{3, 4}`` (any ``k >= 2`` is accepted).

The method pool is deliberately small:

  * Baselines: the five joint baselines of the pairwise benchmark (``KernelSHAPIQ``,
    ``SHAPIQ``, ``SVARMIQ``, ``ProxySHAP``, ``ProxySPEX``), each run at
    ``max_order = order``.
  * Selection estimators at their best strategy only: each route-A selection
    approximator runs under the single coalition-sampling strategy that won the
    order-2 strategy sweep (:data:`BEST_STRATEGY`).
  * PolySHAP at frontier degrees ``order`` and ``order + 1``: a degree-``d``
    k-additive frontier cannot represent an order-``k`` interaction for ``d < k``,
    so the pool holds ``SelectionPolySHAP-deg{order}-set`` and
    ``SelectionPolySHAP-deg{order+1}-set`` (the latter probes whether over-specifying
    the frontier helps), both at PolySHAP's best strategy.
  * Optionally (``--include-selected``) the target-restricted baselines
    ``SelectedSHAPIQ`` / ``SelectedSVARMIQ``.

The pool can be restricted with ``--methods``; task ids index the resulting pool. The
shard, ground-truth and estimator machinery is that of ``benchmark_budget_mse.py``
(through its ``order`` parameters); only the method pool, the explainer's
``max_order`` and the default output directories differ.

Outputs (one order per run, separate directories):
    results/benchmark_higher_order_mse/order{order}/shards/{game}_{method}.json
    ground_truths_order{order}/{game_set}/{game}.json

After all tasks have finished, aggregate with the order-agnostic aggregator:
    uv run python experiments/plot/aggregate_budget_mse.py \\
        --results-dir results/benchmark_higher_order_mse/order3 --game-set local_xai

Usage:
    # Task counts, without loading any game data:
    uv run python experiments/benchmark_higher_order_mse.py --mode info --order 3

    # Full task-id -> (game, method) table:
    uv run python experiments/benchmark_higher_order_mse.py --mode dry-run --order 3

    # One (game, method) task with a reduced configuration:
    uv run python experiments/benchmark_higher_order_mse.py \\
        --order 3 --task-id 0 --game-set local_xai --n-x-explains 2

    # Selected methods on one game (task ids index the restricted pool):
    uv run python experiments/benchmark_higher_order_mse.py --order 4 \\
        --games CaliforniaHousing --methods SelectionSVARM-set@clustered SHAPIQ \\
        --task-id 0 --n-x-explains 2

    # Fill the ground-truth cache of one game only:
    uv run python experiments/benchmark_higher_order_mse.py --order 3 --mode gt-only \\
        --task-id 0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_budget_mse import (  # noqa: E402
    BASELINE_METHOD_NAMES,
    ROUTE_A_APPROXIMATORS,
    SELECTED_MONTECARLO_METHOD_NAMES,
    _NONTREE_GAME_SETS,
    _REPO_ROOT,
    _build_game_list,
    _build_instance_game,
    _load_game_setup,
    _load_or_compute_gt,
    _polyshap_degree,
    _process_method,
    _strategy_method_name,
    get_budgets,
    restrict_method_pool,
)

from shapiq.tree import InterventionalTreeExplainer  # noqa: E402

# ---------------------------------------------------------------------------
# Best sampling strategy per Selection method.
# ---------------------------------------------------------------------------
# Mirror of ``BEST_STRATEGY`` in ``experiments/plot/plot_budget_mse.py`` (the source
# of truth, determined empirically from the order-2 strategy sweep); the order-2
# winners are reused at the higher orders. It is duplicated here rather than imported
# because that module imports matplotlib, which a compute-only benchmark task should
# not need.
#
# Keep in sync by hand: ``experiments/plot/compute_best_strategy.py --check`` verifies
# this copy (it parses the dict literal without importing this module).
BEST_STRATEGY: dict[str, str] = {
    "SelectionKernelSHAP-set":    "per_target",
    "SelectionLeverageSHAP-set":  "per_target",
    "SelectionSVARM-set":         "clustered",
    "SelectionMonteCarlo-set":    "per_target",
    "SelectionProxySHAP-set":     "global",
    "SelectionPolySHAP-deg3-set": "clustered",
    # SelectionOddSHAP always pairs its sub-games, so per_target is the only
    # strategy it runs under the global / per_target dispatch.
    "SelectionOddSHAP-set":       "per_target",
}


# Games too wide for dense order-3/4 SII: the exact ground truth enumerates all
# interactions up to ``order``, which exhausts the memory at n > 1000, and order-4
# effects among more than 1000 features are of little interest anyway. Excluded from
# the higher-order benchmark by default; pass ``--include-large`` to force them in.
HIGHER_ORDER_EXCLUDE_GAMES: frozenset[str] = frozenset(
    {"tabarena_qsartidd11", "tabarena_hiva_agnostic", "tabarena_bioresponse"}
)


def higher_order_game_list(game_set: str, include_large: bool = False) -> list[dict]:
    """Return the effective game list for the higher-order benchmark.

    Same as :func:`benchmark_budget_mse._build_game_list` but with the very wide
    games in :data:`HIGHER_ORDER_EXCLUDE_GAMES` dropped unless ``include_large``.
    The order of the returned list defines the task-id -> (game, method) mapping.
    """
    games = _build_game_list(game_set)
    if include_large:
        return games
    return [g for g in games if g["name"] not in HIGHER_ORDER_EXCLUDE_GAMES]


def build_higher_order_method_names(order: int, include_selected: bool = False) -> list[str]:
    """Build the higher-order method pool: best-strategy selection + baselines.

    Each non-PolySHAP route-A selection approximator contributes a single
    ``@strategy``-tagged id at its :data:`BEST_STRATEGY` winner (``global`` stays
    bare).  PolySHAP contributes two entries, ``deg{order}`` and ``deg{order+1}``,
    at PolySHAP's best strategy, because the frontier degree must be ``>= order``.
    The five baselines are appended last (and run at ``max_order = order``).

    Args:
        order: Target interaction order (``>= 2``).
        include_selected: Append the target-restricted ``SelectedSHAPIQ`` /
            ``SelectedSVARMIQ`` last, so the task ids of the other methods do not
            move.

    Returns:
        Ordered list of method ids, consumed by the task-id mapping and
        :func:`benchmark_budget_mse._process_method`.
    """
    pool: list[str] = []
    for base in ROUTE_A_APPROXIMATORS:
        # PolySHAP entries are handled separately so their degree tracks ``order``.
        if _polyshap_degree(base) is not None:
            continue
        pool.append(_strategy_method_name(base, BEST_STRATEGY.get(base, "global")))

    poly_strategy = BEST_STRATEGY.get("SelectionPolySHAP-deg3-set", "clustered")
    for deg in (order, order + 1):
        pool.append(
            _strategy_method_name(f"SelectionPolySHAP-deg{deg}-set", poly_strategy)
        )

    pool.extend(BASELINE_METHOD_NAMES)
    if include_selected:
        pool.extend(SELECTED_MONTECARLO_METHOD_NAMES)
    return pool


def _build_explainer(game_cfg: dict, model: object, x_train: object,
                     class_index: int | None, order: int) -> InterventionalTreeExplainer | None:
    """Exact tree explainer of a tree-model game; ``None`` for the non-tree families,
    whose ground truth is computed from the per-instance game object."""
    if game_cfg["game_set"] in _NONTREE_GAME_SETS:
        return None
    print("  Building InterventionalTreeExplainer ...")
    return InterventionalTreeExplainer(
        model, x_train, index="SII", max_order=order, class_index=class_index
    )


def _default_results_dir(order: int) -> Path:
    """Default shard root of one order."""
    return _REPO_ROOT / "results" / "benchmark_higher_order_mse" / f"order{order}"


def _default_gt_dir(order: int) -> Path:
    """Default ground-truth cache root of one order."""
    return _REPO_ROOT / f"ground_truths_order{order}"


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser of the higher-order benchmark."""
    parser = argparse.ArgumentParser(
        description=(
            "Higher-order (order-3/4) budget-vs-MSE benchmark; one invocation runs one "
            "array task."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--order",
        type=int,
        default=3,
        help="Interaction order to benchmark (>= 2; typically 3 or 4).",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Task index (overrides SLURM_ARRAY_TASK_ID).",
    )
    parser.add_argument(
        "--game-set",
        choices=["local_xai", "tabarena", "all", "graph", "tabpfn", "image", "modalities"],
        default="local_xai",
        help="Which game set to benchmark ('graph' / 'tabpfn' / 'image' are the GNN, "
             "TabPFN and image-classifier games, 'modalities' all three; they are not "
             "part of 'all' and have their own task ids).",
    )
    parser.add_argument(
        "--games",
        nargs="+",
        default=None,
        metavar="GAME",
        help="Optional whitelist of explicit game names to benchmark.",
    )
    parser.add_argument(
        "--include-large",
        action="store_true",
        help=(
            "Include the very wide games excluded by default "
            f"({', '.join(sorted(HIGHER_ORDER_EXCLUDE_GAMES))}); their dense "
            "order-3/4 ground truth needs a very large amount of memory."
        ),
    )
    parser.add_argument(
        "--n-x-explains", type=int, default=30,
        help="Maximum number of x_explain points per game.",
    )
    parser.add_argument(
        "--n-runs", type=int, default=1,
        help="Independent random seeds per (x_explain, budget) pair.",
    )
    parser.add_argument(
        "--top-k", type=int, default=10,
        help="Number of top-K order-``order`` interactions used as the target set.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument(
        "--include-selected", action="store_true",
        help=(
            "Also benchmark SelectedSHAPIQ / SelectedSVARMIQ (SHAP-IQ / SVARM-IQ restricted "
            "to the target interactions), appended at the end of the method pool."
        ),
    )
    parser.add_argument(
        "--methods", nargs="+", default=None, metavar="M",
        help=(
            "Restrict the method pool to these method ids (kept in the order of the "
            "pool). Applied after the pool is built from --order and --include-selected, "
            "in every mode and parallelism, so task ids index the restricted pool. "
            "'--mode dry-run' lists the ids. Default: the full pool."
        ),
    )
    parser.add_argument(
        "--ablation", action="store_true",
        help="Ablation mode forwarded to the shared estimator factory.",
    )
    parser.add_argument(
        "--max-cube", type=int, default=2**16,
        help="Guard for enumerating strategies (max_sharing/clustered): skip an "
             "x_explain whose forced-union enumeration 2^|P| exceeds this.",
    )
    parser.add_argument(
        "--max-n", type=int, default=None,
        help="Guard for enumerating strategies: skip the whole (game, method) task "
             "when n exceeds this. Default: no limit.",
    )
    parser.add_argument(
        "--parallelism",
        choices=["game", "game_approx", "game_approx_explain"],
        default="game_approx",
        help="Parallelisation granularity (same semantics as the main benchmark).",
    )
    parser.add_argument(
        "--mode",
        choices=["approx", "info", "dry-run", "gt-only"],
        default="approx",
        help="'approx': run approximations; 'gt-only': precompute+cache GT only; "
             "'info': print task counts and exit; 'dry-run': print the task table.",
    )
    parser.add_argument(
        "--override", action="store_true",
        help="Recompute and overwrite existing shard files (default: skip existing).",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=None,
        help="Root directory for shard output "
             "(default: results/benchmark_higher_order_mse/order{order}).",
    )
    parser.add_argument(
        "--gt-dir", type=Path, default=None,
        help="Root directory for the ground-truth cache "
             "(default: ground_truths_order{order}).",
    )
    parser.add_argument(
        "--recompute-gt", action="store_true",
        help="Ignore any cached ground truth and recompute it.",
    )
    return parser


def main() -> None:
    """Parse CLI arguments and run one higher-order benchmark task."""
    parser = _build_parser()
    args = parser.parse_args()
    if args.order < 2:
        parser.error(f"--order must be >= 2, got {args.order}.")
    order: int = args.order

    results_dir: Path = args.results_dir or _default_results_dir(order)
    gt_dir: Path = args.gt_dir or _default_gt_dir(order)

    game_list = higher_order_game_list(args.game_set, args.include_large)
    if args.games is not None:
        whitelist = set(args.games)
        game_list = [g for g in game_list if g["name"] in whitelist]
        missing = sorted(whitelist - {g["name"] for g in game_list})
        if missing:
            raise ValueError("Unknown game(s) via --games: " + ", ".join(missing))
        if not game_list:
            raise ValueError("--games filtered out all games; nothing to benchmark.")

    method_pool = build_higher_order_method_names(
        order, include_selected=args.include_selected
    )
    method_names = restrict_method_pool(method_pool, args.methods, parser)
    n_games = len(game_list)
    n_approx = len(method_names)
    n_x = args.n_x_explains

    print(
        f"Order {order} | {len(method_pool)} methods/game "
        f"(selection@best-strategy + {len(BASELINE_METHOD_NAMES)} baselines): {method_pool}"
    )
    if args.methods is not None:
        print(f"--methods: restricted to {n_approx} method(s)/game: {method_names}")

    # ------------------------------------------------------------------ info
    if args.mode == "info":
        print(f"Task counts for game_set={args.game_set!r}, order={order}, n_x_explains={n_x}:")
        print(f"  game                {n_games:6d}  tasks  (--array 0-{n_games - 1})")
        print(
            f"  game_approx         {n_games * n_approx:6d}  tasks  "
            f"(--array 0-{n_games * n_approx - 1})"
        )
        print(
            f"  game_approx_explain {n_games * n_approx * n_x:6d}  tasks  "
            f"(--array 0-{n_games * n_approx * n_x - 1})"
        )
        return

    # --------------------------------------------------------------- dry-run
    if args.mode == "dry-run":
        if args.parallelism == "game":
            total = n_games
            print(f"Dry-run (parallelism=game): {total} tasks (order={order})")
            for tid in range(total):
                print(f"  task {tid:4d}: game={game_list[tid]['name']}  [all {n_approx} methods]")
        elif args.parallelism == "game_approx":
            total = n_games * n_approx
            print(f"Dry-run (parallelism=game_approx): {total} tasks (order={order})")
            for tid in range(total):
                g = game_list[tid // n_approx]
                m = method_names[tid % n_approx]
                print(f"  task {tid:4d}: game={g['name']}, method={m}")
        else:  # game_approx_explain
            total = n_games * n_approx * n_x
            print(f"Dry-run (parallelism=game_approx_explain): {total} tasks (order={order})")
            for tid in range(total):
                gm = tid // n_x
                g = game_list[gm // n_approx]
                m = method_names[gm % n_approx]
                print(f"  task {tid:6d}: game={g['name']}, method={m}, x_id={tid % n_x}")
        return

    # ------------------------------------------------ approx / gt-only: task
    task_id: int = (
        args.task_id if args.task_id is not None
        else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    )

    if args.parallelism == "game":
        game_cfg = game_list[task_id]
        methods_to_run = list(method_names)
        x_id_range_cfg: list[int] | None = None
        x_id_for_shard: int | None = None
    elif args.parallelism == "game_approx":
        game_cfg = game_list[task_id // n_approx]
        methods_to_run = [method_names[task_id % n_approx]]
        x_id_range_cfg = None
        x_id_for_shard = None
    else:  # game_approx_explain
        gm = task_id // n_x
        game_cfg = game_list[gm // n_approx]
        methods_to_run = [method_names[gm % n_approx]]
        x_id_for_shard = task_id % n_x
        x_id_range_cfg = [x_id_for_shard]

    print(
        f"Task {task_id} (parallelism={args.parallelism}, order={order}): "
        f"game={game_cfg['name']}, methods={methods_to_run}"
    )

    model, x_train, x_test, n, class_index = _load_game_setup(game_cfg, args.seed)
    n_x_actual = min(args.n_x_explains, len(x_test))
    budgets = get_budgets(n)

    # ------------------------------------------------------------- gt-only
    if args.mode == "gt-only":
        if args.parallelism != "game":
            print(
                f"  [gt-only] Note: parallelism={args.parallelism!r} only precomputes "
                "GT for the selected task's game."
            )
        print(f"  GT-only mode: precomputing order-{order} ground truth for "
              f"{n_x_actual} x_explain point(s).")
        explainer = _build_explainer(game_cfg, model, x_train, class_index, order)
        for x_id in range(n_x_actual):
            game = (
                _build_instance_game(game_cfg, x_test[x_id], model, x_train, class_index)
                if explainer is None else None
            )
            target_pairs, gt_values = _load_or_compute_gt(
                game_cfg=game_cfg,
                x_id=x_id,
                x_explain=x_test[x_id],
                explainer=explainer,
                top_k=args.top_k,
                gt_dir=gt_dir,
                compute_gt=True,
                recompute=args.recompute_gt,
                order=order,
                game=game,
            )
            print(
                f"  [gt-only] x_id={x_id}: cached {len(target_pairs)} order-{order} "
                f"interactions, max |SII|={max(abs(v) for v in gt_values.values()):.4f}"
            )
        return

    # Resolve x_id range now that the actual test-set size is known.
    if x_id_range_cfg is None:
        x_id_range = list(range(n_x_actual))
    else:
        x_id_range = [xid for xid in x_id_range_cfg if xid < n_x_actual]

    print(f"  n_players={n}, n_x_explains={len(x_id_range)}, order={order}, budgets={budgets}")
    explainer = _build_explainer(game_cfg, model, x_train, class_index, order)

    n_failed = 0
    for method_name in methods_to_run:
        try:
            _process_method(
                game_cfg=game_cfg,
                method_name=method_name,
                n=n,
                x_test=x_test,
                x_id_range=x_id_range,
                explainer=explainer,
                model=model,
                x_train=x_train,
                class_index=class_index,
                budgets=budgets,
                args=args,
                gt_dir=gt_dir,
                results_dir=results_dir,
                x_id_for_shard=x_id_for_shard,
                order=order,
            )
        except Exception:  # noqa: BLE001
            import traceback

            print(f"  [{method_name}] FAILED:")
            traceback.print_exc()
            n_failed += 1
    if n_failed:
        print(f"  WARNING: {n_failed}/{len(methods_to_run)} method(s) failed.")


if __name__ == "__main__":
    main()

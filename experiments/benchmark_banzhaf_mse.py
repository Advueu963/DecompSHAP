"""Banzhaf-interaction (BII) budget-vs-MSE benchmark.

The Banzhaf companion to ``benchmark_budget_mse.py``, which benchmarks SII. It measures
how accurately each method approximates the top-K cardinal Banzhaf interactions (BII)
as the budget grows. The game registries, the ground-truth cache and the shard and
estimator machinery are those of ``benchmark_budget_mse.py`` (through its ``index``
parameters); only the method pool, the explainer's ``index`` and the output
directories differ.

Method pool:
    The Selection decomposition ``phi_{i,j} = phi_i(v^{+j}) - phi_i(v^{-j})`` yields BII
    iff the base value estimator computes the Banzhaf value. KernelSHAP / LeverageSHAP
    only compute the Shapley value, and OddSHAP / PolySHAP build the Shapley kernel into
    their regression, so these four are not part of the pool. SVARM / MonteCarlo /
    ProxySHAP switch their base value to the Banzhaf value (``Selection*(index="BII")``).

    The baselines must emit the cardinal ``"BII"`` index directly: SHAPIQ and SVARMIQ do
    so natively; ProxySHAP and ProxySPEX produce it via their Möbius read-out (enabled in
    the vendored shapiq, see ``shapiq_sync_patches/``). KernelSHAPIQ has no Banzhaf index.

    At order 2 the pool is (3 Selection estimators x 4 sampling strategies) + 4 baselines
    = 16 methods/game, so the best strategy per estimator can be selected under BII.
    Higher orders (``--order 3`` / ``--order 4``) target the top-K order-``k`` BII. The
    decomposition recursion is index-agnostic, so the same base estimators apply; each
    Selection estimator then runs only at its best sampling strategy under BII
    (:data:`BANZHAF_BEST_STRATEGY`), giving 3 + 4 = 7 methods/game, a separate task-id
    space and ``..._order{k}`` output directories. The pool can be restricted with
    ``--methods``; task ids index the resulting pool.

Ground truth:
    Tree-model games: the exact interventional BII of
    ``InterventionalTreeExplainer(index="BII")``. Non-tree games (``--game-set
    graph|tabpfn|image|modalities``): ``ExactComputer`` on the fully enumerated games
    (tabpfn/image) and the GraphSHAP-IQ Möbius-sparsity routine (graph). The non-tree
    game sets have their own task-id space and default output directories.

Outputs::

    results/benchmark_banzhaf_mse/shards/{game}_{method}.json
    ground_truths_banzhaf/{game_set}/{game}.json
    results/benchmark_banzhaf_mse_modalities/shards/...   (non-tree game sets)
    ground_truths_banzhaf_modalities/{game_set}/{game}.json

After all tasks have finished, aggregate with the index-agnostic aggregator and plot::

    uv run python experiments/plot/aggregate_budget_mse.py \\
        --results-dir results/benchmark_banzhaf_mse
    uv run python paper_plot_scripts/plot_banzhaf_grid.py

Usage::

    # Task counts and the task-id -> (game, method) table:
    uv run python experiments/benchmark_banzhaf_mse.py --mode info --game-set local_xai
    uv run python experiments/benchmark_banzhaf_mse.py --mode dry-run --game-set local_xai

    # One (game, method) task with a reduced configuration:
    uv run python experiments/benchmark_banzhaf_mse.py --task-id 0 --game-set local_xai \\
        --n-x-explains 2

    # Selected methods at order 3 on one game (task ids index the restricted pool):
    uv run python experiments/benchmark_banzhaf_mse.py --order 3 \\
        --games CaliforniaHousing --methods SelectionSVARM-set@clustered SHAPIQ \\
        --task-id 0 --n-x-explains 2

    # Fill the ground-truth cache of one game only:
    uv run python experiments/benchmark_banzhaf_mse.py --mode gt-only --task-id 0
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_budget_mse import (  # noqa: E402
    _NONTREE_GAME_SETS,
    _REPO_ROOT,
    _build_game_list,
    _build_instance_game,
    _load_game_setup,
    _load_or_compute_gt,
    _process_method,
    get_budgets,
    restrict_method_pool,
)

from shapiq.tree import InterventionalTreeExplainer  # noqa: E402

# The interaction index this benchmark targets.
INDEX = "BII"

# ---------------------------------------------------------------------------
# Method pool (16 methods/game: 3 Selection x 4 strategies + 4 baselines)
# ---------------------------------------------------------------------------
# Selection variants whose base value estimator can compute the Banzhaf value, each
# under all four sampling strategies (strategy-major, like ``build_method_names`` of
# benchmark_budget_mse.py), so the best strategy per approximator is selected under
# BII instead of assuming the SII ranking. The bare id is the "global" strategy.
BANZHAF_SELECTION_METHODS: list[str] = [
    "SelectionSVARM-set",
    "SelectionMonteCarlo-set",
    "SelectionProxySHAP-set",
    "SelectionSVARM-set@per_target",
    "SelectionMonteCarlo-set@per_target",
    "SelectionProxySHAP-set@per_target",
    "SelectionSVARM-set@max_sharing",
    "SelectionMonteCarlo-set@max_sharing",
    "SelectionProxySHAP-set@max_sharing",
    "SelectionSVARM-set@clustered",
    "SelectionMonteCarlo-set@clustered",
    "SelectionProxySHAP-set@clustered",
]

# Baselines that emit the cardinal BII index directly (KernelSHAPIQ has no Banzhaf
# index); ProxySHAP / ProxySPEX produce BII via their Möbius read-out.
BANZHAF_BASELINE_METHODS: list[str] = [
    "SHAPIQ",
    "SVARMIQ",
    "ProxySHAP",
    "ProxySPEX",
]


# Best sampling strategy per Selection estimator under BII (lowest mean rank in the
# order-2 strategy sweep over all games). Orders >= 3 run only this strategy, as
# ``BEST_STRATEGY`` does in benchmark_higher_order_mse.py.
BANZHAF_BEST_STRATEGY: dict[str, str] = {
    "SelectionSVARM-set":      "clustered",
    "SelectionMonteCarlo-set": "clustered",
    "SelectionProxySHAP-set":  "clustered",
}


def build_banzhaf_method_names(order: int = 2) -> list[str]:
    """Return the ordered Banzhaf method pool (selection first, then baselines).

    The order of the returned list defines the task-id -> (game, method) mapping.

    Args:
        order: Interaction order. Order 2 runs the full strategy sweep (16 methods);
            higher orders run each Selection estimator at its BII-best strategy only
            (7 methods).

    Returns:
        Ordered list of method ids.
    """
    if order == 2:
        return [*BANZHAF_SELECTION_METHODS, *BANZHAF_BASELINE_METHODS]
    selection = [f"{base}@{strategy}" for base, strategy in BANZHAF_BEST_STRATEGY.items()]
    return [*selection, *BANZHAF_BASELINE_METHODS]


# Game-set selectors of the non-tree families (see benchmark_budget_mse.py). They are
# never part of "all" and write to their own directories, as in the SII benchmark.
_MODALITY_SELECTORS: frozenset[str] = frozenset({*_NONTREE_GAME_SETS, "modalities"})


def _dir_suffix(game_set: str, order: int) -> str:
    """Suffix of the default output directories for a game set and an order."""
    suffix = "_modalities" if game_set in _MODALITY_SELECTORS else ""
    return suffix if order == 2 else f"{suffix}_order{order}"


def _default_results_dir(game_set: str = "all", order: int = 2) -> Path:
    """Default shard root for a game set and an order."""
    return _REPO_ROOT / "results" / f"benchmark_banzhaf_mse{_dir_suffix(game_set, order)}"


def _default_gt_dir(game_set: str = "all", order: int = 2) -> Path:
    """Default ground-truth cache root for a game set and an order."""
    return _REPO_ROOT / f"ground_truths_banzhaf{_dir_suffix(game_set, order)}"


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser of the Banzhaf benchmark."""
    parser = argparse.ArgumentParser(
        description=(
            "Banzhaf-interaction (BII) budget-vs-MSE benchmark; one invocation runs one "
            "array task."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--task-id", type=int, default=None,
        help="Task index (overrides SLURM_ARRAY_TASK_ID).",
    )
    parser.add_argument(
        "--game-set",
        choices=["local_xai", "tabarena", "all", "graph", "tabpfn", "image", "modalities"],
        default="local_xai",
        help="Which game set to benchmark ('graph'/'tabpfn'/'image' = the GNN / TabPFN / "
             "image-classifier families, 'modalities' = all three; NOT part of 'all').",
    )
    parser.add_argument(
        "--games", nargs="+", default=None, metavar="GAME",
        help="Optional whitelist of explicit game names to benchmark.",
    )
    parser.add_argument(
        "--order", type=int, choices=[2, 3, 4], default=2,
        help="Interaction order of the targets. Orders 3/4 run each Selection estimator "
             "at its BII-best strategy only and write to ..._order{k} directories.",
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
        help="Number of top-K pairs (by |BII|) used as the target set.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument(
        "--methods", nargs="+", default=None, metavar="M",
        help=(
            "Restrict the method pool to these method ids (kept in the order of the "
            "pool). Applied after the pool is built from --order, in every mode and "
            "parallelism, so task ids index the restricted pool. '--mode dry-run' lists "
            "the ids. Default: the full pool."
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
        "--mode", choices=["approx", "info", "dry-run", "gt-only"], default="approx",
        help="'approx': run approximations; 'gt-only': precompute+cache GT only; "
             "'info': print task counts and exit; 'dry-run': print the task table.",
    )
    parser.add_argument(
        "--override", action="store_true",
        help="Recompute and overwrite existing shard files (default: skip existing).",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=None,
        help="Root directory for shard output (default: results/benchmark_banzhaf_mse, "
             "or ..._modalities for the non-tree game sets).",
    )
    parser.add_argument(
        "--gt-dir", type=Path, default=None,
        help="Root directory for the ground-truth cache (default: ground_truths_banzhaf, "
             "or ..._modalities for the non-tree game sets).",
    )
    parser.add_argument(
        "--recompute-gt", action="store_true",
        help="Ignore any cached ground truth and recompute it.",
    )
    return parser


def main() -> None:
    """Parse CLI arguments and run one Banzhaf benchmark task."""
    parser = _build_parser()
    args = parser.parse_args()
    order: int = args.order

    results_dir: Path = args.results_dir or _default_results_dir(args.game_set, order)
    gt_dir: Path = args.gt_dir or _default_gt_dir(args.game_set, order)

    game_list = _build_game_list(args.game_set)
    if args.games is not None:
        whitelist = set(args.games)
        game_list = [g for g in game_list if g["name"] in whitelist]
        missing = sorted(whitelist - {g["name"] for g in game_list})
        if missing:
            raise ValueError("Unknown game(s) via --games: " + ", ".join(missing))
        if not game_list:
            raise ValueError("--games filtered out all games; nothing to benchmark.")

    method_pool = build_banzhaf_method_names(order)
    method_names = restrict_method_pool(method_pool, args.methods, parser)
    n_games = len(game_list)
    n_approx = len(method_names)
    n_x = args.n_x_explains

    print(
        f"Banzhaf (index={INDEX}, order={order}) | {len(method_pool)} methods/game "
        f"({len(method_pool) - len(BANZHAF_BASELINE_METHODS)} selection + "
        f"{len(BANZHAF_BASELINE_METHODS)} baselines): {method_pool}"
    )
    if args.methods is not None:
        print(f"--methods: restricted to {n_approx} method(s)/game: {method_names}")

    # ------------------------------------------------------------------ info
    if args.mode == "info":
        print(f"Task counts for game_set={args.game_set!r}, n_x_explains={n_x}:")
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
            print(f"Dry-run (parallelism=game): {total} tasks")
            for tid in range(total):
                print(f"  task {tid:4d}: game={game_list[tid]['name']}  [all {n_approx} methods]")
        elif args.parallelism == "game_approx":
            total = n_games * n_approx
            print(f"Dry-run (parallelism=game_approx): {total} tasks")
            for tid in range(total):
                g = game_list[tid // n_approx]
                m = method_names[tid % n_approx]
                print(f"  task {tid:4d}: game={g['name']}, method={m}")
        else:  # game_approx_explain
            total = n_games * n_approx * n_x
            print(f"Dry-run (parallelism=game_approx_explain): {total} tasks")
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
        f"Task {task_id} (parallelism={args.parallelism}, index={INDEX}): "
        f"game={game_cfg['name']}, methods={methods_to_run}"
    )

    model, x_train, x_test, n, class_index = _load_game_setup(game_cfg, args.seed)
    n_x_actual = min(args.n_x_explains, len(x_test))
    budgets = get_budgets(n)
    # Non-tree games have no tree explainer: their exact BII comes from the per-instance
    # game object (ExactComputer / GraphSHAP-IQ), built inside the shared helpers.
    is_nontree = game_cfg["game_set"] in _NONTREE_GAME_SETS

    # ------------------------------------------------------------- gt-only
    if args.mode == "gt-only":
        if args.parallelism != "game":
            print(
                f"  [gt-only] Note: parallelism={args.parallelism!r} only precomputes "
                "GT for the selected task's game."
            )
        print(f"  GT-only mode: precomputing {INDEX} ground truth for "
              f"{n_x_actual} x_explain point(s).")
        if is_nontree:
            explainer = None
        else:
            print("  Building InterventionalTreeExplainer ...")
            explainer = InterventionalTreeExplainer(
                model, x_train, index=INDEX, max_order=order, class_index=class_index
            )
        for x_id in range(n_x_actual):
            game = (
                _build_instance_game(game_cfg, x_test[x_id], model, x_train, class_index)
                if is_nontree
                else None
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
                index=INDEX,
            )
            print(
                f"  [gt-only] x_id={x_id}: cached {len(target_pairs)} pairs, "
                f"max |{INDEX}|={max(abs(v) for v in gt_values.values()):.4f}"
            )
        return

    # Resolve x_id range now that the actual test-set size is known.
    if x_id_range_cfg is None:
        x_id_range = list(range(n_x_actual))
    else:
        x_id_range = [xid for xid in x_id_range_cfg if xid < n_x_actual]

    print(f"  n_players={n}, n_x_explains={len(x_id_range)}, index={INDEX}, budgets={budgets}")
    if is_nontree:
        explainer = None
    else:
        print("  Building InterventionalTreeExplainer ...")
        explainer = InterventionalTreeExplainer(
            model, x_train, index=INDEX, max_order=order, class_index=class_index
        )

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
                index=INDEX,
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

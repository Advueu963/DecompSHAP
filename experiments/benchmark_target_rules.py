"""Budget-vs-MSE benchmark under different target rules.

The main benchmarks estimate the ten largest interactions of every explained instance.
This driver repeats the comparison of the Decomp estimators and the joint baselines for
other choices of the targets, at interaction order 2, 3 or 4 (``--order``):

  top     the ten interactions of largest absolute ground truth
  random  ten drawn uniformly from the interactions with a non-zero ground truth (the
          tree ground truth omits the structurally-zero ones)
  mixed   the five largest plus five drawn uniformly from all other interactions

The draws are seeded by the game, the instance and the order, so every method of a rule
is scored on the same targets.

Methods: every Decomp estimator at its best sampling strategy and the five joint
baselines, on the tree-model games of :data:`GAMES`, three explained instances and a
ten-point budget grid up to 16,384 model evaluations (all adjustable on the command
line). One task (``--task-id``, or ``SLURM_ARRAY_TASK_ID``) runs one (game, method) pair.

Outputs, per order and rule under ``results/benchmark_target_rules/order<k>/<rule>``:
    shards/<game>_<method>.json   same schema as the main benchmark; the errors are the
                                  plain MSE over the rule's targets
    targets/<game>_<x_id>.json    the targets of the instance, their ground truth and
                                  ``top10_energy``, the mean squared ground truth of the
                                  ten largest interactions

``paper_plot_scripts/plot_gap_by_order.py`` divides every error by ``top10_energy``, so
all rules share one error scale.

The ground truth of all interactions of the order is cached once per game in
``ground_truths_all_order<k>`` and shared by the three rules; ``--mode gt-only`` fills
it ahead of the runs (one task per game).

Usage:
    uv run python experiments/benchmark_target_rules.py --mode info
    uv run python experiments/benchmark_target_rules.py --order 3 --mode gt-only --task-id 0
    uv run python experiments/benchmark_target_rules.py --order 3 --targets random --task-id 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_budget_mse as budget_mse  # noqa: E402
from benchmark_budget_mse import (  # noqa: E402
    ALL_INTERACTIONS,
    InterventionalTreeExplainer,
    _build_game_list,
    _load_game_setup,
    _load_or_compute_gt,
    _polyshap_degree,
    _process_method,
    get_budgets,
    restrict_method_pool,
)
from benchmark_higher_order_mse import build_higher_order_method_names  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent

TARGET_RULES: tuple[str, ...] = ("top", "random", "mixed")
GAMES: tuple[str, ...] = (
    "AdultCensus", "BreastCancer", "tabarena_diabetes130us", "Corrgroups60", "NHANESI",
    "CommunitiesAndCrime",
)
MAX_BUDGET: int = 16384
N_BUDGET_STEPS: int = 10

Interaction = tuple[int, ...]


def build_method_names(order: int) -> list[str]:
    """Decomp estimators at their best sampling strategy, then the joint baselines."""
    return [m for m in build_higher_order_method_names(order)
            if _polyshap_degree(m.split("@", 1)[0]) is None]


def _draw(n: int, order: int, size: int, rng: np.random.Generator, *,
          exclude: frozenset[Interaction] = frozenset(),
          allowed: frozenset[Interaction] | None = None) -> list[Interaction]:
    """Draw ``size`` distinct order-``order`` subsets of ``range(n)`` uniformly.

    Rejection sampling, so the C(n, order) subsets are never enumerated. A subset in
    ``exclude`` or, when ``allowed`` is given, outside of it is rejected.
    """
    drawn: set[Interaction] = set()
    while len(drawn) < size:
        candidate = tuple(sorted(rng.choice(n, size=order, replace=False).tolist()))
        if candidate not in exclude and (allowed is None or candidate in allowed):
            drawn.add(candidate)
    return sorted(drawn)


def select_targets(rule: str, ranked: list[Interaction], n: int, order: int, top_k: int,
                   game_name: str, x_id: int) -> list[Interaction]:
    """Targets of one instance under ``rule``.

    Args:
        rule: One of :data:`TARGET_RULES`.
        ranked: The interactions with a non-zero ground truth, largest magnitude first.
        n: Number of players.
        order: Interaction order.
        top_k: Number of targets.
        game_name: Game name, part of the seed.
        x_id: Instance id, part of the seed.

    Returns:
        The sorted list of target interactions.
    """
    seed = f"{game_name}|{x_id}" + ("" if order == 2 else f"|o{order}")
    if rule == "top":
        return sorted(ranked[:top_k])
    if rule == "random":
        if len(ranked) <= top_k:
            return sorted(ranked)
        rng = np.random.default_rng(zlib.crc32(seed.encode()))
        if order == 2:
            nonzero = set(ranked)
            pool = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) in nonzero]
            return sorted(pool[i] for i in rng.choice(len(pool), size=top_k, replace=False))
        return _draw(n, order, top_k, rng, allowed=frozenset(ranked))
    # mixed: half from the top, half uniform over all other interactions
    top = ranked[: top_k // 2]
    seed = f"{game_name}|{x_id}|mixed" + ("" if order == 2 else f"|o{order}")
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    if order == 2:
        rest = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in set(top)]
        size = min(top_k - len(top), len(rest))
        return sorted(top + [rest[i] for i in rng.choice(len(rest), size=size, replace=False)])
    return sorted(top + _draw(n, order, top_k - len(top), rng, exclude=frozenset(top)))


def _write_json(path: Path, content: dict) -> None:
    """Write ``content`` atomically, so parallel tasks never read a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(content))
    os.replace(tmp, path)


def make_target_rule(rule: str, game_name: str, n: int, order: int, top_k: int,
                     targets_dir: Path) -> budget_mse.TargetRule:
    """Target rule for :func:`benchmark_budget_mse._process_method`.

    Besides selecting the targets it records them, with their ground truth and the
    instance's top-``top_k`` energy, in ``targets_dir``.
    """
    def rule_fn(x_id: int, ground_truth: dict[Interaction, float]) -> list[Interaction]:
        ranked = sorted(sorted(ground_truth), key=lambda t: abs(ground_truth[t]), reverse=True)
        targets = select_targets(rule, ranked, n, order, top_k, game_name, x_id)
        # an interaction missing from the tree ground truth is structurally zero
        for target in targets:
            ground_truth.setdefault(target, 0.0)
        _write_json(targets_dir / f"{game_name}_{x_id:03d}.json", {
            "game": game_name, "x_id": x_id, "order": order, "rule": rule,
            "targets": [list(t) for t in targets],
            "gt": [float(ground_truth[t]) for t in targets],
            "top10_energy": float(np.mean([ground_truth[t] ** 2 for t in ranked[:top_k]])),
        })
        return targets

    return rule_fn


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--order", type=int, default=2, choices=[2, 3, 4],
                        help="Interaction order of the targets.")
    parser.add_argument("--targets", choices=TARGET_RULES, default="top",
                        help="Target rule.")
    parser.add_argument("--task-id", type=int, default=None,
                        help="Index of the (game, method) pair, or of the game with "
                             "--mode gt-only (default: $SLURM_ARRAY_TASK_ID, else 0).")
    parser.add_argument("--games", nargs="+", default=list(GAMES), metavar="GAME",
                        help="Tree-model games to run on.")
    parser.add_argument("--methods", nargs="+", default=None, metavar="M",
                        help="Restrict the method pool to these ids.")
    parser.add_argument("--n-x-explains", type=int, default=3,
                        help="Number of explained instances per game.")
    parser.add_argument("--n-runs", type=int, default=1,
                        help="Independent runs per (instance, budget).")
    parser.add_argument("--top-k", type=int, default=10, help="Number of targets.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-budget", type=int, default=MAX_BUDGET,
                        help="Largest budget of the grid (clipped by 2^n).")
    parser.add_argument("--n-budget-steps", type=int, default=N_BUDGET_STEPS,
                        help="Points of the log-spaced budget grid.")
    parser.add_argument("--pivot-selection", choices=["greedy", "random"], default="greedy",
                        help="Pivot rule of the global / per_target sampling strategies.")
    parser.add_argument("--max-cube", type=int, default=2**16,
                        help="Enumerating strategies skip an instance whose forced-union "
                             "enumeration 2^|P| exceeds this.")
    parser.add_argument("--max-n", type=int, default=None,
                        help="Enumerating strategies skip games with more players.")
    parser.add_argument("--mode", choices=["approx", "gt-only", "info"], default="approx",
                        help="'approx': run one task; 'gt-only': cache the ground truth "
                             "of one game; 'info': print the task table.")
    parser.add_argument("--override", action="store_true",
                        help="Recompute an existing shard instead of resuming it.")
    parser.add_argument("--recompute-gt", action="store_true",
                        help="Ignore the cached ground truth and recompute it.")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Default: results/benchmark_target_rules/order<k>/<rule>.")
    parser.add_argument("--gt-dir", type=Path, default=None,
                        help="Default: ground_truths_all_order<k>.")
    return parser


def main() -> None:
    """Parse the command line and run one task."""
    parser = _build_parser()
    args = parser.parse_args()
    args.ablation = False
    order: int = args.order
    results_dir: Path = args.results_dir or (
        _REPO_ROOT / "results" / "benchmark_target_rules" / f"order{order}" / args.targets)
    gt_dir: Path = args.gt_dir or _REPO_ROOT / f"ground_truths_all_order{order}"

    by_name = {game["name"]: game for game in _build_game_list("all")}
    unknown = [name for name in args.games if name not in by_name]
    if unknown:
        parser.error(f"--games: not a tree-model game: {', '.join(unknown)}")
    games = [by_name[name] for name in args.games]
    methods = restrict_method_pool(build_method_names(order), args.methods, parser)

    if args.mode == "info":
        print(f"order {order}, targets {args.targets!r}: {len(games)} games x "
              f"{len(methods)} methods = {len(games) * len(methods)} tasks "
              f"(gt-only: {len(games)} tasks)")
        for task, (game, method) in enumerate((g, m) for g in games for m in methods):
            print(f"  task {task:3d}: game={game['name']}, method={method}")
        return

    task_id = (args.task_id if args.task_id is not None
               else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    game_cfg = games[task_id] if args.mode == "gt-only" else games[task_id // len(methods)]
    model, x_train, x_test, n, class_index = _load_game_setup(game_cfg, args.seed)
    x_ids = list(range(min(args.n_x_explains, len(x_test))))
    explainer = InterventionalTreeExplainer(
        model, x_train, index="SII", max_order=order, class_index=class_index)

    if args.mode == "gt-only":
        for x_id in x_ids:
            interactions, _ = _load_or_compute_gt(
                game_cfg, x_id, x_test[x_id], explainer, ALL_INTERACTIONS, gt_dir,
                compute_gt=True, recompute=args.recompute_gt, order=order)
            print(f"  [gt-only] {game_cfg['name']} x_id={x_id}: {len(interactions)} "
                  f"order-{order} interactions cached")
        return

    method = methods[task_id % len(methods)]
    budget_mse._PIVOT_SELECTION = args.pivot_selection
    budgets = get_budgets(n, max_budget_cap=args.max_budget, n_steps=args.n_budget_steps)
    print(f"Task {task_id}: game={game_cfg['name']} (n={n}), method={method}, order={order}, "
          f"targets={args.targets}, budgets={budgets}")
    try:
        _process_method(
            game_cfg=game_cfg, method_name=method, n=n, x_test=x_test, x_id_range=x_ids,
            explainer=explainer, model=model, x_train=x_train, class_index=class_index,
            budgets=budgets, args=args, gt_dir=gt_dir, results_dir=results_dir, order=order,
            select_targets=make_target_rule(args.targets, game_cfg["name"], n, order,
                                            args.top_k, results_dir / "targets"),
        )
    except Exception:  # noqa: BLE001
        print(f"  [{method}] FAILED:")
        traceback.print_exc()
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

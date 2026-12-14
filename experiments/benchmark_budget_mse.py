"""Budget-vs-MSE benchmark of the Selection estimators against the joint baselines.

For every game and explained instance, the targets are the top-K interactions by
absolute exact value (pairwise SII by default). Each method estimates them on a
log-spaced budget axis and the mean squared error over the targets is recorded.

One invocation runs one task, selected by ``--task-id`` (or ``SLURM_ARRAY_TASK_ID``).
Three task granularities are supported (``--parallelism``):

  game
      One task per game; loops over all methods and all explained instances.
      Number of tasks = N_GAMES.

  game_approx  [default]
      One task per (game, method); loops over all explained instances.
      Number of tasks = N_GAMES x N_METHODS.

  game_approx_explain
      One task per (game, method, explained instance); loops over the budgets only.
      Number of tasks = N_GAMES x N_METHODS x N_X.

The method pool is built from ``--strategies`` and the ``--include-*`` flags and can be
restricted with ``--methods``; task ids always index the resulting pool.

Each task writes one shard per (game, method) to ``{results_dir}/shards/``:
  game / game_approx:        {game}_{method}.json
  game_approx_explain:       {game}_{method}_{x_id:03d}.json

The ground truth is computed once per (game, explained instance) and cached in
``{gt_dir}/{game_set}/{game}.json``: ``InterventionalTreeExplainer`` for the tree-model
games, ``ExactComputer`` for the precomputed TabPFN / image games and the GraphSHAP-IQ
routine for the GNN games. Cache writes are serialised with a lock file and are atomic,
so tasks of the same game can run concurrently.

After all tasks have finished, aggregate the shards with:
    uv run python experiments/plot/aggregate_budget_mse.py

Usage:
    # Task counts, without loading any game data:
    uv run python experiments/benchmark_budget_mse.py --mode info

    # Full task-id -> (game, method) table:
    uv run python experiments/benchmark_budget_mse.py --mode dry-run --strategies all

    # One (game, method) task with a reduced configuration:
    uv run python experiments/benchmark_budget_mse.py --task-id 0 --n-x-explains 2

    # Selected methods on one game (task ids index the restricted pool):
    uv run python experiments/benchmark_budget_mse.py --games CaliforniaHousing \\
        --strategies all --methods SelectionKernelSHAP-set@per_target SHAPIQ \\
        --task-id 0 --n-x-explains 2 --n-budget-steps 6

    # One (game, method, explained instance) task:
    uv run python experiments/benchmark_budget_mse.py \\
        --parallelism game_approx_explain --task-id 0 --n-x-explains 2

    # Fill the ground-truth cache of one game only:
    uv run python experiments/benchmark_budget_mse.py --mode gt-only --task-id 0
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import resource
import sys
import time
import tracemalloc
import warnings
from collections.abc import Callable
from pathlib import Path

# The ShaplEIG estimators run torch/gpytorch/botorch, which bundle their own OpenMP
# runtime, as do the tree/sklearn game models. On macOS the two thread pools clash and
# abort the process, so OpenMP is forced single-threaded when ``--include-shapleig`` is
# on the command line. This must happen before numpy/torch/lightgbm are imported; all
# other runs keep full threading.
if "--include-shapleig" in sys.argv:
    for _thread_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(_thread_var, "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

# torch must be imported before lightgbm: on macOS the reverse order can segfault in a
# Gaussian-process fit (OpenMP initialisation order). Without the optional ``shapleig``
# extra the import is skipped.
try:
    import torch  # noqa: F401
except ImportError:
    pass

# Makes the sibling helper module ``_graph_games`` importable when this module is
# imported from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message="Not all budget is required")

import lightgbm as lgb  # noqa: E402

from shapiq.approximator import (  # noqa: E402
    KernelSHAPIQ,
    PermutationSamplingSII,
    ProxySHAP,
    SHAPIQ,
    SVARMIQ,
)
from shapiq.approximator.sparse.proxyspex import ProxySPEX  # noqa: E402
from shapiq.tree import InterventionalGame, InterventionalTreeExplainer  # noqa: E402
from shapiq_games.benchmark.local_xai.benchmark_tabular import (  # noqa: E402
    Ionosphere,
    Mushroom,
    TabArenaAirlineSatisfaction,
    TabArenaAnneal,
    TabArenaCouponRecommendation,
    TabArenaCreditCardDefault,
    TabArenaCreditG,
    TabArenaDiabetes130us,
    TabArenaCoil2000,
    TabArenaHeloc,
    TabArenaJm1,
    TabArenaMarketingCampaign,
    TabArenaNaticusdroid,
    TabArenaApsFailure,
    TabArenaBioresponse,
    TabArenaQsarBiodeg,
    TabArenaBankruptcy,
    TabArenaHivaAgnostic,
    TabArenaKddcup09,
    TabArenaMic,
    TabArenaQsarTid11,
    TabArenaSplice,
    TabArenaStudentsDropout,
    TabArenaSuperconductivity,
    TabArenaTaiwaneseBankruptcy,
    Thyroid,
)
from shapiq_games.benchmark.setup import GameBenchmarkSetup  # noqa: E402

from selection_shap import (  # noqa: E402
    SelectionKernelSHAP,
    SelectionLeverageSHAP,
    SelectionMonteCarlo,
    SelectionOddSHAP,
    SelectionPolySHAP,
    SelectionCentralShaplEIG,
    SelectionSHAPIQ,
    SelectionShaplEIG,
    SelectionSVARM,
    SelectedSHAPIQ,
    SelectedSVARMIQ,
    SelectionProxySHAP,
)
from selection_shap.pivots import v_assignment_max_independent  # noqa: E402
from selection_shap.polyshap import ExplanationFrontierGenerator  # noqa: E402

# Repository root (the parent of ``experiments/``).
_REPO_ROOT = Path(__file__).parent.parent


def _max_rss_mb() -> float:
    """Return this process' peak resident set size in MB."""
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return max_rss / 1024**2
    return max_rss / 1024


def _cpu_percent(cpu_s: float, wall_s: float) -> float:
    """Return process CPU utilization as percent of one core."""
    if not math.isfinite(cpu_s) or not math.isfinite(wall_s) or wall_s <= 0:
        return float("nan")
    return 100.0 * cpu_s / wall_s


# ---------------------------------------------------------------------------
# Method pool
# ---------------------------------------------------------------------------
# Selection estimators that consume a shared pre-sampled coalition batch and can
# therefore be crossed with every sampling strategy (see ``SAMPLING_STRATEGIES``).
SELECTION_METHOD_NAMES: list[str] = [
    "SelectionKernelSHAP-set",
    "SelectionLeverageSHAP-set",
    "SelectionSVARM-set",
    "SelectionMonteCarlo-set",
    "SelectionProxySHAP-set",
    # No degree-2 PolySHAP: with paired sampling the order-2 polynomial regression is
    # identical to KernelSHAP / LeverageSHAP (depending on the weights).
    "SelectionPolySHAP-deg3-set",
    "SelectionOddSHAP-set",
]

# Joint baselines: one call estimates all interactions up to the benchmark order.
BASELINE_METHOD_NAMES: list[str] = [
    "KernelSHAPIQ",
    "SHAPIQ",
    "SVARMIQ",
    "ProxySHAP",
    "ProxySPEX",
]

# ShaplEIG estimators (torch-dependent, opt-in via ``--include-shapleig``). ShaplEIG
# chooses its own coalitions by Bayesian experimental design, so it is not crossed with
# the sampling strategies. ``SelectionShaplEIG-set`` fits 2·|P| independent GPs, one
# per sub-game; ``SelectionCentralShaplEIG-set`` fits one GP on the full game and reads
# every sub-game out of it. Appended after the baselines, so the flag never shifts the
# task id of another method.
CALLABLE_METHOD_NAMES: list[str] = [
    "SelectionShaplEIG-set",
    "SelectionCentralShaplEIG-set",
]

# ShaplEIG fits an O(t^3) Gaussian-process surrogate and refits its hyperparameters
# along the design loop, so it is skipped on games with more players than this.
SHAPLEIG_MAX_N: int = 32

# SHAP-IQ / SVARM-IQ restricted to the target interactions (any order): the same
# coalitions and the same estimates of the targets as SHAPIQ / SVARMIQ, without the
# estimation of the non-target interactions. They are the like-for-like cost baselines
# of the Selection Monte Carlo estimators. Opt-in via ``--include-selected`` and
# appended at the very end of the method pool.
SELECTED_MONTECARLO_METHOD_NAMES: list[str] = [
    "SelectedSHAPIQ",
    "SelectedSVARMIQ",
]

# ---------------------------------------------------------------------------
# Sampling-strategy axis
# ---------------------------------------------------------------------------
# The route-A selection approximators (those that support ``approximate_given``) can
# each be run under any of the four coalition-sampling strategies of
# ``SelectionSHAPIQ``; the baselines are run once.
ROUTE_A_APPROXIMATORS: list[str] = list(SELECTION_METHOD_NAMES)

# ``global`` is the default strategy and keeps the bare method id (e.g.
# ``SelectionKernelSHAP-set``); the others append an ``@strategy`` tag.
SAMPLING_STRATEGIES: list[str] = ["global", "per_target", "max_sharing", "clustered"]

# Strategies that enumerate the forced union ``P`` (cube ``2**|P|``); guarded via
# ``--max-cube`` / ``--max-n`` so they degrade gracefully on large games.
ENUMERATING_STRATEGIES: frozenset[str] = frozenset({"max_sharing", "clustered"})

_STRATEGY_SEP = "@"


def _strategy_method_name(base: str, strategy: str) -> str:
    """Method id for a (route-A approximator, strategy) pair.

    ``global`` keeps the bare base name; every other strategy appends ``@{strategy}``
    (e.g. ``SelectionOddSHAP-set@max_sharing``).
    """
    return base if strategy == "global" else f"{base}{_STRATEGY_SEP}{strategy}"


def _split_strategy(method_name: str) -> tuple[str, str]:
    """Split a method id into ``(base_method, strategy)``; default ``global``."""
    if _STRATEGY_SEP in method_name:
        base, strategy = method_name.split(_STRATEGY_SEP, 1)
        return base, strategy
    return method_name, "global"


def resolve_strategies(strategies: list[str] | None) -> list[str]:
    """Expand the ``--strategies`` CLI value into canonical strategy names.

    ``"all"`` expands to every strategy; duplicates are removed and the result is
    returned in the canonical ``SAMPLING_STRATEGIES`` order so task-id mapping is
    deterministic.
    """
    if not strategies:
        return ["global"]
    if "all" in strategies:
        return list(SAMPLING_STRATEGIES)
    chosen = set(strategies)
    return [s for s in SAMPLING_STRATEGIES if s in chosen]


def build_method_names(
    strategies: list[str] | None,
    include_shapleig: bool = False,
    include_selected: bool = False,
) -> list[str]:
    """Build the method pool: strategy x route-A methods, then the baselines.

    The order is strategy-major, then approximator, with the baselines appended once
    after all strategies. The optional families follow in a fixed order (ShaplEIG,
    then the target-restricted baselines), so enabling one never shifts the task id
    of a method before it.

    Args:
        strategies: Raw ``--strategies`` values (may contain ``"all"``).
        include_shapleig: Whether to append the ShaplEIG estimators.
        include_selected: Whether to append the target-restricted Monte Carlo baselines.

    Returns:
        Ordered list of method ids, consumed by ``_make_estimator`` and the task-id
        mapping.
    """
    pool: list[str] = []
    for strategy in resolve_strategies(strategies):
        for base in ROUTE_A_APPROXIMATORS:
            pool.append(_strategy_method_name(base, strategy))
    pool.extend(BASELINE_METHOD_NAMES)
    if include_shapleig:
        pool.extend(CALLABLE_METHOD_NAMES)
    if include_selected:
        pool.extend(SELECTED_MONTECARLO_METHOD_NAMES)
    return pool


def restrict_method_pool(
    pool: list[str],
    methods: list[str] | None,
    parser: argparse.ArgumentParser,
) -> list[str]:
    """Restrict a method pool to the ids requested with ``--methods``.

    Args:
        pool: The method pool built from the other CLI flags.
        methods: The ``--methods`` values, or ``None`` when the option is not given.
        parser: Parser used to report unknown ids (``parser.error`` exits).

    Returns:
        ``pool`` itself when ``methods`` is ``None``, otherwise the requested ids in
        the order of ``pool``.
    """
    if methods is None:
        return pool
    unknown = sorted(set(methods) - set(pool))
    if unknown:
        parser.error(
            f"--methods: unknown method id(s) {', '.join(unknown)}; "
            f"valid ids for this configuration: {', '.join(pool)}"
        )
    chosen = set(methods)
    return [m for m in pool if m in chosen]


def _forced_union_size(target_pairs: list[tuple[int, int]]) -> int:
    """Size ``|P|`` of the enumerated forced set under the max-independent V-assignment."""
    _, forced, _ = v_assignment_max_independent([tuple(p) for p in target_pairs])
    return len(forced)


# ---------------------------------------------------------------------------
# Interaction order helpers (shared with the higher-order benchmark)
# ---------------------------------------------------------------------------
# The selection family and the baselines support any interaction order; only the
# ground-truth filter, the regression-basis size of the regression baselines and the
# PolySHAP frontier degree depend on it.
_POLYSHAP_RE = re.compile(r"^SelectionPolySHAP-deg(\d+)-set$")


def _polyshap_degree(method_name: str) -> int | None:
    """Return the frontier degree ``d`` of a ``SelectionPolySHAP-deg{d}-set`` id.

    Returns ``None`` for any method that is not a degree-tagged PolySHAP, so the
    estimator factory and the feasibility guard can branch on it generically
    instead of enumerating every degree.
    """
    m = _POLYSHAP_RE.match(method_name)
    return int(m.group(1)) if m else None


# Largest ``n`` at which a full regression over all interactions up to a given order
# stays tractable (the basis grows like ``C(n, order)``). KernelSHAPIQ uses the
# benchmark ``order``; ``SelectionPolySHAP-deg{d}`` uses its frontier degree ``d``.
REG_ORDER_MAX_N: dict[int, int] = {2: 100, 3: 78, 4: 40, 5: 28}


def _regression_skip_reason(base_method: str, n: int, order: int) -> str:
    """Return a non-empty skip reason when a regression baseline is infeasible.

    Guards the two methods whose cost is dominated by an ``O(n^order)`` regression
    basis: ``KernelSHAPIQ`` (effective order == the benchmark ``order``) and
    ``SelectionPolySHAP-deg{d}`` for ``d >= 3`` (effective order == ``d``). Degree-2
    PolySHAP is never guarded. Returns ``""`` when the method should run.
    """
    if base_method == "KernelSHAPIQ":
        eff_order = order
    else:
        d = _polyshap_degree(base_method)
        if d is None or d < 3:
            return ""
        eff_order = d
    max_n = REG_ORDER_MAX_N.get(eff_order)
    if max_n is not None and n > max_n:
        return f"n={n} > {max_n} (order-{eff_order} regression basis too large)"
    return ""


# ---------------------------------------------------------------------------
# Game registries
# ---------------------------------------------------------------------------
LOCAL_XAI_GAMES: list[dict] = [
    {
        "name": "CaliforniaHousing",
        "dataset_name": "california_housing",
        "model_name": "gradient_boosting",
        "task": "regression",
        "class_index": None,
        "game_set": "local_xai",
    },
    {
        "name": "BikeSharing",
        "dataset_name": "bike_sharing",
        "model_name": "gradient_boosting",
        "task": "regression",
        "class_index": None,
        "game_set": "local_xai",
    },
    {
        "name": "AdultCensus",
        "dataset_name": "adult_census",
        "model_name": "gradient_boosting",
        "task": "classification",
        "class_index": 1,
        "game_set": "local_xai",
    },
    {
        "name": "BreastCancer",
        "dataset_name": "breast_cancer",
        "model_name": "gradient_boosting",
        "task": "classification",
        "class_index": 1,
        "game_set": "local_xai",
    },
    {
        "name": "Corrgroups60",
        "dataset_name": "corrgroups60",
        "model_name": "gradient_boosting",
        "task": "regression",
        "class_index": None,
        "game_set": "local_xai",
    },
    {
        "name": "IndependentLinear60",
        "dataset_name": "independentlinear60",
        "model_name": "gradient_boosting",
        "task": "regression",
        "class_index": None,
        "game_set": "local_xai",
    },
    {
        "name": "NHANESI",
        "dataset_name": "nhanesi",
        "model_name": "gradient_boosting",
        "task": "regression",
        "class_index": None,
        "game_set": "local_xai",
    },
    {
        "name": "CommunitiesAndCrime",
        "dataset_name": "communities_and_crime",
        "model_name": "gradient_boosting",
        "task": "regression",
        "class_index": None,
        "game_set": "local_xai",
    },
]

TABARENA_GAMES: list[dict] = [
    {
        "name": "tabarena_anneal",
        "dataset_name": "anneal",
        "class": TabArenaAnneal,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_bankruptcy",
        "dataset_name": "bankruptcy",
        "class": TabArenaBankruptcy,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_coil2000",
        "dataset_name": "coil2000",
        "class": TabArenaCoil2000,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_diabetes130us",
        "dataset_name": "diabetes130us",
        "class": TabArenaDiabetes130us,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_naticusdroid",
        "dataset_name": "naticusdroid",
        "class": TabArenaNaticusdroid,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_qsar_biodeg",
        "dataset_name": "qsar_biodeg",
        "class": TabArenaQsarBiodeg,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_splice",
        "dataset_name": "splice",
        "class": TabArenaSplice,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_students_dropout",
        "dataset_name": "students_dropout",
        "class": TabArenaStudentsDropout,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_superconductivity",
        "dataset_name": "superconductivity",
        "class": TabArenaSuperconductivity,
        "task": "regression",
        "class_index": None,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_taiwanese_bankruptcy",
        "dataset_name": "taiwanese_bankruptcy",
        "class": TabArenaTaiwaneseBankruptcy,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_aps_failure",
        "dataset_name": "aps_failure",
        "class": TabArenaApsFailure,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_bioresponse",
        "dataset_name": "bioresponse",
        "class": TabArenaBioresponse,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_hiva_agnostic",
        "dataset_name": "hiva_agnostic",
        "class": TabArenaHivaAgnostic,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_kdd_cup09",
        "dataset_name": "kdd_cup09",
        "class": TabArenaKddcup09,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_mic",
        "dataset_name": "mic",
        "class": TabArenaMic,
        "task": "classification",
        "class_index": 1,
        "game_set": "tabarena",
    },
    {
        "name": "tabarena_qsartidd11",
        "dataset_name": "qsartidd11",
        "class": TabArenaQsarTid11,
        "task": "regression",
        "class_index": None,
        "game_set": "tabarena",
    },
]

# Mid-size games (n = 20..33). They cover the player counts between AdultCensus (n=14)
# and BreastCancer (n=30), the regime in which the Selection estimators cross over from
# costlier to cheaper than the joint baselines. Jm1 is a regression task; the rest are
# classification tasks.
#
# A separate list, appended last by ``_build_game_list``: the order of the game list
# defines the task-id mapping ``game_list[task_id // n_approx]``.
MIDSIZE_GAMES: list[dict] = [
    {
        "name": "credit_g",
        "dataset_name": "tabarena_credit_g",
        "class": TabArenaCreditG,
        "task": "classification",
        "class_index": 1,
        "game_set": "midsize",
    },
    {
        "name": "airline_satisfaction",
        "dataset_name": "tabarena_airline_satisfaction",
        "class": TabArenaAirlineSatisfaction,
        "task": "classification",
        "class_index": 1,
        "game_set": "midsize",
    },
    {
        "name": "jm1",
        "dataset_name": "tabarena_jm1",
        "class": TabArenaJm1,
        "task": "regression",
        "class_index": None,
        "game_set": "midsize",
    },
    {
        "name": "thyroid",
        "dataset_name": "thyroid",
        "class": Thyroid,
        "task": "classification",
        "class_index": 1,
        "game_set": "midsize",
    },
    {
        "name": "mushroom",
        "dataset_name": "mushroom",
        "class": Mushroom,
        "task": "classification",
        "class_index": 1,
        "game_set": "midsize",
    },
    {
        "name": "heloc",
        "dataset_name": "tabarena_heloc",
        "class": TabArenaHeloc,
        "task": "classification",
        "class_index": 1,
        "game_set": "midsize",
    },
    {
        "name": "credit_card_default",
        "dataset_name": "tabarena_credit_card_default",
        "class": TabArenaCreditCardDefault,
        "task": "classification",
        "class_index": 1,
        "game_set": "midsize",
    },
    {
        "name": "coupon_recommendation",
        "dataset_name": "tabarena_coupon_recommendation",
        "class": TabArenaCouponRecommendation,
        "task": "classification",
        "class_index": 1,
        "game_set": "midsize",
    },
    {
        "name": "marketing_campaign",
        "dataset_name": "tabarena_marketing_campaign",
        "class": TabArenaMarketingCampaign,
        "task": "classification",
        "class_index": 1,
        "game_set": "midsize",
    },
    {
        "name": "ionosphere",
        "dataset_name": "ionosphere",
        "class": Ionosphere,
        "task": "classification",
        "class_index": 1,
        "game_set": "midsize",
    },
]


# ---------------------------------------------------------------------------
# Non-tree game families (GNN graph games + precomputed TabPFN / image games)
# ---------------------------------------------------------------------------
# Three further model classes: (i) graph neural networks, (ii) TabPFN and (iii) image
# classifiers (ViT / ResNet on superpixels). They are separate game sets (never part
# of ``"all"``) with their own task-id space. Their value functions are not tree
# models, so both the game object and the ground-truth backend differ from the tree
# path (see ``_build_instance_game`` and ``_load_or_compute_gt``):
#
#   graph   — live GNN evaluation (GraphSHAP-IQ checkpoints, see
#             experiments/_graph_games.py). One game = (dataset, model, exact
#             node count n); the 30 x_explains are 30 molecules with exactly n
#             nodes. GT = exact SII via the GraphSHAP-IQ Möbius-sparsity routine.
#   tabpfn  — precomputed TabPFN games (shapiq JSON serialisations, fully
#             enumerated 2^n lookups) under ``precomputed/``, written by
#             experiments/precompute_tabpfn_games.py. GT = ExactComputer.
#   image   — precomputed image-classifier games (npz, fully enumerated):
#             ViT with 9/16 patches and ResNet18 with 14 superpixels, shipped
#             with the vendored shapiq. GT = ExactComputer.
#
# ``x_test`` for these families is an array of instance indices (tabpfn/image:
# 0..29 file ids; graph: TU dataset molecule ids), not feature rows.
GRAPH_GAMES: list[dict] = [
    {
        "name": f"Mutagenicity_GIN2_n{n}",
        "dataset_name": "Mutagenicity",
        "model_type": "GIN",
        "n_layers": 2,
        "n_players": n,
        "task": "classification",
        "class_index": None,
        "game_set": "graph",
    }
    for n in (20, 25, 30, 35, 40)
]

TABPFN_GAMES: list[dict] = [
    {
        "name": f"{base}TabPFN",
        "n_players": n_players,
        "instance_dir": f"{base}_LocalExplanation_Game/{n_players}",
        "instance_pattern": "model_name=tabpfn_imputer=tabpfn_{i}.json",
        "id_offset": 0,
        "task": task,
        "class_index": None,
        "game_set": "tabpfn",
    }
    for base, n_players, task in [
        ("CaliforniaHousing", 8, "regression"),
        ("BikeSharing", 12, "regression"),
        ("ForestFires", 13, "regression"),
        ("AdultCensus", 14, "classification"),
        ("RealEstate", 15, "regression"),
        ("CreditG", 20, "classification"),
    ]
]

IMAGE_GAMES: list[dict] = [
    {
        "name": "ImageClassifierViT9",
        "n_players": 9,
        "instance_dir": "ImageClassifier_Game/9",
        "instance_pattern": "model_name=vit_9_patches_{i}.npz",
        "id_offset": 1,
        "task": "classification",
        "class_index": None,
        "game_set": "image",
    },
    {
        "name": "ImageClassifierViT16",
        "n_players": 16,
        "instance_dir": "ImageClassifier_Game/16",
        "instance_pattern": "model_name=vit_16_patches_{i}.npz",
        "id_offset": 1,
        "task": "classification",
        "class_index": None,
        "game_set": "image",
    },
    {
        "name": "ImageClassifierResNet18",
        "n_players": 14,
        "instance_dir": "ImageClassifier_Game/14",
        "instance_pattern": "model_name=resnet_18_n_superpixel_resnet=14_{i}.npz",
        "id_offset": 1,
        "task": "classification",
        "class_index": None,
        "game_set": "image",
    },
]

# Game-sets whose value function is not a tree model: no
# InterventionalTreeExplainer, per-instance game objects, non-tree GT backends.
_NONTREE_GAME_SETS: frozenset[str] = frozenset({"graph", "tabpfn", "image"})

# Number of instances per precomputed / graph game (matches the default
# --n-x-explains and the 30 files shipped per precomputed game).
_N_MODALITY_INSTANCES = 30


# ---------------------------------------------------------------------------
# Budget scaling
# ---------------------------------------------------------------------------

# ShaplEIG refits an ``O(t^3)`` GP along its design loop, which is infeasible at the
# top of the shared budget axis. It therefore runs on its own capped, coarser axis of
# ``SHAPLEIG_N_BUDGET_STEPS`` points up to ``SHAPLEIG_MAX_BUDGET``.
SHAPLEIG_MAX_BUDGET: int = 500
SHAPLEIG_N_BUDGET_STEPS: int = 10


# ``top_k`` value that makes the ground-truth cache hold every interaction of the order.
ALL_INTERACTIONS: int = 10**9

# A target rule: (instance id, ground truth of every cached interaction) -> targets.
TargetRule = Callable[[int, dict[tuple[int, ...], float]], list[tuple[int, ...]]]

# Module-level run settings. ``main`` overwrites them from the CLI; a driver that
# imports the estimator factory and the budget axis from this module runs with the
# values below unless it sets them itself.
_PIVOT_SELECTION: str = "greedy"   # pivot rule of the global / per_target strategies
_MAX_BUDGET_CAP: int = 35000       # shared budget-axis cap (see get_budgets)
_N_BUDGET_STEPS: int = 20          # shared budget-axis resolution


def get_budgets(
    n: int, max_budget_cap: int | None = None, n_steps: int | None = None
) -> list[int]:
    """Scale budgets with n on a roughly logarithmic scale.

    Args:
        n: Number of players.
        max_budget_cap: Upper bound on the budget axis (further clipped by ``2^n``).
            Defaults to ``_MAX_BUDGET_CAP``; ShaplEIG passes ``SHAPLEIG_MAX_BUDGET``.
        n_steps: Number of log-spaced points. Defaults to ``_N_BUDGET_STEPS``.

    Returns:
        List of budget values, roughly logarithmically spaced between n+1 and
        min(2^n, ``max_budget_cap``).
    """
    if max_budget_cap is None:
        max_budget_cap = _MAX_BUDGET_CAP
    if n_steps is None:
        n_steps = _N_BUDGET_STEPS
    min_budget = n + 1
    max_budget = min(2**n, max_budget_cap)
    budget_range = (
        np.ceil(np.logspace(np.log10(min_budget), np.log10(max_budget), n_steps))
        .clip(min_budget, max_budget)
        .astype(int)
    )
    # Dedupe (a small n with a tight cap can collapse adjacent points) while
    # preserving ascending order.
    return sorted(set(budget_range.tolist()))


def get_budgets_for_method(method_name: str, n: int) -> list[int]:
    """Budget axis for a given method: capped and coarser for ShaplEIG, shared otherwise.

    Both ShaplEIG variants use the same capped low-budget axis: the per-sub-game
    variant because its GP cost is infeasible up the full axis, the central-GP variant
    because its acquisition is ``O(B^4)``. On this axis the central variant also
    yields estimates at the low budgets where the per-sub-game variant returns ``NaN``.
    """
    base = method_name.split("@", 1)[0]
    if base in CALLABLE_METHOD_NAMES:
        return get_budgets(
            n, max_budget_cap=SHAPLEIG_MAX_BUDGET, n_steps=SHAPLEIG_N_BUDGET_STEPS
        )
    return get_budgets(n)


# ---------------------------------------------------------------------------
# Game list builder
# ---------------------------------------------------------------------------


def _build_game_list(game_set: str) -> list[dict]:
    """Return the ordered game list for a given game-set selector.

    The order of the list defines the task-id mapping. ``"all"`` is the tree-model
    games (local_xai, tabarena, midsize, in this order); the non-tree sets (``graph``,
    ``tabpfn``, ``image``, combined ``modalities``) are not part of it and have their
    own task-id space.

    Args:
        game_set: One of ``"local_xai"``, ``"tabarena"``, ``"midsize"``, ``"graph"``,
            ``"tabpfn"``, ``"image"``, ``"modalities"``, or ``"all"``.

    Returns:
        List of game config dicts.
    """
    if game_set == "local_xai":
        return list(LOCAL_XAI_GAMES)
    elif game_set == "tabarena":
        return list(TABARENA_GAMES)
    elif game_set == "midsize":
        return list(MIDSIZE_GAMES)
    elif game_set == "graph":
        return list(GRAPH_GAMES)
    elif game_set == "tabpfn":
        return list(TABPFN_GAMES)
    elif game_set == "image":
        return list(IMAGE_GAMES)
    elif game_set == "modalities":
        return GRAPH_GAMES + TABPFN_GAMES + IMAGE_GAMES
    else:  # "all"
        return LOCAL_XAI_GAMES + TABARENA_GAMES + MIDSIZE_GAMES


# ---------------------------------------------------------------------------
# Game setup loader
# ---------------------------------------------------------------------------

# Number of training points sampled as the interventional background. The cost of
# InterventionalTreeExplainer / InterventionalGame scales with the background size
# (e.g. ~4.6k rows x 1024 features for tabarena_qsartidd11), which would dominate the
# ground-truth and game-evaluation time; a small fixed sample is enough for a stable
# interventional reference.
N_BACKGROUND = 50


def _subsample_background(x_train: np.ndarray, seed: int) -> np.ndarray:
    """Return at most ``N_BACKGROUND`` rows of ``x_train`` as interventional background.

    Args:
        x_train: Full training feature matrix.
        seed: Random seed for reproducible row selection.

    Returns:
        A view/copy of ``x_train`` with at most ``N_BACKGROUND`` rows.
    """
    if x_train.shape[0] <= N_BACKGROUND:
        return x_train
    rng = np.random.default_rng(seed)
    idx = rng.choice(x_train.shape[0], size=N_BACKGROUND, replace=False)
    return x_train[idx]


def _load_game_setup(
    game_cfg: dict,
    seed: int,
) -> tuple[object, np.ndarray, np.ndarray, int, int | None]:
    """Load model, training data, test data, and feature count for one game.

    The returned ``x_train`` is subsampled to at most ``N_BACKGROUND`` rows since
    it is only used as the interventional background for the explainer and game.

    Args:
        game_cfg: A game config dict from one of the game registries.
        seed: Random seed forwarded to the game/setup constructor.

    Returns:
        Tuple of ``(model, x_train, x_test, n_features, class_index)``.
        For the non-tree game-sets (graph/tabpfn/image), ``model`` and
        ``x_train`` are ``None`` and ``x_test`` is an array of instance ids
        (tabpfn/image: 0..29; graph: TU dataset molecule indices).
    """
    if game_cfg["game_set"] in ("tabpfn", "image"):
        return (
            None,
            None,
            np.arange(_N_MODALITY_INSTANCES),
            game_cfg["n_players"],
            None,
        )
    if game_cfg["game_set"] == "graph":
        from _graph_games import select_molecule_ids  # local: needs torch/PyG

        molecule_ids = select_molecule_ids(
            game_cfg["model_type"],
            game_cfg["dataset_name"],
            game_cfg["n_layers"],
            game_cfg["n_players"],
            _N_MODALITY_INSTANCES,
        )
        return (None, None, np.asarray(molecule_ids), game_cfg["n_players"], None)
    if game_cfg["game_set"] == "local_xai":
        setup = GameBenchmarkSetup(
            game_cfg["dataset_name"],
            model_name=game_cfg["model_name"],
            random_state=seed,
            verbose=False,
        )
        return (
            setup.model,
            _subsample_background(setup.x_train, seed),
            setup.x_test,
            setup.n_features,
            game_cfg["class_index"],
        )
    else:  # tabarena / midsize
        base_game = game_cfg["class"](
            x=0, model_name="gradient_boosting", random_state=seed
        )
        class_index = 1 if game_cfg["task"] == "classification" else None
        return (
            base_game.setup.model,
            _subsample_background(base_game.setup.x_train, seed),
            base_game.setup.x_test,
            base_game.n_players,
            class_index,
        )


# ---------------------------------------------------------------------------
# Per-instance game construction (dispatch on game_set)
# ---------------------------------------------------------------------------

# Folders searched for a precomputed game instance, in this order: the games generated
# for this benchmark, then the benchmark games shipped with the vendored shapiq.
_PRECOMPUTED_ROOTS: tuple[Path, ...] = (
    _REPO_ROOT / "precomputed",
    _REPO_ROOT / "shapiq_local" / "data" / "precomputed_games",
)


def _load_precomputed_game(game_cfg: dict, x_id: int):
    """Load one fully-enumerated precomputed game instance (tabpfn/image).

    JSON files are shapiq ``Game`` serialisations (loaded via
    ``Game.from_json_file``); npz files carry (coalitions, values,
    normalization_value) and are loaded via ``Game.load_values``. Both store all
    ``2^n`` coalition values, so the returned game is a pure lookup table and
    also serves as the ExactComputer ground-truth oracle.
    """
    from shapiq import Game  # local import: keeps the module import order above

    file_id = x_id + game_cfg.get("id_offset", 0)
    relative = Path(game_cfg["instance_dir"]) / game_cfg["instance_pattern"].format(i=file_id)
    candidates = (root / relative for root in _PRECOMPUTED_ROOTS)
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        searched = ", ".join(str(root) for root in _PRECOMPUTED_ROOTS)
        raise FileNotFoundError(
            f"Precomputed game instance {relative} not found (searched: {searched})."
        )
    if path.suffix == ".json":
        return Game.from_json_file(path)
    game = Game(n_players=game_cfg["n_players"], normalize=False)
    game.load_values(path, precomputed=True)
    return game


def _build_instance_game(
    game_cfg: dict,
    x_explain: np.ndarray,
    model: object,
    x_train: np.ndarray | None,
    class_index: int | None,
):
    """Build the value-function game for one x_explain, dispatched on game_set.

    For the tree families ``x_explain`` is the feature row; for tabpfn/image it
    is the instance id (0..29); for graph it is the TU dataset molecule index.
    """
    game_set = game_cfg["game_set"]
    if game_set in ("tabpfn", "image"):
        return _load_precomputed_game(game_cfg, int(x_explain))
    if game_set == "graph":
        from _graph_games import build_graph_game  # local: needs torch/PyG

        return build_graph_game(game_cfg, int(x_explain))
    return InterventionalGame(model, x_train, x_explain, class_index=class_index)


# ---------------------------------------------------------------------------
# Estimator factory
# ---------------------------------------------------------------------------


def _make_estimator(
    method_name: str,
    n: int,
    target_pairs: list[tuple[int, int]],
    seed: int,
    ablation: bool = False,
    order: int = 2,
    index: str = "SII",
) -> object:
    """Instantiate an estimator, applying an optional ``@strategy`` suffix.

    Method ids carry an optional sampling-strategy tag (e.g.
    ``SelectionOddSHAP-set@max_sharing``). The base approximator is built by
    :func:`_make_base_estimator`; for any non-``global`` strategy the instance's
    ``sampling_strategy`` is then set.

    Args:
        method_name: A method id, optionally ``@strategy``-tagged.
        n: Number of players.
        target_pairs: Target interactions used by the selection-based variants.
        seed: Random seed.
        ablation: Whether to sample the sub-games with the Shapley-kernel weights.
        order: Interaction order of the targets (``max_order`` of the baselines).
        index: Interaction index, ``"SII"`` or ``"BII"``.

    Returns:
        Instantiated approximator.

    Raises:
        ValueError: If the base method name is not recognised.
    """
    base_name, strategy = _split_strategy(method_name)
    estimator = _make_base_estimator(
        base_name, n, target_pairs, seed, order=order, index=index
    )
    # Pivot rule of the Selection estimators (``--pivot-selection``). Only the global
    # and per_target strategies consult it; max_sharing / clustered use the
    # independent-set V-assignment. The baselines have no such attribute.
    if isinstance(estimator, SelectionSHAPIQ):
        estimator.pivot_selection = _PIVOT_SELECTION
    if strategy != "global":
        estimator.sampling_strategy = strategy
    if ablation and isinstance(estimator, SelectionSHAPIQ):
        # Ablation: every selection sub-game is sampled with its base approximator's
        # own (Shapley-kernel) weights instead of the uniform np.ones(n_eff + 1)
        # size weights. SelectionKernelSHAP uses the kernel weights already.
        estimator.uniform_sampling = False
    return estimator


def _make_base_estimator(
    method_name: str,
    n: int,
    target_pairs: list[tuple[int, int]],
    seed: int,
    order: int = 2,
    index: str = "SII",
) -> object:
    """Instantiate a single base estimator (no strategy override).

    Args:
        method_name: A bare method id (no ``@strategy`` tag).
        n: Number of players.
        target_pairs: Target interactions used by the selection-based variants.
        seed: Random seed.
        order: Interaction order of the targets (``max_order`` of the baselines).
        index: Interaction index, ``"SII"`` or ``"BII"``.

    Returns:
        Instantiated approximator.

    Raises:
        ValueError: If ``method_name`` is not recognised.
    """
    if method_name == "SelectionKernelSHAP-set":
        return SelectionKernelSHAP(
            n=n, target_interaction=target_pairs, pairing_trick=True, random_state=seed
        )
    elif method_name == "SelectionLeverageSHAP-set":
        return SelectionLeverageSHAP(
            n=n, target_interaction=target_pairs, pairing_trick=True, random_state=seed
        )
    elif method_name == "SelectionSVARM-set":
        return SelectionSVARM(
            n=n,
            target_interaction=target_pairs,
            pairing_trick=True,
            index=index,
            random_state=seed,
        )
    elif method_name == "SelectionMonteCarlo-set":
        return SelectionMonteCarlo(
            n=n,
            target_interaction=target_pairs,
            pairing_trick=True,
            index=index,
            random_state=seed,
        )
    elif method_name == "SelectionProxySHAP-set":
        return SelectionProxySHAP(
            n=n,
            target_interaction=target_pairs,
            pairing_trick=True,
            index=index,
            random_state=seed,
        )
    elif _polyshap_degree(method_name) is not None:
        # SelectionPolySHAP-deg{d}-set for any frontier degree d >= 2. The k-additive
        # frontier can only represent the target interactions if d >= order; the
        # caller is responsible for that pairing.
        deg = _polyshap_degree(method_name)
        return SelectionPolySHAP(
            n=n,
            target_interaction=target_pairs,
            explanation_frontier_factory=lambda m, deg=deg: ExplanationFrontierGenerator(
                set(range(m))
            ).generate_kadd(deg),
            pairing_trick=True,
            random_state=seed,
        )
    elif method_name == "SelectionOddSHAP-set":
        return SelectionOddSHAP(n=n, target_interaction=target_pairs, random_state=seed)
    elif method_name == "SelectionShaplEIG-set":
        if index != "SII":
            msg = (
                f"SelectionShaplEIG only produces SII (ShaplEIG estimates Shapley "
                f"values); got index={index!r}."
            )
            raise ValueError(msg)
        # ``refit="decaying"`` keeps the GP-hyperparameter refits tractable at the
        # larger per-sub-game budgets; ``show_progress`` is off to keep the tqdm bars
        # of the design loop out of the log.
        return SelectionShaplEIG(
            n=n,
            target_interaction=target_pairs,
            refit="decaying",
            show_progress=False,
            random_state=seed,
        )
    elif method_name == "SelectionCentralShaplEIG-set":
        if index != "SII":
            msg = (
                f"SelectionCentralShaplEIG only produces SII (ShaplEIG estimates "
                f"Shapley values); got index={index!r}."
            )
            raise ValueError(msg)
        # Central-GP variant: one design loop on the full game, whose batch is shared
        # by every sub-game. ``refit="decaying"`` keeps the O(t^3) refits of the
        # single GP tractable up the (capped) budget axis.
        return SelectionCentralShaplEIG(
            n=n,
            target_interaction=target_pairs,
            refit="decaying",
            show_progress=False,
            random_state=seed,
        )
    elif method_name == "KernelSHAPIQ":
        return KernelSHAPIQ(
            n=n, max_order=order, index="SII", pairing_trick=True, random_state=seed
        )
    elif method_name == "SHAPIQ":
        return SHAPIQ(
            n=n, max_order=order, index=index, pairing_trick=True, random_state=seed
        )
    elif method_name == "SVARMIQ":
        return SVARMIQ(
            n=n, max_order=order, index=index, pairing_trick=True, random_state=seed
        )
    elif method_name == "ProxySHAP":
        # Use LightGBM with default hyperparameters as the proxy model.
        return ProxySHAP(
            n=n,
            max_order=order,
            index=index,
            proxy_model=lgb.LGBMRegressor(verbose=-1, random_state=seed),
            pairing_trick=True,
            random_state=seed,
        )
    elif method_name == "ProxySPEX":
        # ProxySPEX uses LightGBM with default hyperparameters internally.
        return ProxySPEX(n=n, index=index, max_order=order, random_state=seed)
    elif method_name == "PermutationSamplingSII":
        return PermutationSamplingSII(
            n=n, max_order=order, index="SII", random_state=seed
        )
    elif method_name == "SelectedSHAPIQ":
        return SelectedSHAPIQ(
            n=n,
            max_order=order,
            index=index,
            target_interactions=target_pairs,
            pairing_trick=True,
            random_state=seed,
        )
    elif method_name == "SelectedSVARMIQ":
        return SelectedSVARMIQ(
            n=n,
            max_order=order,
            index=index,
            target_interactions=target_pairs,
            pairing_trick=True,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown method: {method_name}")


# ---------------------------------------------------------------------------
# Ground truth cache
# ---------------------------------------------------------------------------


def _load_or_compute_gt(
    game_cfg: dict,
    x_id: int,
    x_explain: np.ndarray,
    explainer: InterventionalTreeExplainer | None,
    top_k: int,
    gt_dir: Path,
    compute_gt: bool,
    recompute: bool = False,
    order: int = 2,
    game: object | None = None,
    index: str = "SII",
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], float]]:
    """Load the cached ground truth of one explained instance, or compute and cache it.

    The ground truth is the top-K order-``order`` interactions by absolute exact
    value. The backend depends on the game family: ``InterventionalTreeExplainer`` for
    the tree games, ``ExactComputer`` on the fully enumerated game for tabpfn/image
    and the GraphSHAP-IQ Möbius-sparsity routine for the graph games (``explainer``
    is ``None`` and ``game`` is required for the non-tree families).

    The cache holds one file per game, ``{gt_dir}/{game_set}/{game}.json``, with one
    entry per ``x_explain_id``. Writes are serialised via a lock file and persisted
    atomically (write to ``.tmp``, then rename), so parallel tasks cannot corrupt it.

    Args:
        game_cfg: Game config dict (used for ``name`` and ``game_set`` keys).
        x_id: Index of the x_explain point within x_test.
        x_explain: Feature vector of the data point to explain (an instance id for
            the non-tree families).
        explainer: Pre-built InterventionalTreeExplainer (``None`` for the non-tree
            families).
        top_k: Number of top interactions (by absolute exact value) to keep.
        gt_dir: Root directory for ground truth cache files.
        compute_gt: If ``True``, missing cache entries are computed and stored.
            If ``False``, a missing cache entry raises an error.
        recompute: If ``True``, ignore any cached value and recompute it.
        order: Interaction order of the targets.
        game: Per-instance game object; required for the non-tree families.
        index: Interaction index computed by the non-tree backends (``"SII"`` or
            ``"BII"``). The tree backend takes its index from ``explainer``. The
            cache is not keyed by index or order: give each its own ``gt_dir``.

    Returns:
        Tuple of ``(target_pairs, gt_values)`` where ``target_pairs`` is a sorted
        list of interaction tuples and ``gt_values`` maps each tuple to its exact
        value.
    """
    gt_root = gt_dir / game_cfg["game_set"]
    shard_path = gt_root / f"{game_cfg['name']}.json"

    if shard_path.exists() and not recompute:
        shard_data = json.loads(shard_path.read_text())
        x_block = shard_data.get("x_explains", {}).get(str(x_id))
        if x_block is not None:
            target_pairs = [tuple(p) for p in x_block["target_pairs"]]
            gt_values = {
                tuple(p): v
                for p, v in zip(x_block["target_pairs"], x_block["gt_values_list"])
            }
            return target_pairs, gt_values

    if not compute_gt:
        raise FileNotFoundError(
            "Ground-truth cache miss for "
            f"{game_cfg['name']} x_id={x_id}. Re-run with ground-truth computation enabled "
            "or fill the cache first (--mode gt-only)."
        )

    # Compute ground truth (backend dispatched on game family)
    game_set = game_cfg["game_set"]
    if game_set in ("tabpfn", "image"):
        from shapiq.game_theory.exact import ExactComputer

        if game is None:
            raise ValueError(f"GT for game_set={game_set!r} requires the game object.")
        exact = ExactComputer(game, n_players=game.n_players)
        ground_truth = exact(index=index, order=order)
    elif game_set == "graph":
        from _graph_games import graph_shapiq_exact

        if game is None:
            raise ValueError("GT for game_set='graph' requires the game object.")
        ground_truth, _n_calls = graph_shapiq_exact(game, index=index, order=order)
    else:
        ground_truth = explainer.explain_function(x_explain)
    all_pairs = [k for k in ground_truth.interactions if len(k) == order]
    k = min(top_k, len(all_pairs))
    gt_abs = {p: abs(ground_truth[p]) for p in all_pairs}
    target_pairs = sorted(sorted(gt_abs, key=gt_abs.get, reverse=True)[:k])
    gt_values = {p: float(ground_truth[p]) for p in target_pairs}

    # Merge into the game's cache file under an inter-process lock.
    gt_root.mkdir(parents=True, exist_ok=True)
    lock_path = shard_path.with_suffix(".lock")
    with lock_path.open("w") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)

        shard_data: dict
        if shard_path.exists():
            shard_data = json.loads(shard_path.read_text())
        else:
            shard_data = {
                "schema_version": 1,
                "game": game_cfg["name"],
                "game_set": game_cfg["game_set"],
                "x_explains": {},
            }

        x_explains = shard_data.setdefault("x_explains", {})
        if str(x_id) not in x_explains or recompute:
            x_explains[str(x_id)] = {
                "x_explain_id": x_id,
                # Non-tree families pass instance ids as x_explain (0-d), so take
                # n_players from the game object there.
                "n_players": (
                    int(game.n_players)
                    if game_cfg["game_set"] in _NONTREE_GAME_SETS
                    else len(x_explain)
                ),
                "top_k": k,
                "target_pairs": [list(p) for p in target_pairs],
                "gt_values_list": [gt_values[p] for p in target_pairs],
            }
            shard_data["n_x_explains"] = len(x_explains)
            tmp_path = shard_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(shard_data, indent=2))
            tmp_path.rename(shard_path)

    return target_pairs, gt_values


# ---------------------------------------------------------------------------
# Shard helpers
# ---------------------------------------------------------------------------


def _resolve_shard_path(
    game_name: str,
    method_name: str,
    results_dir: Path,
    x_id: int | None = None,
) -> Path:
    """Resolve the shard file path without writing anything.

    Args:
        game_name: Game name string.
        method_name: Method name string (sanitised for filesystem).
        results_dir: Root results directory for this benchmark.
        x_id: x_explain index; when set, appends ``_{x_id:03d}`` to the filename.

    Returns:
        Resolved :class:`Path` for the shard file.
    """
    safe_method = method_name.replace("/", "_").replace(" ", "_")
    if x_id is not None:
        filename = f"{game_name}_{safe_method}_{x_id:03d}.json"
    else:
        filename = f"{game_name}_{safe_method}.json"
    return results_dir / "shards" / filename


def _make_empty_shard(
    game_cfg: dict,
    method_name: str,
    n: int,
    n_x: int,
    args: argparse.Namespace,
    skipped: bool,
) -> dict:
    """Build a shard dict with no x_explain data (used for skipped methods).

    Args:
        game_cfg: Game config dict.
        method_name: Method that was skipped.
        n: Number of players.
        n_x: Number of x_explain points that would have been processed.
        args: Parsed CLI arguments (for top_k, n_runs, seed).
        skipped: Whether this shard was skipped.

    Returns:
        Shard dict with ``skipped=True`` and empty ``x_explains``.
    """
    return {
        "schema_version": 1,
        "game": game_cfg["name"],
        "game_set": game_cfg["game_set"],
        "method": method_name,
        "n_players": n,
        "top_k": args.top_k,
        "n_x_explains": n_x,
        "n_runs": args.n_runs,
        "seed": args.seed,
        "skipped": skipped,
        "x_explains": {},
    }


def _write_shard(
    shard: dict,
    game_name: str,
    method_name: str,
    results_dir: Path,
    x_id: int | None = None,
) -> Path:
    """Persist a shard dict to disk and return the written path.

    The file is placed at ``results_dir/shards/{game_name}_{safe_method}.json``
    (or ``…_{x_id:03d}.json`` when ``x_id`` is provided).
    The method name is sanitised by replacing ``/`` and spaces with ``_``.

    Args:
        shard: Shard dict to serialise.
        game_name: Game name string (used in the filename).
        method_name: Method name string (sanitised for filesystem).
        results_dir: Root results directory for this benchmark.
        x_id: x_explain index; when set, appends ``_{x_id:03d}`` to the filename.

    Returns:
        The :class:`Path` of the written shard file.
    """
    shard_path = _resolve_shard_path(game_name, method_name, results_dir, x_id)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write (tmp file, then os.replace): an interrupted write cannot leave a
    # truncated shard on disk, which would break the resume logic of
    # ``_process_method``.
    tmp_path = shard_path.with_name(shard_path.name + ".tmp")
    tmp_path.write_text(json.dumps(shard, indent=2))
    os.replace(tmp_path, shard_path)
    return shard_path


def _shard_is_all_nonfinite_errors(shard_path: Path) -> bool:
    """Return True if a shard exists and all stored error entries are non-finite.

    This catches unreadable shards and shards in which every run failed and was
    stored as ``nan``. Such shards are recomputed instead of skipped.
    """
    if not shard_path.exists():
        return False

    try:
        shard = json.loads(shard_path.read_text())
    except Exception:  # noqa: BLE001
        return True

    all_errors: list[float] = []
    for x_data in shard.get("x_explains", {}).values():
        for budget_data in x_data.get("data", {}).values():
            all_errors.extend(budget_data.get("errors", []))

    if not all_errors:
        return False

    return all(
        (not isinstance(err, (int, float))) or (not math.isfinite(float(err)))
        for err in all_errors
    )


def _x_block_complete(x_block: dict, budgets: list[int]) -> bool:
    """Return True if a per-``x_explain`` shard block holds every budget.

    Used by the resume logic in :func:`_process_method`: an ``x_explain`` counts as
    done only when its ``data`` dict contains an entry for every budget on the axis,
    so an ``x_explain`` that was interrupted mid-budget is recomputed.
    """
    data = x_block.get("data", {})
    return all(str(b) in data for b in budgets)


def _resume_plan(
    shard_path: Path,
    x_id_range: list[int],
    budgets: list[int],
    override: bool,
) -> tuple[str, dict[str, dict]]:
    """Decide how to (re)use an existing shard on disk for a ``(game, method)`` task.

    Returns ``(action, resumed_x_explains)`` where ``action`` is one of:

    - ``"recompute"`` — no usable shard (missing, ``--override``, all-NaN, or
      unreadable): compute every x_explain from scratch. ``resumed_x_explains`` is
      empty.
    - ``"skip"`` — the shard is intentionally skipped, or already holds every
      expected x_explain with all budgets: nothing to do.
    - ``"resume"`` — the shard is partial: ``resumed_x_explains`` holds the
      complete x_explain blocks to keep; the caller recomputes the rest.

    An x_explain counts as done only when its block contains every budget
    (:func:`_x_block_complete`), so an x_explain interrupted mid-budget is redone.
    """
    if override or not shard_path.exists():
        return "recompute", {}
    if _shard_is_all_nonfinite_errors(shard_path):
        return "recompute", {}
    try:
        existing = json.loads(shard_path.read_text())
    except Exception:  # noqa: BLE001
        return "recompute", {}
    if not isinstance(existing, dict):
        return "recompute", {}
    if existing.get("skipped", False):
        return "skip", {}
    existing_x = existing.get("x_explains", {})
    if not isinstance(existing_x, dict):
        return "recompute", {}
    expected = {str(x) for x in x_id_range}
    done = {
        k
        for k in existing_x
        if k in expected and _x_block_complete(existing_x[k], budgets)
    }
    if done >= expected:
        return "skip", {}
    return "resume", {k: existing_x[k] for k in done}


def _assemble_shard(
    game_cfg: dict,
    method_name: str,
    n: int,
    args: argparse.Namespace,
    x_explains_data: dict[str, dict],
) -> dict:
    """Build the shard dict from accumulated per-``x_explain`` blocks.

    Shared by the incremental per-``x`` checkpoints and the final write in
    :func:`_process_method`, so the on-disk schema does not depend on how many
    ``x_explains`` are present. ``n_x_explains`` is the number of blocks actually
    written, which makes a partial (resumable) shard self-consistent.
    """
    return {
        "schema_version": 1,
        "game": game_cfg["name"],
        "game_set": game_cfg["game_set"],
        "method": method_name,
        "n_players": n,
        "top_k": args.top_k,
        "n_x_explains": len(x_explains_data),
        "n_runs": args.n_runs,
        "seed": args.seed,
        "skipped": False,
        "x_explains": x_explains_data,
    }


# ---------------------------------------------------------------------------
# Core processing helpers
# ---------------------------------------------------------------------------


def _process_method(
    game_cfg: dict,
    method_name: str,
    n: int,
    x_test: np.ndarray,
    x_id_range: list[int],
    explainer: InterventionalTreeExplainer | None,
    model: object,
    x_train: np.ndarray,
    class_index: int | None,
    budgets: list[int],
    args: argparse.Namespace,
    gt_dir: Path,
    results_dir: Path,
    x_id_for_shard: int | None = None,
    order: int = 2,
    index: str = "SII",
    select_targets: TargetRule | None = None,
) -> None:
    """Run one method on the given explained instances of one game and write a shard.

    An existing shard is reused before any game is evaluated: a complete or skipped
    shard ends the task and a partial one is resumed (see :func:`_resume_plan`). A
    method that is infeasible on the game (regression basis too large, ``SVARMIQ``
    with ``n > 50``, ShaplEIG with ``n > SHAPLEIG_MAX_N``, an enumerating strategy
    with ``n > --max-n``) gets an empty shard marked ``skipped``.

    Args:
        game_cfg: Game config dict.
        method_name: Method id, optionally ``@strategy``-tagged.
        n: Number of players.
        x_test: Instances to explain (instance ids for the non-tree families).
        x_id_range: List of x_explain indices to process.
        explainer: Pre-built InterventionalTreeExplainer (``None`` for the non-tree
            families).
        model: Trained model (``None`` for the non-tree families).
        x_train: Background data (``None`` for the non-tree families).
        class_index: Class index for classification tasks, or None.
        budgets: List of budget values.
        args: Parsed CLI arguments. The attributes read are ``top_k``, ``n_runs``,
            ``seed``, ``n_x_explains``, ``override``, ``ablation``, ``max_n``,
            ``max_cube``, ``mode`` and ``recompute_gt``.
        gt_dir: Root directory for ground truth cache.
        results_dir: Root results directory for this benchmark.
        x_id_for_shard: When set, used as the x_id suffix in the shard filename
            (for ``game_approx_explain`` parallelism).
        order: Interaction order of the targets.
        index: Interaction index, ``"SII"`` or ``"BII"``.
        select_targets: Target rule replacing the default (the ``top_k`` interactions
            of largest absolute ground truth). It is called with the instance id and
            the ground truth of every interaction in the cache, which then has to hold
            all of them (see :data:`ALL_INTERACTIONS`), and returns the targets.
    """
    shard_path = _resolve_shard_path(
        game_cfg["name"], method_name, results_dir, x_id_for_shard
    )

    # Shards are written incrementally, one block per x_explain, so an interrupted
    # task leaves a partial shard. Its complete x_explain blocks are kept and only the
    # missing ones are computed.
    _action, resumed_x_explains = _resume_plan(
        shard_path, x_id_range, budgets, args.override
    )
    if _action == "skip":
        print(
            f"  [{method_name}] Shard already complete/skipped, skipping "
            "(use --override to recompute)."
        )
        return
    if _action == "resume":
        print(
            f"  [{method_name}] Resuming: {len(resumed_x_explains)}/{len(x_id_range)} "
            "x_explains already done, computing the rest."
        )

    n_x = min(args.n_x_explains, len(x_test))

    base_method, strategy = _split_strategy(method_name)

    # Feasibility guards. KernelSHAPIQ and degree >= 3 PolySHAP solve a regression
    # whose basis grows like C(n, order) (cut-offs in ``_regression_skip_reason``);
    # the enumerating strategies (max_sharing / clustered) build a 2^|P| cube and are
    # skipped as a whole on games above ``--max-n``.
    skip_reason = _regression_skip_reason(base_method, n, order)
    if not skip_reason and args.ablation and base_method == "SelectionLeverageSHAP-set":
        skip_reason = "ablation mode (LeverageSHAP is uniform by definition)"
    if not skip_reason and method_name == "SVARMIQ" and n > 50:
        skip_reason = f"n={n} > 50"
    if not skip_reason and base_method in CALLABLE_METHOD_NAMES and n > SHAPLEIG_MAX_N:
        skip_reason = f"n={n} > {SHAPLEIG_MAX_N} (GP cost)"
    if (
        not skip_reason
        and strategy in ENUMERATING_STRATEGIES
        and args.max_n is not None
        and n > args.max_n
    ):
        skip_reason = f"n={n} > --max-n={args.max_n}"
    if skip_reason:
        print(f"  [{method_name}] Skipping: {skip_reason}")
        shard = _make_empty_shard(game_cfg, method_name, n, n_x, args, skipped=True)
        _write_shard(shard, game_cfg["name"], method_name, results_dir, x_id_for_shard)
        return

    x_explains_data: dict[str, dict] = dict(resumed_x_explains)
    for x_id in x_id_range:
        if str(x_id) in x_explains_data:
            continue  # resumed from the shard on disk
        x_explain = x_test[x_id]

        # Build the value-function game first: the non-tree families need it as
        # the ground-truth oracle (ExactComputer / GraphSHAP-IQ exact).
        game = _build_instance_game(game_cfg, x_explain, model, x_train, class_index)

        target_pairs, gt_values = _load_or_compute_gt(
            game_cfg,
            x_id,
            x_explain,
            explainer,
            args.top_k if select_targets is None else ALL_INTERACTIONS,
            gt_dir,
            compute_gt=args.mode == "approx",
            recompute=args.recompute_gt,
            order=order,
            game=game,
            index=index,
        )
        if select_targets is not None:
            target_pairs = select_targets(x_id, gt_values)
            gt_values = {t: gt_values[t] for t in target_pairs}
        print(
            f"  [{method_name}] Loaded GT for x_id={x_id}: {len(target_pairs)} pairs, "
            f"max |{index}|={max(abs(v) for v in gt_values.values()):.4f}"
        )

        # Cube guard for enumerating strategies: if the forced-union enumeration
        # 2^|P| is too large for this x_explain's target set, skip it (recorded as
        # an exception so the shard shape stays consistent across methods).
        cube_skip_msg = ""
        if strategy in ENUMERATING_STRATEGIES:
            p_size = _forced_union_size(target_pairs)
            if 2**p_size > args.max_cube:
                cube_skip_msg = (
                    f"enumeration cube 2^{p_size} exceeds --max-cube={args.max_cube}"
                )
                print(f"  [{method_name}] x_id={x_id}: skipping ({cube_skip_msg})")

        x_data: dict = {
            "target_pairs": [list(p) for p in target_pairs],
            "gt_values": {str(list(p)): v for p, v in gt_values.items()},
            "budgets": budgets,
            "data": {},
        }

        for budget in budgets:
            print(f"  [{method_name}] Processing x_id={x_id} budget={budget}...")
            budget_data: dict[str, list] = {
                "errors": [],
                "time_s": [],
                "peak_mb": [],
                "process_cpu_s": [],
                "process_cpu_percent": [],
                "process_rss_peak_mb": [],
                "process_rss_delta_mb": [],
                "exceptions": [],
            }
            for run_idx in range(args.n_runs):
                run_seed = args.seed + x_id * args.n_runs + run_idx
                mse = elapsed = peak_mb = cpu_s = cpu_percent = float("nan")
                rss_peak_mb = rss_delta_mb = float("nan")
                exception_msg = ""
                tracemalloc.start()
                cpu_start = time.process_time()
                rss_start_mb = _max_rss_mb()
                t0 = time.perf_counter()
                try:
                    if cube_skip_msg:
                        raise RuntimeError(cube_skip_msg)
                    estimator = _make_estimator(
                        method_name,
                        n,
                        target_pairs,
                        run_seed,
                        ablation=args.ablation,
                        order=order,
                        index=index,
                    )
                    iv = estimator.approximate(budget=budget, game=game)
                    mse = float(
                        np.mean([(iv[p] - gt_values[p]) ** 2 for p in target_pairs])
                    )
                except Exception as exc:  # noqa: BLE001
                    exception_msg = f"{type(exc).__name__}: {exc}"
                    print(
                        f"  [{method_name}] WARNING: x={x_id} budget={budget} run={run_idx}: {exc}"
                    )
                finally:
                    elapsed = time.perf_counter() - t0
                    cpu_s = time.process_time() - cpu_start
                    cpu_percent = _cpu_percent(cpu_s, elapsed)
                    rss_peak_mb = _max_rss_mb()
                    rss_delta_mb = max(0.0, rss_peak_mb - rss_start_mb)
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    peak_mb = peak_bytes / 1024**2
                    tracemalloc.stop()
                budget_data["errors"].append(mse)
                budget_data["time_s"].append(elapsed)
                budget_data["peak_mb"].append(peak_mb)
                budget_data["process_cpu_s"].append(cpu_s)
                budget_data["process_cpu_percent"].append(cpu_percent)
                budget_data["process_rss_peak_mb"].append(rss_peak_mb)
                budget_data["process_rss_delta_mb"].append(rss_delta_mb)
                budget_data["exceptions"].append(exception_msg)
            x_data["data"][str(budget)] = budget_data

        x_explains_data[str(x_id)] = x_data
        # Checkpoint after every x_explain, so an interrupted task loses at most the
        # x_explain in progress (see the resume logic above).
        _write_shard(
            _assemble_shard(game_cfg, method_name, n, args, x_explains_data),
            game_cfg["name"],
            method_name,
            results_dir,
            x_id_for_shard,
        )
        if len(x_id_range) > 1 and (x_id_range.index(x_id) + 1) % 5 == 0:
            print(
                f"  [{method_name}] x_explain {x_id_range.index(x_id) + 1}/{len(x_id_range)} done"
            )

    shard = _assemble_shard(game_cfg, method_name, n, args, x_explains_data)
    path = _write_shard(
        shard, game_cfg["name"], method_name, results_dir, x_id_for_shard
    )
    print(f"  [{method_name}] Shard written to {path}.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments and run one benchmark task."""
    parser = argparse.ArgumentParser(
        description="Budget-vs-MSE benchmark; one invocation runs one array task.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Task index (overrides SLURM_ARRAY_TASK_ID).",
    )
    parser.add_argument(
        "--game-set",
        choices=[
            "local_xai",
            "tabarena",
            "midsize",
            "graph",
            "tabpfn",
            "image",
            "modalities",
            "all",
        ],
        default="local_xai",
        help=(
            "Which game set to benchmark ('midsize' = the n=20..33 games; "
            "'graph'/'tabpfn'/'image' = the GNN / TabPFN / image-classifier "
            "families, 'modalities' = all three; these are NOT part of 'all')."
        ),
    )
    parser.add_argument(
        "--games",
        nargs="+",
        default=None,
        metavar="GAME",
        help="Optional whitelist of explicit game names to benchmark.",
    )
    parser.add_argument(
        "--n-x-explains",
        type=int,
        default=30,
        help="Maximum number of x_explain points per game.",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=1,
        help="Independent random seeds per (x_explain, budget) pair.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top-K pairs (by |SII|) used as the target set.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed.",
    )
    parser.add_argument(
        "--include-shapleig",
        action="store_true",
        help=(
            "Also benchmark SelectionShaplEIG-set and SelectionCentralShaplEIG-set "
            "(requires the shapiq[shapleig] extra: torch/gpytorch/botorch). Appended "
            "after the baselines, so they add two tasks per game without shifting any "
            f"other method's task id. Skipped on games with n > {SHAPLEIG_MAX_N} "
            "(GP cost)."
        ),
    )
    parser.add_argument(
        "--include-selected",
        action="store_true",
        help=(
            "Also benchmark SelectedSHAPIQ / SelectedSVARMIQ (SHAP-IQ / SVARM-IQ "
            "restricted to the target interactions). Appended at the very end of the "
            "method pool, so they add two tasks per game without shifting any other "
            "method's task id."
        ),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        metavar="M",
        help=(
            "Restrict the method pool to these method ids (kept in the order of the "
            "pool). Applied after the pool is built from --strategies and the "
            "--include-* flags, in every mode and parallelism, so task ids index the "
            "restricted pool. '--mode dry-run' lists the ids. Default: the full pool."
        ),
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help=(
            "Ablation mode: sample every selection method's sub-games with the "
            "Shapley-kernel weights instead of the uniform np.ones(n_eff+1) size "
            "weights. SelectionLeverageSHAP is skipped (it is uniform by definition). "
            "Use a separate --results-dir."
        ),
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["global"],
        choices=[*SAMPLING_STRATEGIES, "all"],
        metavar="STRATEGY",
        help=(
            "Sampling strategies to cross with the route-A selection "
            "approximators when building the approximator pool. 'all' = full "
            "sweep over all four strategies (global, per_target, max_sharing, "
            "clustered). Baselines are always included regardless."
        ),
    )
    parser.add_argument(
        "--pivot-selection",
        choices=["random", "greedy"],
        default="greedy",
        help=(
            "Pivot rule of the Selection estimators under the global and per_target "
            "strategies. 'greedy' assigns the pivots by a drop-one set cover, which "
            "minimises the number of distinct pivots; 'random' draws the pivot of each "
            "target at random and is the ablation arm."
        ),
    )
    parser.add_argument(
        "--n-budget-steps",
        type=int,
        default=20,
        help="Points on the shared log-spaced budget axis (reduce for quick runs).",
    )
    parser.add_argument(
        "--max-budget-cap",
        type=int,
        default=35000,
        help="Upper bound of the shared budget axis (reduce for quick runs).",
    )
    parser.add_argument(
        "--max-cube",
        type=int,
        default=2**16,
        help=(
            "Guard for enumerating strategies (max_sharing/clustered): skip an "
            "x_explain whose forced-union enumeration 2^|P| exceeds this."
        ),
    )
    parser.add_argument(
        "--max-n",
        type=int,
        default=None,
        help=(
            "Guard for enumerating strategies (max_sharing/clustered): skip the "
            "whole (game, method) task when n exceeds this. Default: no limit."
        ),
    )
    parser.add_argument(
        "--parallelism",
        choices=["game", "game_approx", "game_approx_explain"],
        default="game_approx",
        help=(
            "Parallelisation granularity. "
            "'game': one task per game (loops over all methods and x_explains); "
            "'game_approx' (default): one task per (game, method); "
            "'game_approx_explain': one task per (game, method, x_explain)."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["approx", "info", "dry-run", "gt-only"],
        default="approx",
        help=(
            "'approx' (default): run approximations; "
            "'gt-only': precompute and cache ground truth only; "
            "'info': print task-count for all parallelism modes and exit; "
            "'dry-run': print full task-id → (game, method) table and exit."
        ),
    )
    parser.add_argument(
        "--override",
        action="store_true",
        help="Recompute and overwrite existing shard files (default: skip existing).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Root directory for shard output (default: results/benchmark_budget_mse, "
             "or ..._modalities for the non-tree game sets).",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=None,
        help="Root directory for ground truth cache (default: ground_truths).",
    )
    parser.add_argument(
        "--recompute-gt",
        action="store_true",
        help="Ignore any cached ground truth and recompute it.",
    )
    args = parser.parse_args()

    # Publish the run settings read at module level (estimator factory / budget axis).
    global _PIVOT_SELECTION, _MAX_BUDGET_CAP, _N_BUDGET_STEPS
    _PIVOT_SELECTION = args.pivot_selection
    _MAX_BUDGET_CAP = args.max_budget_cap
    _N_BUDGET_STEPS = args.n_budget_steps

    # Resolve directory defaults
    suffix = "_modalities" if args.game_set in {*_NONTREE_GAME_SETS, "modalities"} else ""
    results_dir: Path = args.results_dir or (
        _REPO_ROOT / "results" / f"benchmark_budget_mse{suffix}"
    )
    gt_dir: Path = args.gt_dir or (_REPO_ROOT / "ground_truths")

    # Build game and method lists
    game_list = _build_game_list(args.game_set)
    if args.games is not None:
        game_whitelist = set(args.games)
        game_list = [game for game in game_list if game["name"] in game_whitelist]
        missing_games = sorted(game_whitelist - {game["name"] for game in game_list})
        if missing_games:
            raise ValueError(
                "Unknown or unavailable game(s) requested via --games: "
                + ", ".join(missing_games)
            )
        if not game_list:
            raise ValueError("--games filtered out all games; nothing to benchmark.")
    strategies = resolve_strategies(args.strategies)
    method_pool = build_method_names(
        args.strategies,
        include_shapleig=args.include_shapleig,
        include_selected=args.include_selected,
    )
    method_names = restrict_method_pool(method_pool, args.methods, parser)

    n_games = len(game_list)
    n_approx = len(method_names)
    n_x = args.n_x_explains  # configured maximum (actual may be smaller per game)
    print(
        f"Strategies: {strategies} | {len(ROUTE_A_APPROXIMATORS)} Selection estimators per "
        f"strategy + {len(BASELINE_METHOD_NAMES)} baselines: {len(method_pool)} methods/game"
        + (" (+shapleig)" if args.include_shapleig else "")
        + (" (+selected)" if args.include_selected else "")
    )
    if args.methods is not None:
        print(f"--methods: restricted to {n_approx} method(s)/game: {method_names}")

    # ------------------------------------------------------------------
    # info mode: print task counts for all parallelism modes, then exit
    # ------------------------------------------------------------------
    if args.mode == "info":
        total_game = n_games
        total_game_approx = n_games * n_approx
        total_game_approx_explain = n_games * n_approx * n_x
        print(f"Task counts for game_set={args.game_set!r}, n_x_explains={n_x}:")
        print(
            f"  game                {total_game:6d}  tasks  (--array 0-{total_game - 1})"
        )
        print(
            f"  game_approx         {total_game_approx:6d}  tasks  "
            f"(--array 0-{total_game_approx - 1})"
        )
        print(
            f"  game_approx_explain {total_game_approx_explain:6d}  tasks  "
            f"(--array 0-{total_game_approx_explain - 1})"
        )
        return

    # ------------------------------------------------------------------
    # dry-run mode: print full task-id → (game, method) table, then exit
    # ------------------------------------------------------------------
    if args.mode == "dry-run":
        if args.parallelism == "game":
            total = n_games
            print(
                f"Dry-run (parallelism=game): {n_games} games = {total} tasks"
                f" (game_set={args.game_set})"
            )
            for tid in range(total):
                g = game_list[tid]
                print(
                    f"  task {tid:4d}: game={g['name']}  [all {n_approx} methods × {n_x} x]"
                )
        elif args.parallelism == "game_approx":
            total = n_games * n_approx
            print(
                f"Dry-run (parallelism=game_approx): {n_games} games × {n_approx} methods"
                f" = {total} tasks (game_set={args.game_set})"
            )
            for tid in range(total):
                g = game_list[tid // n_approx]
                m = method_names[tid % n_approx]
                print(f"  task {tid:4d}: game={g['name']}, method={m}")
        else:  # game_approx_explain
            total = n_games * n_approx * n_x
            print(
                f"Dry-run (parallelism=game_approx_explain): {n_games} games × {n_approx} methods"
                f" × {n_x} x_explains = {total} tasks (game_set={args.game_set})"
            )
            for tid in range(total):
                game_method_idx = tid // n_x
                g = game_list[game_method_idx // n_approx]
                m = method_names[game_method_idx % n_approx]
                x = tid % n_x
                print(f"  task {tid:6d}: game={g['name']}, method={m}, x_id={x}")
        return

    # ------------------------------------------------------------------
    # approx / gt-only mode: resolve task_id and run
    # ------------------------------------------------------------------
    task_id: int = (
        args.task_id
        if args.task_id is not None
        else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    )

    if args.parallelism == "game":
        game_cfg = game_list[task_id]
        methods_to_run = list(method_names)
        x_id_range_cfg: list[int] | None = None  # resolved after loading game
        x_id_for_shard: int | None = None
        print(
            f"Task {task_id} (parallelism=game): game={game_cfg['name']}"
            f"  [{n_approx} methods × {n_x} x_explains]"
        )

    elif args.parallelism == "game_approx":
        game_cfg = game_list[task_id // n_approx]
        methods_to_run = [method_names[task_id % n_approx]]
        x_id_range_cfg = None  # resolved after loading game
        x_id_for_shard = None
        print(
            f"Task {task_id} (parallelism=game_approx): game={game_cfg['name']},"
            f" method={methods_to_run[0]}"
        )

    else:  # game_approx_explain
        game_method_idx = task_id // n_x
        game_cfg = game_list[game_method_idx // n_approx]
        methods_to_run = [method_names[game_method_idx % n_approx]]
        x_id_for_shard = task_id % n_x
        x_id_range_cfg = [x_id_for_shard]
        print(
            f"Task {task_id} (parallelism=game_approx_explain): game={game_cfg['name']},"
            f" method={methods_to_run[0]}, x_id={x_id_for_shard}"
        )

    # Load game setup
    model, x_train, x_test, n, class_index = _load_game_setup(game_cfg, args.seed)
    n_x_actual = min(args.n_x_explains, len(x_test))
    budgets = get_budgets(n)

    if args.mode == "gt-only":
        if args.parallelism != "game":
            print(
                f"  [gt-only] Note: parallelism={args.parallelism!r} will only precompute "
                "GT for the selected task's game."
            )

        print(
            f"  GT-only mode: precomputing ground truth for {n_x_actual} x_explain point(s)."
        )
        if game_cfg["game_set"] in _NONTREE_GAME_SETS:
            explainer = None
        else:
            print("  Building InterventionalTreeExplainer ...")
            explainer = InterventionalTreeExplainer(
                model, x_train, index="SII", max_order=2, class_index=class_index
            )

        for x_id in range(n_x_actual):
            x_explain = x_test[x_id]
            game = (
                _build_instance_game(game_cfg, x_explain, model, x_train, class_index)
                if game_cfg["game_set"] in _NONTREE_GAME_SETS
                else None
            )
            target_pairs, gt_values = _load_or_compute_gt(
                game_cfg=game_cfg,
                x_id=x_id,
                x_explain=x_explain,
                explainer=explainer,
                top_k=args.top_k,
                gt_dir=gt_dir,
                compute_gt=True,
                recompute=args.recompute_gt,
                game=game,
            )
            print(
                f"  [gt-only] x_id={x_id}: cached {len(target_pairs)} pairs, "
                f"max |SII|={max(abs(v) for v in gt_values.values()):.4f}"
            )

        return

    # Resolve x_id_range now that we know the actual test-set size
    if x_id_range_cfg is None:
        x_id_range = list(range(n_x_actual))
    else:
        # Filter out any x_ids that exceed the actual test set
        x_id_range = [xid for xid in x_id_range_cfg if xid < n_x_actual]

    print(f"  n_players={n}, n_x_explains={len(x_id_range)}, budgets={budgets}")
    if any(m.split("@", 1)[0] in CALLABLE_METHOD_NAMES for m in methods_to_run):
        print(
            "  [ShaplEIG] capped budget axis: "
            f"{get_budgets_for_method('SelectionShaplEIG-set', n)}"
        )

    # Build ground truth explainer (shared across all methods and x_explains for
    # this task). The non-tree families compute GT from the game object instead.
    if game_cfg["game_set"] in _NONTREE_GAME_SETS:
        explainer = None
    else:
        print("  Building InterventionalTreeExplainer ...")
        explainer = InterventionalTreeExplainer(
            model, x_train, index="SII", max_order=2, class_index=class_index
        )

    # Run each method
    n_failed = 0
    for method_name in methods_to_run:
        try:
            # ShaplEIG uses its own capped, coarser budget axis (see get_budgets_for_method);
            # all other methods share the default axis computed above.
            method_budgets = get_budgets_for_method(method_name, n)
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
                budgets=method_budgets,
                args=args,
                gt_dir=gt_dir,
                results_dir=results_dir,
                x_id_for_shard=x_id_for_shard,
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

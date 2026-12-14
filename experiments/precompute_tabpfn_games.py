"""Precompute the TabPFN explanation games of the benchmark.

Each game explains one prediction of a TabPFN model: the players are the features, and
a coalition evaluates the model with the absent features masked by ``+inf``, which
TabPFN handles natively as missing values. The games are small enough (at most 20
features) to store the value of every coalition, so the benchmark reads them as lookup
tables and obtains the exact interactions by enumeration.

Per (dataset, instance) the script

1. loads and shuffles the dataset with ``GameBenchmarkSetup`` (shapiq's dataset loading),
2. applies the row cap and takes the 80/20 train/test split,
3. fits TabPFN once on the training rows with a reusable on-device cache,
4. evaluates all ``2^n`` coalitions for the test row and writes them as a shapiq game:

    precomputed/{Dataset}_LocalExplanation_Game/{n}/model_name=tabpfn_imputer=tabpfn_{i}.json

which is where ``benchmark_budget_mse.py --game-set tabpfn`` looks for them.

Requires ``tabpfn>=8.1`` and, for the Excel file of the real-estate dataset,
``openpyxl`` (neither is part of the locked project dependencies):
``uv pip install "tabpfn>=8.1" openpyxl``. The TabPFN checkpoint is downloaded on
first use.

Usage:
    # Datasets and their task ids:
    uv run python experiments/precompute_tabpfn_games.py --list-datasets

    # One (dataset, instance) task; 30 instances per dataset:
    uv run python experiments/precompute_tabpfn_games.py --task-id 0

    # All 30 instances of one dataset:
    uv run python experiments/precompute_tabpfn_games.py --dataset bike_sharing --points 0-29
"""

from __future__ import annotations

# torch must be imported before shapiq.
import torch  # isort: skip

import argparse
import copy
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from shapiq.imputer.marginal_imputer import MarginalImputer
from shapiq_games.benchmark.local_xai.base import LocalExplanation
from shapiq_games.benchmark.setup import GameBenchmarkSetup

if TYPE_CHECKING:
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    from shapiq.typing import CoalitionMatrix, GameValues

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

_REPO_ROOT = Path(__file__).resolve().parent.parent

RANDOM_STATE = 40
TEST_SIZE = 0.2
MIN_TEST_SAMPLES = 30

# Explained instances per dataset (the first rows of the test split).
N_INSTANCES = 30

# Cap on the total number of rows, applied before the train/test split:
#   small -> min(1300,  n) -> 1040 train /  260 test
#   large -> min(12500, n) -> 10000 train / 2500 test
ROW_CAPS: dict[str, int] = {"small": 1300, "large": 12_500}

# ``inference_config={"PASSTHROUGH_INF": True}`` needs TabPFN >= 8.1.
MIN_TABPFN_VERSION = (8, 1)

# shapiq dataset -> (name of the game folder, number of features). The order defines the
# task ids and matches ``TABPFN_GAMES`` in ``benchmark_budget_mse.py``.
DATASETS: dict[str, tuple[str, int]] = {
    "california_housing": ("CaliforniaHousing", 8),
    "bike_sharing": ("BikeSharing", 12),
    "forest_fires": ("ForestFires", 13),
    "adult_census": ("AdultCensus", 14),
    "real_estate": ("RealEstate", 15),
    "tabarena_credit_g": ("CreditG", 20),
}


def game_path(out_dir: Path, dataset_name: str, point: int) -> Path:
    """File of one precomputed game instance, as the benchmark drivers expect it."""
    folder, n_players = DATASETS[dataset_name]
    return (
        out_dir
        / f"{folder}_LocalExplanation_Game"
        / str(n_players)
        / f"model_name=tabpfn_imputer=tabpfn_{point}.json"
    )


# --------------------------------------------------------------------------- #
# The +inf imputer
# --------------------------------------------------------------------------- #


class TabPFNInfImputer(MarginalImputer):
    """An imputer for TabPFN that masks absent features with ``+inf``.

    When a coalition leaves a feature out, this imputer sets that feature to ``+inf``
    and lets TabPFN's native missing-value handling absorb it, one forward pass per
    coalition.

    Note:
        The TabPFN model must be constructed with
        ``inference_config={"PASSTHROUGH_INF": True}`` (``tabpfn>=8.1``). Without it
        TabPFN rejects non-finite inputs at validation and every coalition evaluation
        fails.

    Attributes:
        empty_prediction: The model's prediction with all features missing.
    """

    def __init__(
        self,
        model: TabPFNClassifier | TabPFNRegressor,
        data: np.ndarray,
        *,
        x: np.ndarray | None = None,
        class_index: int | None = None,
        normalize: bool = False,
    ) -> None:
        """Initializes the TabPFNInfImputer.

        Args:
            model: A fitted ``TabPFNClassifier`` / ``TabPFNRegressor`` built with
                ``inference_config={"PASSTHROUGH_INF": True}``.
            data: Background data ``(n_samples, n_features)``. Only its feature count is
                used; absent features are set to ``+inf``.
            x: The explanation point. If ``None``, call :meth:`fit` before use.
            class_index: Class to explain for classifiers. Defaults to ``None``, which
                shapiq resolves to class ``1``.
            normalize: Normalize game values to zero for the empty coalition.
        """
        # Deferred import: shapiq.explainer imports shapiq.imputer at module level.
        from shapiq.explainer.utils import get_predict_function_and_model_type

        predict_fn, _ = get_predict_function_and_model_type(model, class_index=class_index)

        def _callable_model(x_data: np.ndarray) -> np.ndarray:
            return predict_fn(model, x_data)

        super().__init__(
            model=_callable_model,
            data=data,
            x=x,
            sample_size=1,  # unused: value_function is overridden
            normalize=normalize,
        )

    def value_function(self, coalitions: CoalitionMatrix) -> GameValues:
        """Masks absent features with ``+inf`` and calls the model once per batch.

        Args:
            coalitions: Boolean array ``(n_coalitions, n_features)``; ``True`` marks
                present features.

        Returns:
            The model's predictions on the masked data points.
        """
        x_masked = np.tile(self.x, (coalitions.shape[0], 1))
        # Integer and boolean arrays cannot hold +inf.
        if np.issubdtype(x_masked.dtype, np.integer) or x_masked.dtype == bool:
            x_masked = x_masked.astype(float)
        x_masked[~coalitions] = np.inf
        outputs = self.predict(x_masked)
        # Pin empty coalitions to the stored empty prediction, so that the value of the
        # empty coalition is exactly zero after normalization.
        outputs[~np.any(coalitions, axis=1)] = self.empty_prediction
        return outputs

    def calc_empty_prediction(self) -> float:
        """Computes the empty-coalition value as one forward pass on a full ``+inf`` row.

        Returns:
            The model's prediction with all features missing.
        """
        empty_row = np.full((1, self.n_features), np.inf)
        empty_prediction = float(np.mean(self.predict(empty_row)))
        self.empty_prediction = empty_prediction
        if self.normalize:
            self.normalization_value = empty_prediction
        return empty_prediction


# --------------------------------------------------------------------------- #
# Data preparation and model construction
# --------------------------------------------------------------------------- #


def check_tabpfn_version() -> str:
    """Aborts unless TabPFN is new enough for ``PASSTHROUGH_INF``.

    Older versions transform the ``+inf`` sentinel in their preprocessing pipeline
    instead of passing it to the model, so the games would hold wrong values rather than
    fail.

    Returns:
        The installed TabPFN version string.

    Raises:
        RuntimeError: If TabPFN is not installed or older than 8.1.
    """
    required = ".".join(str(v) for v in MIN_TABPFN_VERSION)
    try:
        import tabpfn
    except ImportError as exc:
        msg = f"tabpfn is not installed; run `uv pip install 'tabpfn>={required}' openpyxl`."
        raise RuntimeError(msg) from exc

    version = getattr(tabpfn, "__version__", "0")
    parts = []
    for chunk in str(version).split(".")[:2]:
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 2:
        parts.append(0)
    if tuple(parts) < MIN_TABPFN_VERSION:
        msg = (
            f"+inf masking requires tabpfn >= {required} for "
            f'inference_config={{"PASSTHROUGH_INF": True}}, but tabpfn {version} is '
            "installed. Older versions transform +inf in their preprocessing before it "
            "reaches the model, so the precomputed values would be wrong. Upgrade with "
            f"`uv pip install 'tabpfn>={required}'`."
        )
        raise RuntimeError(msg)
    return str(version)


def split_with_row_cap(
    setup: GameBenchmarkSetup,
    rows: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Applies the row cap and takes the train/test split.

    ``GameBenchmarkSetup`` has already shuffled the data with its ``random_state``; the
    cap keeps the first rows of that order and the split is taken afterwards.

    Args:
        setup: An initialized setup whose ``x_data`` / ``y_data`` are shuffled.
        rows: ``"small"`` (1300 rows) or ``"large"`` (12500 rows).

    Returns:
        ``(x_train, y_train, x_test, y_test)`` after capping and splitting.

    Raises:
        ValueError: If the dataset is too small to keep a test set.
    """
    cap = ROW_CAPS[rows]
    x_data, y_data = setup.x_data, setup.y_data
    n_samples = min(cap, x_data.shape[0])
    x_data, y_data = x_data[:n_samples], y_data[:n_samples]

    n_data = x_data.shape[0]
    n_test = max(int(TEST_SIZE * n_data), MIN_TEST_SAMPLES)
    if n_test >= n_data:
        msg = (
            f"Dataset {setup.dataset_name} has only {n_data} samples after the {rows} "
            f"cap, too few to keep {MIN_TEST_SAMPLES} test rows."
        )
        raise ValueError(msg)
    n_train = n_data - n_test
    return (
        copy.deepcopy(x_data[:n_train]),
        copy.deepcopy(y_data[:n_train]),
        copy.deepcopy(x_data[n_train:]),
        copy.deepcopy(y_data[n_train:]),
    )


def build_tabpfn_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    dataset_type: str,
    random_state: int,
) -> Any:
    """Fits a TabPFN model that accepts ``+inf`` inputs.

    The training context is the same for every coalition, so the model is fitted once
    with a reusable on-device cache. ``PASSTHROUGH_INF`` lets ``+inf`` inputs reach the
    model, which handles them as missing values.

    Args:
        x_train: Training features.
        y_train: Training labels.
        dataset_type: ``"classification"`` or ``"regression"``.
        random_state: Random state for the model.

    Returns:
        The fitted TabPFN model with its cache kept on the device.
    """
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    if dataset_type == "classification":
        model_cls: Any = TabPFNClassifier
        checkpoint = "tabpfn-v3-classifier-v3_default.ckpt"
    else:
        model_cls = TabPFNRegressor
        checkpoint = "tabpfn-v3-regressor-v3_default.ckpt"

    model = model_cls(
        model_path=checkpoint,
        n_estimators=1,
        random_state=random_state,
        device="auto",
        fit_mode="fit_with_cache",
        inference_precision=torch.float32,
        inference_config={"PASSTHROUGH_INF": True},
    )
    model.fit(x_train, y_train)
    # Keep the cache on the device so that every coalition reuses it.
    model.executor_.keep_cache_on_device = True
    return model


def build_game(dataset_name: str, point: int, rows: str) -> LocalExplanation:
    """Builds the game of one explained instance.

    Args:
        dataset_name: A shapiq dataset identifier from :data:`DATASETS`.
        point: Index of the test-set row to explain.
        rows: Row-cap variant, ``"small"`` or ``"large"``.

    Returns:
        A ``LocalExplanation`` game backed by a fitted :class:`TabPFNInfImputer`.

    Raises:
        ValueError: If the dataset does not have the expected number of features or
            ``point`` is outside the test set.
    """
    # model_name=None loads and shuffles the data only; the TabPFN model is fitted below
    # on the capped split.
    setup = GameBenchmarkSetup(
        dataset_name=dataset_name,
        model_name=None,
        verbose=False,
        random_state=RANDOM_STATE,
        test_size=TEST_SIZE,
    )
    x_train, y_train, x_test, _y_test = split_with_row_cap(setup, rows)

    expected_players = DATASETS[dataset_name][1]
    if x_train.shape[1] != expected_players:
        msg = (
            f"{dataset_name} has {x_train.shape[1]} features, expected {expected_players}."
        )
        raise ValueError(msg)
    if point >= x_test.shape[0]:
        msg = (
            f"point {point} is outside the test set of {dataset_name} "
            f"({x_test.shape[0]} rows under the {rows} cap)."
        )
        raise ValueError(msg)

    x_explain = x_test[point]
    model = build_tabpfn_model(
        x_train, y_train, dataset_type=setup.dataset_type, random_state=RANDOM_STATE
    )

    # The imputer derives its own predict function from the model; for classifiers it
    # explains shapiq's default class 1.
    imputer = TabPFNInfImputer(model=model, data=x_train, normalize=False)
    imputer.fit(x_explain)

    return LocalExplanation(
        data=x_train,
        model=imputer.predict,  # required by the constructor; the imputer does the work
        x=x_explain,
        imputer=imputer,
        normalize=True,
        random_state=RANDOM_STATE,
        verbose=False,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_points(spec: str) -> list[int]:
    """Parses a point spec like ``"3"`` or ``"0-9"`` into a list of indices."""
    if "-" in spec:
        start, end = spec.split("-", 1)
        return list(range(int(start), int(end) + 1))
    return [int(spec)]


def main() -> None:
    """Resolve the work list and precompute each game."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help=(
            f"Task id: task // {N_INSTANCES} selects the dataset, task %% {N_INSTANCES} "
            "the instance (default: $SLURM_ARRAY_TASK_ID)."
        ),
    )
    parser.add_argument("--dataset", default=None, help="Dataset name (instead of --task-id).")
    parser.add_argument(
        "--points",
        default=f"0-{N_INSTANCES - 1}",
        help="Instance index or inclusive range for --dataset, e.g. '0-9'.",
    )
    parser.add_argument(
        "--rows",
        choices=sorted(ROW_CAPS),
        default="large",
        help=(
            "Row cap: 'small' = 1300 rows (1040 train / 260 test), "
            "'large' = 12500 rows (10000 train / 2500 test)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "precomputed",
        help="Root directory of the precomputed games (default: precomputed).",
    )
    parser.add_argument(
        "--override", action="store_true", help="Recompute games whose file already exists."
    )
    parser.add_argument(
        "--list-datasets", action="store_true", help="Print the datasets and exit."
    )
    args = parser.parse_args()

    names = list(DATASETS)
    if args.list_datasets:
        for i, name in enumerate(names):
            first = i * N_INSTANCES
            print(f"{i:2d}  {name:22s} n={DATASETS[name][1]:2d}  "
                  f"(tasks {first}-{first + N_INSTANCES - 1})")
        return

    task_id = args.task_id
    if task_id is None and args.dataset is None and "SLURM_ARRAY_TASK_ID" in os.environ:
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])

    if task_id is not None:
        dataset_id, point = divmod(task_id, N_INSTANCES)
        if dataset_id >= len(names):
            parser.error(f"--task-id {task_id} is out of range (0-{len(names) * N_INSTANCES - 1}).")
        work = [(names[dataset_id], point)]
    elif args.dataset is not None:
        if args.dataset not in DATASETS:
            parser.error(f"unknown dataset {args.dataset!r}; choose from {', '.join(names)}.")
        work = [(args.dataset, p) for p in parse_points(args.points)]
    else:
        parser.error("provide --task-id, or --dataset (with --points).")

    version = check_tabpfn_version()
    print(f"tabpfn {version} | row cap '{args.rows}' = {ROW_CAPS[args.rows]} rows")

    for dataset_name, point in work:
        save_path = game_path(args.out_dir, dataset_name, point)
        if save_path.exists() and not args.override:
            print(f"{save_path} exists, skipping (use --override to recompute).")
            continue
        game = build_game(dataset_name, point, args.rows)
        print(
            f"Precomputing {dataset_name} instance {point}: "
            f"{game.n_players} players, 2^{game.n_players} coalitions"
        )
        game.precompute()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        game.save(save_path)
        print(f"  saved -> {save_path}")


if __name__ == "__main__":
    main()

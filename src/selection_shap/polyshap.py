"""Vendored PolySHAP estimator with ``approximate_given`` for Selection use.

Adapted from the PolySHAP reference implementation (Fumagalli et al., PolySHAP,
arXiv:2601.18608). Behavior of ``approximate`` is preserved; this module only
adds an ``approximate_given`` entry point so PolySHAP can serve as the base
approximator inside :class:`selection_shap.SelectionSHAPIQ`.

Row contract for ``approximate_given``:
    - row 0 = empty coalition; ``game_values[0]`` is the empty-set value.
    - row 1 = grand coalition of the (sub-)game; ``game_values[1]`` is v(N).
    - rows 2.. = sampled coalitions with their values and sampling weights.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import binom
from shapiq.approximator.base import Approximator
from shapiq.interaction_values import InteractionValues
from shapiq.utils.sets import powerset

if TYPE_CHECKING:
    from collections.abc import Callable


__all__ = ["PolySHAP", "ExplanationFrontierGenerator"]


class ExplanationFrontierGenerator:
    """Helper to build the ``explanation_frontier`` dict expected by PolySHAP."""

    def __init__(self, N: set) -> None:
        """Initialize the generator for the player set ``N``."""
        self.N = N
        self.n = len(N)

    def generate_kadd(self, max_order: int, sizes_to_exclude: list[int] | None = None) -> dict:
        """Map all interactions up to ``max_order`` (minus excluded sizes) to a column index."""
        explanation_basis: dict = {}
        pos = 0
        for S in powerset(self.N, max_size=max_order):
            if sizes_to_exclude is None or len(S) not in sizes_to_exclude:
                explanation_basis[S] = pos
                pos += 1
        return explanation_basis

    def generate_prior(self, Q_prior: list[tuple[int, ...]]) -> dict:
        """Map the given interactions to their list position."""
        explanation_basis: dict = {}
        for pos, S in enumerate(Q_prior):
            explanation_basis[S] = pos
        return explanation_basis

    def generate_partial(
        self, n_explanation_terms: int, sizes_to_exclude: list[int] | None = None
    ) -> dict:
        """Map the first ``n_explanation_terms`` interactions of a random player relabelling.

        Uses NumPy's global random state.
        """
        perm = list(self.N)
        np.random.shuffle(perm)
        explanation_basis: dict = {}
        S_pos = 0
        for S in powerset(self.N):
            if sizes_to_exclude is not None and len(S) in sizes_to_exclude:
                continue
            if S_pos < n_explanation_terms:
                explanation_basis[tuple(sorted([perm[i] for i in S]))] = S_pos
                S_pos += 1
            else:
                break
        return explanation_basis


class PolySHAP(Approximator):
    """Estimates Shapley values via polynomial regression on a Möbius basis.

    Args:
        n: Number of players.
        explanation_frontier: Dictionary ``{interaction_tuple: regression_column_index}``.
            Must contain all singletons ``(i,)`` for ``i in range(n)`` plus the empty
            tuple ``()`` and any interactions to include in the regression.
        pairing_trick: If ``True``, apply the pairing trick in the sampler.
        sampling_weights: Optional ``(n + 1,)`` array of per-size sampling weights.
        random_state: Seed for the sampler.
    """

    def __init__(
        self,
        n: int,
        explanation_frontier: dict | None = None,
        pairing_trick: bool = False,
        sampling_weights: np.ndarray | None = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n,
            min_order=0,
            max_order=1,
            index="SV",
            top_order=False,
            random_state=random_state,
            pairing_trick=pairing_trick,
            sampling_weights=sampling_weights,
        )

        if explanation_frontier is None:
            explanation_frontier = ExplanationFrontierGenerator(set(range(n))).generate_kadd(1)

        # Verify explanation set contains all singletons.
        for i in self._grand_coalition_set:
            if (i,) not in explanation_frontier:
                raise ValueError("PolySHAP requires all main effects in the interaction lookup.")

        self.interaction_matrix_binary = np.zeros(
            (len(explanation_frontier), self.n), dtype=bool
        )
        self.explanation_frontier = explanation_frontier
        for S, pos in explanation_frontier.items():
            self.interaction_lookup[S] = pos
            self.interaction_matrix_binary[pos, S] = True

        self.runtime_last_approximate_run: dict[str, float] = {}
        self.n_variables = len(explanation_frontier) - 1  # exclude empty coalition

    def _init_kernel_weights(self) -> np.ndarray:
        """Initialize per-size KernelSHAP weights (size ``n + 1``)."""
        weight_vector = np.zeros(shape=self.n + 1)
        for s in range(self.n + 1):
            if (s < 1) or (s > self.n - 1):
                weight_vector[s] = 0
            else:
                weight_vector[s] = 1 / ((self.n - 1) * binom(self.n - 2, s - 1))
        return weight_vector

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def approximate(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> InteractionValues:
        """Sample ``budget`` coalitions and run the PolySHAP regression."""
        t0 = time.time()
        self._sampler.sample(budget)
        t_sample = time.time()
        self.runtime_last_approximate_run["sampling"] = t_sample - t0

        coalitions_matrix = self._sampler.coalitions_matrix
        coalitions_size = self._sampler.coalitions_size
        sampling_adjustment_weights = self._sampler.sampling_adjustment_weights

        game_values = game(coalitions_matrix)
        t_eval = time.time()
        self.runtime_last_approximate_run["evaluations"] = t_eval - t_sample

        result = self._regression(
            coalitions_matrix=coalitions_matrix,
            coalitions_size=coalitions_size,
            sampling_adjustment_weights=sampling_adjustment_weights,
            game_values=game_values,
            budget=int(coalitions_matrix.shape[0]),
        )
        self.runtime_last_approximate_run["regression"] = time.time() - t_eval
        self.runtime_last_approximate_run["total"] = time.time() - t0
        return result

    def approximate_given(
        self,
        coalitions_matrix: np.ndarray,
        game_values: np.ndarray,
        sampling_adjustment_weights: np.ndarray,
        *args: object,  # noqa: ARG002
        **kwargs: object,  # noqa: ARG002
    ) -> InteractionValues:
        """Run the PolySHAP regression on pre-sampled coalitions.

        See module docstring for the required row layout (row 0 = empty,
        row 1 = grand coalition, rows 2.. = sampled coalitions).
        """
        t0 = time.time()
        coalitions_matrix = np.asarray(coalitions_matrix)
        game_values = np.asarray(game_values, dtype=float).copy()
        sampling_adjustment_weights = np.asarray(sampling_adjustment_weights, dtype=float)
        coalitions_size = coalitions_matrix.sum(axis=1).astype(int)

        result = self._regression(
            coalitions_matrix=coalitions_matrix,
            coalitions_size=coalitions_size,
            sampling_adjustment_weights=sampling_adjustment_weights,
            game_values=game_values,
            budget=int(coalitions_matrix.shape[0]),
        )
        self.runtime_last_approximate_run["total"] = time.time() - t0
        return result

    # ------------------------------------------------------------------
    # Core regression (shared by both entry points)
    # ------------------------------------------------------------------

    def _regression(
        self,
        coalitions_matrix: np.ndarray,
        coalitions_size: np.ndarray,
        sampling_adjustment_weights: np.ndarray,
        game_values: np.ndarray,
        budget: int,
    ) -> InteractionValues:
        """Solve the efficiency-constrained regression (rows 0/1 = empty/full anchors)."""
        kernel_weights = self._init_kernel_weights()
        self.projection_matrix = np.identity(self.n_variables) - 1 / self.n_variables

        empty_set_value = float(game_values[0])
        game_values = game_values - empty_set_value
        full_set_value = float(game_values[1])

        sampling_normalization = np.sqrt(
            kernel_weights[coalitions_size[2:]] * sampling_adjustment_weights[2:]
        )

        # More rows than singletons + empty set means higher-order interactions are present.
        if self.interaction_matrix_binary.shape[0] > self.n + 1:
            X_tilde = np.zeros((budget - 2, len(self.explanation_frontier) - 1))
            for pos, row in enumerate(self.interaction_matrix_binary[1:, :]):
                X_tilde[:, pos] = (
                    np.all(row <= coalitions_matrix[2:, :], axis=1) * sampling_normalization
                )
        else:
            X_tilde = sampling_normalization[:, np.newaxis] * coalitions_matrix[2:, :]

        y_tilde = game_values[2:] * sampling_normalization

        lstsq_solution = np.linalg.lstsq(
            X_tilde @ self.projection_matrix,
            y_tilde - full_set_value / self.n_variables * np.sum(X_tilde, axis=1),
            rcond=None,
        )[0]

        interaction_representation = np.zeros(self.n_variables + 1, dtype=float)
        interaction_representation[0] = empty_set_value
        interaction_representation[1:] = full_set_value / self.n_variables + lstsq_solution

        sv, sv_lookup = self._transform_to_shapley(interaction_representation)

        return InteractionValues(
            values=sv,
            index="SV",
            interaction_lookup=sv_lookup,
            baseline_value=empty_set_value,
            min_order=self.min_order,
            max_order=self.max_order,
            n_players=self.n,
            estimated=not budget >= 2**self.n,
            estimation_budget=budget,
            target_index=self.index,
        )

    def _transform_to_shapley(self, input_values: np.ndarray) -> tuple[np.ndarray, dict]:
        """Aggregate the Möbius coefficients into Shapley values and their lookup."""
        sv = np.zeros(self.n + 1)
        sv_lookup: dict[tuple[int, ...], int] = {}
        for interaction, interaction_pos in self.interaction_lookup.items():
            if len(interaction) == 0:
                sv[0] = input_values[interaction_pos]
                sv_lookup[()] = 0
            for i in interaction:
                sv[i + 1] += input_values[interaction_pos] / len(interaction)
                sv_lookup[(i,)] = i + 1
        return sv, sv_lookup

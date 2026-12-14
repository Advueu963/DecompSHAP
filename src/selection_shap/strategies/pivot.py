"""Strategies that force one pivot assignment per target.

The ``global``, ``per_target`` and ``callable`` strategies share the bookkeeping of the
three estimation modes (all pairs, one target, a set of targets); they differ in how the
sub-games of a pivot are sampled. :class:`PivotStrategy` implements the bookkeeping once
and leaves the sampling to two hooks:

- :meth:`PivotStrategy.pairwise_phi` solves the two sub-games of every pivot of an
  order-2 problem,
- :meth:`PivotStrategy.general_phi` estimates targets of any order.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from ..pivots import select_pivot_assignment
from .base import Estimate, SamplingStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

__all__ = ["PivotStrategy"]


class PivotStrategy(SamplingStrategy):
    """Base of the strategies that estimate a target from the sub-games of its pivot."""

    @abstractmethod
    def pairwise_phi(
        self,
        pivots: list[int],
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[float, dict[int, dict[int, float]], float]:
        """Estimate the pairwise interactions of every pivot with all other players.

        Args:
            pivots: Players forced in and out; each one defines two sub-games.
            budget: Number of game evaluations available.
            game: The cooperative game callable.

        Returns:
            Tuple ``(baseline_value, phi, evaluations)`` where ``phi[j][i]`` estimates the
            interaction of pivot ``j`` with player ``i``.
        """

    @abstractmethod
    def general_phi(
        self,
        targets: list[tuple[tuple[int, ...], tuple[int, ...]]],
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[float, dict[tuple[int, ...], float], float]:
        """Estimate targets of any order.

        Args:
            targets: Pairs ``(target, oriented_target)``: the sorted target and the same
                players with the read-out player first.
            budget: Number of game evaluations available.
            game: The cooperative game callable.

        Returns:
            Tuple ``(baseline_value, values, evaluations)`` with one value per target.
        """

    def estimate(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> Estimate:
        """Dispatch to the estimation mode of the estimator's targets."""
        estimator = self.estimator
        if estimator._target_set is not None:
            return self._estimate_set(budget, game)
        if estimator._target_interaction is None:
            return self._estimate_all_pairs(budget, game)
        if len(estimator._target_interaction) > 2:
            target = estimator._target_interaction
            baseline_value, values, evaluations = self.general_phi(
                [(target, target)], budget, game
            )
            return Estimate(baseline_value, values, evaluations)
        return self._estimate_pair(budget, game)

    def _estimate_all_pairs(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> Estimate:
        """All pairs: every player is a pivot; the two orientations of a pair are averaged."""
        n = self.n
        baseline_value, phi, evaluations = self.pairwise_phi(list(range(n)), budget, game)
        values: dict[tuple[int, ...], float] = {}
        for i in range(n):
            for j in range(i + 1, n):
                values[(i, j)] = float((phi[j][i] + phi[i][j]) / 2.0)
        return Estimate(baseline_value, values, evaluations)

    def _estimate_pair(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> Estimate:
        """One pair: the larger index is the pivot."""
        ti, tj = self.estimator._target_pair
        baseline_value, phi, evaluations = self.pairwise_phi([tj], budget, game)
        return Estimate(baseline_value, {(ti, tj): phi[tj][ti]}, evaluations)

    def _estimate_set(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> Estimate:
        """A set of targets: one pivot per target; targets with the same pivot share sub-games."""
        estimator = self.estimator
        sorted_targets = sorted(estimator._target_set)
        pivot_assignment = select_pivot_assignment(
            sorted_targets, estimator.pivot_selection, estimator._rng
        )

        if any(len(target) > 2 for target in sorted_targets):
            oriented = []
            for target in sorted_targets:
                pivot = pivot_assignment[target]
                oriented.append((target, (pivot,) + tuple(i for i in target if i != pivot)))
            baseline_value, values, evaluations = self.general_phi(oriented, budget, game)
            return Estimate(baseline_value, values, evaluations)

        pivot_to_is: dict[int, list[int]] = {}
        for i, j in sorted_targets:
            pivot = pivot_assignment[(i, j)]
            non_pivot = j if pivot == i else i
            pivot_to_is.setdefault(pivot, []).append(non_pivot)
        sorted_pivots = sorted(pivot_to_is.keys())

        baseline_value, phi, evaluations = self.pairwise_phi(sorted_pivots, budget, game)
        values = {}
        for j in sorted_pivots:
            for i in pivot_to_is[j]:
                values[(min(i, j), max(i, j))] = phi[j][i]
        return Estimate(baseline_value, values, evaluations, {"n_pivots": len(sorted_pivots)})

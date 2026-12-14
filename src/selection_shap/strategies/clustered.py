"""The ``clustered`` strategy: ``max_sharing`` inside player-disjoint groups of targets."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..pivots import cluster_targets, v_assignment_max_independent
from .base import Estimate
from .max_sharing import MaxSharingStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

__all__ = ["ClusteredStrategy"]


class ClusteredStrategy(MaxSharingStrategy):
    """Targets that share no player are estimated separately, each group by ``max_sharing``.

    Splitting the targets into connected components keeps every group's forced set small,
    so the enumeration that makes ``max_sharing`` expensive stays cheap, while targets
    inside a group still share all their evaluations.
    """

    name = "clustered"

    def estimate(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> Estimate:
        """Estimate all targets cluster by cluster."""
        targets = self.estimator.target_list()
        baseline_value, values, evaluations = self.run_clustered(targets, budget, game)
        return Estimate(baseline_value, values, evaluations)

    def run_clustered(
        self,
        targets: list[tuple[int, ...]],
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[float, dict[tuple[int, ...], float], float]:
        """Cluster the targets and run ``max_sharing`` within each cluster.

        Same arguments and return value as :meth:`run_factored`.
        """
        clusters = cluster_targets(targets)
        # Each cluster's factored cost is ≈ m_free · 2^{|P_c|}; allocate budget so the
        # per-cluster m_free is uniform (cluster budget ∝ its cube 2^{|P_c|}).
        cubes: list[int] = []
        for cluster in clusters:
            _, forced_c, _ = v_assignment_max_independent(cluster)
            cubes.append(2 ** len(forced_c))
        total_cube = sum(cubes) or 1

        baseline = 0.0
        values: dict[tuple[int, ...], float] = {}
        n_evals = 0.0
        for cluster, cube in zip(clusters, cubes):
            if budget >= 2**self.n:
                budget_c = budget  # full enumeration per cluster → exact
            else:
                budget_c = max(2 * cube, int(budget * cube / total_cube))
            baseline, vals_c, ev_c = self.run_factored(cluster, budget_c, game)
            values.update(vals_c)
            n_evals += ev_c
        return baseline, values, n_evals

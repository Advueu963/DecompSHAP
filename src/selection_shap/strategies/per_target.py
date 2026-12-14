"""The ``per_target`` strategy: a paired sample for the sub-games of each target."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..sampling_weights import (
    accepts_log_sampling_weights,
    build_mc_log_sampling_adjustment_weights,
    mc_log_weight_basis,
)
from ..subgames import (
    all_subsets,
    cached_evaluator,
    eff_idx,
    eff_idx_given_removed,
    insert_forced_columns,
)
from .pivot import PivotStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

    from shapiq.interaction_values import InteractionValues

__all__ = ["PerTargetStrategy"]


class PerTargetStrategy(PivotStrategy):
    """A fresh paired sample on the reduced game of each forced player set.

    The sub-games of one target (or of one pivot) differ only in the values of the
    forced players. They are solved on the same coalitions of the remaining players,
    drawn with the pairing trick by the base approximator's own sampler, so their
    difference is taken between correlated estimates. No evaluations are shared between
    targets; the budget is divided among them.
    """

    name = "per_target"

    def _run_configuration_group(
        self,
        removed_players: list[int],
        configs: list[dict[int, int]],
        n_samples: int,
        ev: Callable[[np.ndarray], np.ndarray],
        baseline: float,
        seed_base: int,
    ) -> list[InteractionValues]:
        """Run the base approximator on each forced configuration sharing one paired sample.

        Args:
            removed_players: The forced players ``P_U`` (defines ``M = N \\ P_U``).
            configs: One ``{player: 0|1}`` dict per configuration, all over ``P_U``.
            n_samples: Paired-sample size to draw over ``M``.
            ev: Shared cached evaluator from :func:`cached_evaluator`.
            baseline: ``v(∅)`` (subtracted from every value).
            seed_base: Base seed; the sampler uses ``seed_base`` and each config's
                approximator uses ``seed_base + 1 + config_index``.

        Returns:
            One :class:`InteractionValues` per entry of ``configs`` (same order).
        """
        n = self.n
        n_eff = n - len(removed_players)
        full_eff = 2**n_eff
        n_samples = min(full_eff, max(2, int(n_samples)))

        # One paired sample over M = N \ removed_players, reused by every config.
        sampler = self.estimator.make_base_approximator(n_eff, seed_offset=seed_base)._sampler
        sampler.sample(n_samples)
        T = sampler.coalitions_matrix.astype(np.uint8)
        w = sampler.sampling_adjustment_weights
        # Log-space counterpart of ``w`` (see accepts_log_sampling_weights).
        log_w = sampler.log_sampling_adjustment_weights
        counter = sampler.coalitions_counter

        # Reorder so row 0 = ∅ and row 1 = M (the grand coalition of the reduced
        # game). PolySHAP/OddSHAP read rows 0/1 as their empty/full anchors and
        # ignore those rows' weights; KernelSHAP needs ∅ and M to keep their real
        # (non-zero) sampling weights so its big-M edge kernel weights enforce
        # efficiency. ``∅`` and ``M`` are a complementary pair, so the sample stays
        # complement-closed (paired).
        sizes = T.sum(axis=1)
        empty_idx = int(np.flatnonzero(sizes == 0)[0])
        grand_idx = int(np.flatnonzero(sizes == n_eff)[0])
        rest = [r for r in range(T.shape[0]) if r not in (empty_idx, grand_idx)]
        order = [empty_idx, grand_idx, *rest]
        coal = T[order]
        weights_ordered = w[order]
        log_weights_ordered = log_w[order]
        counter_ordered = counter[order].astype(float)
        singleton_interactions = [(k,) for k in range(n_eff)]

        results: list[InteractionValues] = []
        for cfg_idx, forced in enumerate(configs):
            values_reduced = ev(insert_forced_columns(coal, forced, self.n)) - baseline
            weights_reduced = weights_ordered

            approx = self.estimator.make_base_approximator(
                n_eff, seed_offset=seed_base + 1 + cfg_idx
            )
            mc_basis = mc_log_weight_basis(approx)
            if mc_basis is not None:
                weights_reduced = build_mc_log_sampling_adjustment_weights(
                    coal,
                    counter_ordered,
                    singleton_interactions,
                    stratify_coalition_size=bool(mc_basis.stratify_coalition_size),
                    stratify_intersection=bool(mc_basis.stratify_intersection),
                )
            self.estimator.guard_regression_subgame(coal)
            if mc_basis is not None:
                results.append(
                    approx.approximate_given(
                        coal, values_reduced, weights_reduced, sampling_weights_are_log=True
                    )
                )
            elif accepts_log_sampling_weights(approx):
                results.append(
                    approx.approximate_given(
                        coal,
                        values_reduced,
                        log_weights_ordered,
                        sampling_weights_are_log=True,
                    )
                )
            else:
                results.append(
                    approx.approximate_given(coal, values_reduced, weights_reduced)
                )
        return results

    def pairwise_phi(
        self,
        pivots: list[int],
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[float, dict[int, dict[int, float]], float]:
        """Pairwise φ estimates via the paired sub-game path (one paired sample per pivot).

        Args:
            pivots: The forced players ``j`` to run a sub-game pair for.
            budget: Total budget, split evenly across the pivots' sub-games.
            game: The cooperative game callable.

        Returns:
            Tuple ``(baseline, phi, n_evals)`` with ``phi[j][i] ≈ φᵢ,ⱼ`` for every
            ``i != j`` and each pivot ``j`` in ``pivots``; ``n_evals`` counts distinct
            game evaluations.
        """
        n = self.n
        ev, cache = cached_evaluator(game)
        baseline = float(ev(np.zeros((1, n), dtype=np.uint8))[0])
        n_eff = n - 1
        n_groups = max(1, len(pivots))
        if budget >= 2**n:
            n_samples = 2**n_eff  # full enumeration; cache caps total at 2^n
        else:
            # Two configs (plus/minus) per pivot; factor 2 keeps the worst-case
            # distinct-evaluation count at or below ``budget``.
            n_samples = min(2**n_eff, max(2, budget // (2 * n_groups)))

        phi: dict[int, dict[int, float]] = {}
        for gi, j in enumerate(pivots):
            iv_plus, iv_minus = self._run_configuration_group(
                [j], [{j: 1}, {j: 0}], n_samples, ev, baseline, seed_base=gi * 4
            )
            row: dict[int, float] = {}
            for i in range(n):
                if i == j:
                    continue
                eff_i = eff_idx(i, j)
                row[i] = float(iv_plus[(eff_i,)] - iv_minus[(eff_i,)])
            phi[j] = row
        return baseline, phi, float(len(cache))

    def _interaction_general(
        self,
        interaction: tuple[int, ...],
        n_samples: int,
        ev: Callable[[np.ndarray], np.ndarray],
        baseline: float,
        seed_base: int,
    ) -> float:
        """Estimate one arbitrary-order interaction via the paired path.

        All ``2^{|interaction|-1}`` forced configurations share the same forced set
        ``P_U`` (the non-``V`` players) and hence one paired ``M``-sample.

        Args:
            interaction: The target, with the read-out player ``V`` first.
            n_samples: Paired-sample size to draw over ``M``.
            ev: Shared cached evaluator from :func:`cached_evaluator`.
            baseline: ``v(∅)``.
            seed_base: Base seed for the sampler and the sub-game approximators.

        Returns:
            The estimated interaction value.
        """
        v_player = interaction[0]  # the Shapley-value (read-out) player V
        forced = [p for p in interaction if p != v_player]  # P_U
        removed_players = sorted(forced)
        eff_v = eff_idx_given_removed(v_player, removed_players)

        configs: list[dict[int, int]] = []
        signs: list[float] = []
        # The 2^{|interaction|-1} forced configurations over P_U and their signs in the
        # decomposition.
        for plus_tuple in all_subsets(forced):
            plus_set = set(plus_tuple)
            configs.append({p: (1 if p in plus_set else 0) for p in forced})
            signs.append(-1.0 if ((len(interaction) - len(plus_tuple) - 1) % 2) else 1.0)

        ivs = self._run_configuration_group(
            removed_players, configs, n_samples, ev, baseline, seed_base
        )
        value = 0.0
        for sign, iv in zip(signs, ivs):
            value += sign * float(iv[(eff_v,)])
        return value

    def general_phi(
        self,
        targets: list[tuple[tuple[int, ...], tuple[int, ...]]],
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[float, dict[tuple[int, ...], float], float]:
        """Targets of any order, each from its own paired sample."""
        ev, cache = cached_evaluator(game)
        baseline_value = float(ev(np.zeros((1, self.n), dtype=np.uint8))[0])
        total_configs = sum(2 ** (len(target) - 1) for target, _ in targets)
        values: dict[tuple[int, ...], float] = {}
        seed_cursor = 0
        for target, oriented_target in targets:
            n_configs = 2 ** (len(target) - 1)
            if budget >= 2**self.n:
                n_samples = 2 ** (self.n - (len(target) - 1))
            else:
                n_samples = max(2, budget // max(1, total_configs))
            values[target] = self._interaction_general(
                oriented_target, n_samples, ev, baseline_value, seed_base=seed_cursor
            )
            seed_cursor += n_configs + 1
        return baseline_value, values, float(len(cache))

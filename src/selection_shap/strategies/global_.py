"""The ``global`` strategy: one coalition sample shared by all sub-games."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..sampling_weights import (
    accepts_log_sampling_weights,
    build_mc_log_sampling_adjustment_weights,
    mc_log_weight_basis,
)
from ..subgames import all_subsets, eff_idx, eff_idx_given_removed
from .pivot import PivotStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

    from shapiq.interaction_values import InteractionValues

__all__ = ["GlobalStrategy"]


class GlobalStrategy(PivotStrategy):
    """One sample of the full game, split among the sub-games.

    ``budget`` coalitions of all ``n`` players are drawn and evaluated once. A sub-game
    that forces some players takes the rows that agree with its forced values, drops the
    forced columns and hands the rest to the base approximator through
    ``approximate_given``. Every evaluation thus serves many sub-games, at the price of
    losing the pairing of coalitions inside a sub-game.

    :meth:`sample_and_shift` is the hook that produces the shared batch; a subclass can
    replace the sampler (see :class:`~selection_shap.strategies.GPGlobalStrategy`).
    """

    name = "global"

    def __init__(self) -> None:
        super().__init__()
        # Log-space counterpart of the shared batch's sampling-adjustment weights, set by
        # ``sample_and_shift``; ``None`` makes every consumer use the linear weights.
        self._log_saw: np.ndarray | None = None

    def sample_and_shift(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """Sample coalitions, evaluate the game, and shift by v(∅).

        Args:
            budget: Number of coalitions to sample.
            game: The cooperative game callable.

        Returns:
            Tuple ``(coalitions_matrix, game_values, baseline_value,
            sampling_adjustment_weights)``.  ``game_values[0] == 0`` after the shift.

        Also sets :attr:`_log_saw` to the log-space counterpart of the returned weights
        (aligned row-for-row), or ``None`` when none exists. Bases that accept log weights
        use it, which is the only way to stay finite past ``n ~ 1030``.
        """
        self.estimator._sampler.sample(budget)
        coalitions_matrix = self.estimator._sampler.coalitions_matrix
        raw_values = game(coalitions_matrix)
        baseline_value = float(raw_values[0])
        game_values = raw_values - baseline_value
        sampling_adjustment_weights = self.estimator._sampler.sampling_adjustment_weights
        self._log_saw = np.asarray(
            self.estimator._sampler.log_sampling_adjustment_weights, dtype=float
        )
        return (
            coalitions_matrix,
            game_values,
            baseline_value,
            sampling_adjustment_weights,
        )

    def _run_shifted_pair(
        self,
        j: int,
        coalitions_matrix: np.ndarray,
        game_values: np.ndarray,
        sampling_adjustment_weights: np.ndarray,
        seed_offset: int,
        v_plus_empty: float = 0.0,
        v_plus_full: float | None = None,
        v_minus_full: float | None = None,
    ) -> tuple[InteractionValues, InteractionValues]:
        """Run base approximator on v⁺ⱼ and v⁻ⱼ using pre-sampled coalitions.

        Requires the base approximator to support ``approximate_given``. The shared
        coalition matrix is split into j=1 rows (for v⁺ⱼ) and j=0 rows (for v⁻ⱼ);
        column j is stripped from each sub-matrix. Two synthetic rows are then
        prepended: row 0 = empty coalition, row 1 = grand coalition. PolySHAP and
        OddSHAP read ``game_values[1]`` as the full-set value; the regression
        approximators only use the empty-set anchor.

        Args:
            j: Pivot player index.
            coalitions_matrix: Pre-sampled coalition matrix ``(budget, n)``.
                Row 0 must be the all-zeros empty coalition.
            game_values: Shifted game values ``(budget,)``, ``game_values[0] == 0``.
            sampling_adjustment_weights: Sampling weights ``(budget,)``.
            seed_offset: Seed offset for the two sub-game approximators.
            v_plus_empty: v⁺ⱼ(∅) = v({j}) − v(∅).
            v_plus_full: v⁺ⱼ(N\\{j}) = v(N) − v(∅). If ``None``, defaults to 0.0
                (only consumed by PolySHAP/OddSHAP).
            v_minus_full: v⁻ⱼ(N\\{j}) = v(N\\{j}) − v(∅). Same convention.

        Returns:
            Tuple ``(iv_plus, iv_minus)`` of (n-1)-player ``InteractionValues``.
        """
        n_eff = self.n - 1
        empty_row = np.zeros((1, n_eff), dtype=coalitions_matrix.dtype)
        full_row = np.ones((1, n_eff), dtype=coalitions_matrix.dtype)
        v_plus_full = 0.0 if v_plus_full is None else float(v_plus_full)
        v_minus_full = 0.0 if v_minus_full is None else float(v_minus_full)

        approx_plus = self.estimator.make_base_approximator(n_eff, seed_offset=seed_offset * 2)
        approx_minus = self.estimator.make_base_approximator(
            n_eff, seed_offset=seed_offset * 2 + 1
        )

        # Prepended [empty, full] anchors carry zero sampling-adjustment weight so they
        # enter no downstream estimate (regression, MonteCarlo sum, ProxySHAP residual);
        # PolySHAP/OddSHAP read game_values[0]/[1] directly and ignore those rows' weights.
        # Otherwise the full anchor would double-count the real sub-full row of the sample.
        anchor_weights = np.zeros(2, dtype=float)

        # v⁺ⱼ: rows where j == 1, prepend [empty, full] anchor rows.
        mask_plus = coalitions_matrix[1:, j] == 1
        real_coal_plus = np.delete(coalitions_matrix[1:][mask_plus], j, axis=1)
        coal_with_j = np.vstack([empty_row, full_row, real_coal_plus])
        val_with_j = np.hstack(
            [np.array([v_plus_empty, v_plus_full]), game_values[1:][mask_plus]]
        )
        sw_with_j = np.hstack(
            [anchor_weights, sampling_adjustment_weights[1:][mask_plus]]
        )

        # v⁻ⱼ: rows where j == 0, prepend [empty, full] anchor rows.
        mask_minus = coalitions_matrix[1:, j] == 0
        real_coal_minus = np.delete(coalitions_matrix[1:][mask_minus], j, axis=1)
        coal_no_j = np.vstack([empty_row, full_row, real_coal_minus])
        val_no_j = np.hstack(
            [np.array([0.0, v_minus_full]), game_values[1:][mask_minus]]
        )
        sw_no_j = np.hstack(
            [anchor_weights, sampling_adjustment_weights[1:][mask_minus]]
        )

        # MonteCarlo bases (and ProxySHAP with a MonteCarlo residual adjustment) need
        # MonteCarlo sampling-adjustment weights for the reduced batch. Build them in
        # log-space: the linear magnitude ~binom(n_eff, s) overflows past n_eff ~ 1030.
        mc_basis_plus = mc_log_weight_basis(approx_plus)
        mc_basis_minus = mc_log_weight_basis(approx_minus)
        if mc_basis_plus is not None or mc_basis_minus is not None:
            all_counts = self.estimator._sampler.coalitions_counter
            # Anchors get counter 0 so they do not enter the MC sum (see anchor_weights);
            # game_values[0] still holds the sub-empty value MC uses for centering.
            cnt_with_j = np.hstack(
                [np.array([0.0, 0.0]), all_counts[1:][mask_plus].astype(float)]
            )
            cnt_no_j = np.hstack(
                [np.array([0.0, 0.0]), all_counts[1:][mask_minus].astype(float)]
            )
            singleton_interactions = [(k,) for k in range(n_eff)]
        if mc_basis_plus is not None:
            sw_with_j = build_mc_log_sampling_adjustment_weights(
                coal_with_j,
                cnt_with_j,
                singleton_interactions,
                stratify_coalition_size=bool(mc_basis_plus.stratify_coalition_size),
                stratify_intersection=bool(mc_basis_plus.stratify_intersection),
            )
        if mc_basis_minus is not None:
            sw_no_j = build_mc_log_sampling_adjustment_weights(
                coal_no_j,
                cnt_no_j,
                singleton_interactions,
                stratify_coalition_size=bool(mc_basis_minus.stratify_coalition_size),
                stratify_intersection=bool(mc_basis_minus.stratify_intersection),
            )

        # Log-space weights for bases that accept them (regression / OddSHAP); see
        # accepts_log_sampling_weights. Anchors carry weight 0 -> -inf in log-space.
        log_saw = self._log_saw
        log_sw_with_j = log_sw_no_j = None
        if log_saw is not None:
            neg_inf_anchors = np.full(2, -np.inf)
            log_sw_with_j = np.hstack([neg_inf_anchors, log_saw[1:][mask_plus]])
            log_sw_no_j = np.hstack([neg_inf_anchors, log_saw[1:][mask_minus]])

        self.estimator.guard_regression_subgame(coal_with_j)
        self.estimator.guard_regression_subgame(coal_no_j)
        if mc_basis_plus is not None:
            iv_plus = approx_plus.approximate_given(
                coal_with_j, val_with_j, sw_with_j, sampling_weights_are_log=True
            )
        elif log_sw_with_j is not None and accepts_log_sampling_weights(approx_plus):
            iv_plus = approx_plus.approximate_given(
                coal_with_j, val_with_j, log_sw_with_j, sampling_weights_are_log=True
            )
        else:
            iv_plus = approx_plus.approximate_given(coal_with_j, val_with_j, sw_with_j)
        if mc_basis_minus is not None:
            iv_minus = approx_minus.approximate_given(
                coal_no_j, val_no_j, sw_no_j, sampling_weights_are_log=True
            )
        elif log_sw_no_j is not None and accepts_log_sampling_weights(approx_minus):
            iv_minus = approx_minus.approximate_given(
                coal_no_j, val_no_j, log_sw_no_j, sampling_weights_are_log=True
            )
        else:
            iv_minus = approx_minus.approximate_given(coal_no_j, val_no_j, sw_no_j)
        return iv_plus, iv_minus

    def _run_fixed_configuration(
        self,
        forced_values: dict[int, int],
        coalitions_matrix: np.ndarray,
        game_values: np.ndarray,
        sampling_adjustment_weights: np.ndarray,
        seed_offset: int,
        empty_value: float,
        full_value: float | None = None,
    ) -> InteractionValues:
        """Run the base approximator on one reduced game with fixed players (given path).

        Args:
            forced_values: ``{player: 0|1}`` for every forced player of the configuration.
            coalitions_matrix: Pre-sampled coalition matrix ``(budget, n)``; row 0 is the
                empty coalition.
            game_values: Shifted game values ``(budget,)``.
            sampling_adjustment_weights: Sampling weights ``(budget,)``.
            seed_offset: Seed offset for the sub-game approximator.
            empty_value: Shifted value of the reduced game's empty coalition.
            full_value: Shifted value of the reduced game's grand coalition; ``None``
                means 0.0.

        Returns:
            ``InteractionValues`` of the reduced game over the non-forced players.
        """
        removed_players = sorted(forced_values.keys())
        n_eff = self.n - len(removed_players)
        empty_row = np.zeros((1, n_eff), dtype=coalitions_matrix.dtype)
        full_row = np.ones((1, n_eff), dtype=coalitions_matrix.dtype)
        full_value = 0.0 if full_value is None else float(full_value)

        approx = self.estimator.make_base_approximator(n_eff, seed_offset=seed_offset)

        mask = np.ones(coalitions_matrix.shape[0] - 1, dtype=bool)
        for p, val in forced_values.items():
            mask &= coalitions_matrix[1:, p] == val

        # Zero-weight anchors, as in _run_shifted_pair.
        anchor_weights = np.zeros(2, dtype=float)
        real_coal = np.delete(coalitions_matrix[1:][mask], removed_players, axis=1)
        coalitions_reduced = np.vstack([empty_row, full_row, real_coal])
        values_reduced = np.hstack(
            [np.array([empty_value, full_value]), game_values[1:][mask]]
        )
        weights_reduced = np.hstack(
            [anchor_weights, sampling_adjustment_weights[1:][mask]]
        )

        mc_basis = mc_log_weight_basis(approx)
        if mc_basis is not None:
            all_counts = self.estimator._sampler.coalitions_counter
            # Zero counters for the anchors, as in _run_shifted_pair.
            counts_reduced = np.hstack(
                [np.array([0.0, 0.0]), all_counts[1:][mask].astype(float)]
            )
            singleton_interactions = [(k,) for k in range(n_eff)]
            weights_reduced = build_mc_log_sampling_adjustment_weights(
                coalitions_reduced,
                counts_reduced,
                singleton_interactions,
                stratify_coalition_size=bool(mc_basis.stratify_coalition_size),
                stratify_intersection=bool(mc_basis.stratify_intersection),
            )

        self.estimator.guard_regression_subgame(coalitions_reduced)
        if mc_basis is not None:
            return approx.approximate_given(
                coalitions_reduced, values_reduced, weights_reduced, sampling_weights_are_log=True
            )
        # Bases that accept log weights get them (see accepts_log_sampling_weights).
        log_saw = self._log_saw
        if log_saw is not None and accepts_log_sampling_weights(approx):
            log_weights_reduced = np.hstack(
                [np.full(2, -np.inf), log_saw[1:][mask]]
            )
            return approx.approximate_given(
                coalitions_reduced,
                values_reduced,
                log_weights_reduced,
                sampling_weights_are_log=True,
            )
        return approx.approximate_given(
            coalitions_reduced, values_reduced, weights_reduced
        )

    def pairwise_phi(
        self,
        pivots: list[int],
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[float, dict[int, dict[int, float]], float]:
        """Pairwise φ estimates via the shared-sample given path.

        Args:
            pivots: The forced players ``j`` to run a sub-game pair for.
            budget: Size of the shared coalition sample.
            game: The cooperative game callable.

        Returns:
            Tuple ``(baseline, phi, n_evals)`` with ``phi[j][i] ≈ φᵢ,ⱼ`` for every
            ``i != j`` and each pivot ``j`` in ``pivots``.
        """
        n = self.n
        coalitions_matrix, game_values, baseline_value, saw = self.sample_and_shift(
            budget, game
        )
        singleton_matrix = np.zeros((len(pivots), n), dtype=coalitions_matrix.dtype)
        for idx, j in enumerate(pivots):
            singleton_matrix[idx, j] = 1
        singleton_vals = game(singleton_matrix) - baseline_value
        singleton_values = {j: float(singleton_vals[idx]) for idx, j in enumerate(pivots)}
        grand_row = np.ones((1, n), dtype=coalitions_matrix.dtype)
        v_full = float(game(grand_row)[0]) - baseline_value
        loo_matrix = np.ones((len(pivots), n), dtype=coalitions_matrix.dtype)
        for idx, j in enumerate(pivots):
            loo_matrix[idx, j] = 0
        loo_vals = game(loo_matrix) - baseline_value
        loo_dict = {j: float(loo_vals[idx]) for idx, j in enumerate(pivots)}

        phi: dict[int, dict[int, float]] = {}
        for gi, j in enumerate(pivots):
            iv_plus, iv_minus = self._run_shifted_pair(
                j,
                coalitions_matrix,
                game_values,
                saw,
                seed_offset=gi,
                v_plus_empty=singleton_values[j],
                v_plus_full=v_full,
                v_minus_full=loo_dict[j],
            )
            row: dict[int, float] = {}
            for i in range(n):
                if i == j:
                    continue
                eff_i = eff_idx(i, j)
                row[i] = float(iv_plus[(eff_i,)] - iv_minus[(eff_i,)])
            phi[j] = row
        total_evals = float(budget + len(pivots) + 1 + len(pivots))
        return baseline_value, phi, total_evals

    def _interaction_general(
        self,
        interaction: tuple[int, ...],
        game: Callable[[np.ndarray], np.ndarray],
        coalitions_matrix: np.ndarray,
        game_values: np.ndarray,
        sampling_adjustment_weights: np.ndarray,
        baseline_value: float,
        empty_cache: dict[tuple[int, ...], float],
        seed_base: int,
    ) -> float:
        """Estimate one arbitrary-order interaction via the decomposition (given path).

        Args:
            interaction: The target, with the read-out player ``V`` first.
            game: The cooperative game callable (queried for the anchor values).
            coalitions_matrix: Pre-sampled coalition matrix ``(budget, n)``.
            game_values: Shifted game values ``(budget,)``.
            sampling_adjustment_weights: Sampling weights ``(budget,)``.
            baseline_value: ``v(∅)``.
            empty_cache: Shifted values of the coalitions that contain only forced
                players, keyed by coalition and shared across targets; updated in place.
            seed_base: Base seed offset for the sub-game approximators.

        Returns:
            The estimated interaction value.
        """
        v_player = interaction[0]  # the Shapley-value (read-out) player V
        forced = [p for p in interaction if p != v_player]  # P_U
        removed_players = sorted(forced)
        eff_v = eff_idx_given_removed(v_player, removed_players)

        value = 0.0
        for term_idx, plus_tuple in enumerate(all_subsets(forced)):
            plus_set = set(plus_tuple)
            forced_values = {p: (1 if p in plus_set else 0) for p in forced}
            plus_key = tuple(sorted(plus_tuple))
            if plus_key in empty_cache:
                empty_value = empty_cache[plus_key]
            else:
                coalition = np.zeros((1, self.n), dtype=coalitions_matrix.dtype)
                for p in plus_tuple:
                    coalition[0, p] = 1
                empty_value = float(game(coalition)[0]) - baseline_value
                empty_cache[plus_key] = empty_value

            full_coal = np.ones((1, self.n), dtype=coalitions_matrix.dtype)
            for p in forced:
                full_coal[0, p] = forced_values[p]
            full_value = float(game(full_coal)[0]) - baseline_value

            iv = self._run_fixed_configuration(
                forced_values,
                coalitions_matrix,
                game_values,
                sampling_adjustment_weights,
                seed_offset=seed_base + term_idx,
                empty_value=empty_value,
                full_value=full_value,
            )
            sign = -1.0 if ((len(interaction) - len(plus_tuple) - 1) % 2) else 1.0
            value += sign * float(iv[(eff_v,)])
        return value

    def general_phi(
        self,
        targets: list[tuple[tuple[int, ...], tuple[int, ...]]],
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[float, dict[tuple[int, ...], float], float]:
        """Targets of any order from the one shared sample."""
        coalitions_matrix, game_values, baseline_value, sampling_adjustment_weights = (
            self.sample_and_shift(budget, game)
        )
        empty_cache: dict[tuple[int, ...], float] = {(): 0.0}
        values: dict[tuple[int, ...], float] = {}
        seed_cursor = 0
        for target, oriented_target in targets:
            values[target] = self._interaction_general(
                oriented_target,
                game,
                coalitions_matrix,
                game_values,
                sampling_adjustment_weights,
                baseline_value,
                empty_cache,
                seed_base=seed_cursor,
            )
            seed_cursor += 2 ** (len(target) - 1)
        evaluations = float(budget + max(0, len(empty_cache) - 1))
        return baseline_value, values, evaluations

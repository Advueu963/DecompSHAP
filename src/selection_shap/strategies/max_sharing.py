"""The ``max_sharing`` strategy: sample the free players once, enumerate the forced ones."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np

from ..pivots import v_assignment_max_independent
from ..sampling_weights import (
    accepts_log_sampling_weights,
    build_mc_log_sampling_adjustment_weights,
    mc_log_weight_basis,
)
from ..subgames import all_subsets, cached_evaluator
from .base import Estimate, SamplingStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["MaxSharingStrategy"]


class MaxSharingStrategy(SamplingStrategy):
    """One paired sample over the never-forced players, all settings of the forced ones.

    The read-out player of every target is chosen so that the union ``P`` of forced
    players is as small as possible. One paired sample of the remaining players is then
    combined with all ``2^|P|`` settings of ``P``, which gives every sub-game the same
    coalitions and treats the forced dimension exactly. The cost grows with ``2^|P|``,
    so the strategy suits targets that force few players.
    """

    name = "max_sharing"

    def estimate(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> Estimate:
        """Estimate all targets from one factored sample."""
        targets = self.estimator.target_list()
        baseline_value, values, evaluations = self.run_factored(targets, budget, game)
        return Estimate(baseline_value, values, evaluations)

    def _subgame_phi(
        self,
        forced: list[int],
        config: dict[int, int],
        v_player: int,
        free_sorted: list[int],
        p_minus_c: list[int],
        t_free: np.ndarray,
        w_free: np.ndarray,
        ev: Callable[[np.ndarray], np.ndarray],
        baseline: float,
        seed_offset: int,
        log_w_free: np.ndarray | None = None,
    ) -> float:
        """Shapley value of the V-player in the reduced game ``v_{P_U=config}`` over ``M = N\\P_U``.

        The reduced game fixes this target's forced players ``P_U = forced`` to ``config``.
        Its coalition matrix over ``M`` is the (shared) paired free sample ``t_free``
        crossed with the full enumeration of ``p_minus_c`` (= ``P \\ P_U``, the other
        targets' forced players, free here). Values come from the shared cache ``ev``.

        Args:
            forced: This target's forced players ``P_U`` (sorted).
            config: ``{player: 0|1}`` over ``forced``.
            v_player: The target's read-out player ``V_U``.
            free_sorted: The sampled players ``N \\ P`` (sorted).
            p_minus_c: The enumerated players ``P \\ P_U`` (sorted).
            t_free: Shared paired sample over ``free_sorted``; rows 0/1 are empty/full.
            w_free: Sampling-adjustment weights of ``t_free``.
            ev: Shared cached evaluator from :func:`cached_evaluator`.
            baseline: ``v(∅)``.
            seed_offset: Seed offset for the sub-game approximator.
            log_w_free: Optional log-space counterpart of ``w_free``, passed to bases that
                accept log weights (see :func:`accepts_log_sampling_weights`).

        Returns:
            The Shapley value of ``v_player`` in the reduced game.
        """
        n = self.n
        m_sorted = [p for p in range(n) if p not in set(forced)]
        n_eff = len(m_sorted)
        eff_v = m_sorted.index(v_player)

        n_pc = len(p_minus_c)
        if n_pc == 0:
            pc_patterns = np.zeros((1, 0), dtype=np.uint8)
        else:
            pc_patterns = np.array(
                list(itertools.product((0, 1), repeat=n_pc)), dtype=np.uint8
            )
        n_pc_pat = pc_patterns.shape[0]
        m = t_free.shape[0]

        # Original-game coalition matrix (rows = free sample ⊗ (P\P_U) enumeration).
        original = np.zeros((m * n_pc_pat, n), dtype=np.uint8)
        free_block = np.repeat(t_free, n_pc_pat, axis=0)  # (m*n_pc_pat, |free|)
        original[:, free_sorted] = free_block
        if n_pc:
            pc_block = np.tile(pc_patterns, (m, 1))  # (m*n_pc_pat, n_pc)
            original[:, p_minus_c] = pc_block
        for p, val in config.items():
            original[:, p] = val

        values = ev(original) - baseline
        m_matrix = original[:, m_sorted]
        weights = np.repeat(np.asarray(w_free, dtype=float), n_pc_pat)
        # np.repeat and the reorder below commute with log, so these are exactly the logs of
        # ``weights``.
        log_weights = (
            None
            if log_w_free is None
            else np.repeat(np.asarray(log_w_free, dtype=float), n_pc_pat)
        )

        # Reorder so M-empty -> row 0 and M-grand -> row 1 (anchor contract; keeps real
        # weights so KernelSHAP's big-M edges enforce efficiency).
        sizes = m_matrix.sum(axis=1)
        empty_idx = int(np.flatnonzero(sizes == 0)[0])
        grand_idx = int(np.flatnonzero(sizes == n_eff)[0])
        rest = [r for r in range(m_matrix.shape[0]) if r not in (empty_idx, grand_idx)]
        order = [empty_idx, grand_idx, *rest]
        m_matrix = m_matrix[order]
        values = values[order]
        weights = weights[order]
        if log_weights is not None:
            log_weights = log_weights[order]

        approx = self.estimator.make_base_approximator(n_eff, seed_offset=seed_offset)
        mc_basis = mc_log_weight_basis(approx)
        if mc_basis is not None:
            # Uniform counts for the enumerated/structured sample (deterministic P\P_U).
            counts = np.ones(m_matrix.shape[0], dtype=float)
            weights = build_mc_log_sampling_adjustment_weights(
                m_matrix,
                counts,
                [(k,) for k in range(n_eff)],
                stratify_coalition_size=bool(mc_basis.stratify_coalition_size),
                stratify_intersection=bool(mc_basis.stratify_intersection),
            )
        self.estimator.guard_regression_subgame(m_matrix)
        if mc_basis is not None:
            iv = approx.approximate_given(
                m_matrix, values, weights, sampling_weights_are_log=True
            )
        elif log_weights is not None and accepts_log_sampling_weights(approx):
            iv = approx.approximate_given(
                m_matrix, values, log_weights, sampling_weights_are_log=True
            )
        else:
            iv = approx.approximate_given(m_matrix, values, weights)
        return float(iv[(eff_v,)])

    def run_factored(
        self,
        targets: list[tuple[int, ...]],
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[float, dict[tuple[int, ...], float], float]:
        """One shared paired sample over the free players ``N\\P``, enumerate ``P``.

        The ``V``-assignment minimises ``|P|`` (max-independent-set), so the enumerated
        ``P``-cube is as small as possible.

        Args:
            targets: The interactions to estimate.
            budget: Total budget; the free sample has about ``budget / 2^{|P|}`` rows.
            game: The cooperative game callable.

        Returns:
            Tuple ``(baseline, {target: value}, n_evals)``; ``n_evals`` counts distinct
            game evaluations.
        """
        n = self.n
        canonical = [tuple(sorted(t)) for t in targets]
        _, forced_union, v_per_target = v_assignment_max_independent(canonical)
        p_sorted = sorted(forced_union)
        # Sampled (free) players = N \ P = spectators F plus any Shapley-value player V
        # that is never forced.
        free_sorted = [p for p in range(n) if p not in forced_union]
        n_free = len(free_sorted)
        n_p = len(p_sorted)

        ev, cache = cached_evaluator(game)
        baseline = float(ev(np.zeros((1, n), dtype=np.uint8))[0])

        full_free = 2**n_free
        if budget >= 2**n:
            m_free = full_free  # full enumeration → exact (cache caps total at 2^n)
        else:
            # Total distinct evals ≈ m_free · 2^{|P|}; keep ≤ budget.
            m_free = min(full_free, max(2, budget // (2**n_p)))

        sampler = self.estimator.make_base_approximator(n_free, seed_offset=0)._sampler
        sampler.sample(m_free)
        t_free = sampler.coalitions_matrix.astype(np.uint8)
        w_free = np.asarray(sampler.sampling_adjustment_weights, dtype=float)
        # Log-space counterpart of ``w_free`` (see accepts_log_sampling_weights).
        log_w_free = np.asarray(sampler.log_sampling_adjustment_weights, dtype=float)
        # Free-empty → row 0, free-grand → row 1 (so the crossed M-empty/M-grand land first).
        fs = t_free.sum(axis=1)
        fe = int(np.flatnonzero(fs == 0)[0])
        fg = int(np.flatnonzero(fs == n_free)[0])
        f_rest = [r for r in range(t_free.shape[0]) if r not in (fe, fg)]
        t_free = t_free[[fe, fg, *f_rest]]
        w_free = w_free[[fe, fg, *f_rest]]
        log_w_free = log_w_free[[fe, fg, *f_rest]]

        values: dict[tuple[int, ...], float] = {}
        seed_cursor = 0
        for U in canonical:
            v_player = v_per_target[U]
            forced = sorted(set(U) - {v_player})  # this target's forced set P_U
            p_minus_c = [p for p in p_sorted if p not in set(forced)]  # P \ P_U
            value = 0.0
            for plus_tuple in all_subsets(forced):
                plus_set = set(plus_tuple)
                config = {p: (1 if p in plus_set else 0) for p in forced}
                sign = -1.0 if ((len(U) - len(plus_tuple) - 1) % 2) else 1.0
                value += sign * self._subgame_phi(
                    forced,
                    config,
                    v_player,
                    free_sorted,
                    p_minus_c,
                    t_free,
                    w_free,
                    ev,
                    baseline,
                    seed_offset=seed_cursor,
                    log_w_free=log_w_free,
                )
                seed_cursor += 1
            values[U] = value
        return baseline, values, float(len(cache))

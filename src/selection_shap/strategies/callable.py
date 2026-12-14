"""The ``callable`` strategy: every sub-game is sampled by its base approximator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..subgames import all_subsets, eff_idx, eff_idx_given_removed
from .pivot import PivotStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

    from shapiq.interaction_values import InteractionValues

__all__ = ["CallableStrategy"]


class CallableStrategy(PivotStrategy):
    """Independent sampling per sub-game, for adaptive base approximators.

    Each sub-game is handed to the base approximator as a callable wrapper game together
    with an equal share of the budget, and the approximator draws its own coalitions.
    This is the only strategy for approximators that choose their coalitions adaptively
    and therefore cannot consume a given batch (``approximate_given``), such as ShaplEIG.
    No evaluations are shared between sub-games.
    """

    name = "callable"

    def _run_shifted_pair(
        self,
        j: int,
        budget_per_call: int,
        game: Callable[[np.ndarray], np.ndarray],
        seed_offset: int,
    ) -> tuple[InteractionValues, InteractionValues]:
        """Run base approximator on v⁺ⱼ and v⁻ⱼ via wrapper callables.

        Constructs ``v⁺ⱼ(S) = v(S ∪ {j})`` and ``v⁻ⱼ(S) = v(S ∖ {j})`` as
        (n-1)-player callables by inserting a constant column j (value 1 or 0)
        into every coalition matrix queried by the approximator.  Each sub-game call
        is independent (no sample sharing).

        The empty-coalition values are handled naturally: ``v⁺ⱼ(∅) = game(eⱼ) = v({j})``
        and ``v⁻ⱼ(∅) = game(0) = v(∅)``.

        Args:
            j: Pivot player index.
            budget_per_call: Budget allocated to each sub-game approximator call.
            game: Original n-player game callable.
            seed_offset: Seed offset for the two sub-game approximators.

        Returns:
            Tuple ``(iv_plus, iv_minus)`` of (n-1)-player ``InteractionValues``.
        """
        n_eff = self.n - 1

        def v_plus_j(c: np.ndarray) -> np.ndarray:
            return game(np.insert(c, j, 1, axis=1))

        def v_minus_j(c: np.ndarray) -> np.ndarray:
            return game(np.insert(c, j, 0, axis=1))

        approx_plus = self.estimator.make_base_approximator(n_eff, seed_offset=seed_offset * 2)
        approx_minus = self.estimator.make_base_approximator(
            n_eff, seed_offset=seed_offset * 2 + 1
        )

        iv_plus = approx_plus.approximate(budget_per_call, v_plus_j)
        iv_minus = approx_minus.approximate(budget_per_call, v_minus_j)
        return iv_plus, iv_minus

    def _run_fixed_configuration(
        self,
        forced_values: dict[int, int],
        budget_per_call: int,
        game: Callable[[np.ndarray], np.ndarray],
        seed_offset: int,
    ) -> InteractionValues:
        """Run the base approximator on one reduced game with fixed players (callable path).

        Args:
            forced_values: ``{player: 0|1}`` for every forced player of the configuration.
            budget_per_call: Budget of the sub-game ``approximate`` call.
            game: Original n-player game callable.
            seed_offset: Seed offset for the sub-game approximator.

        Returns:
            ``InteractionValues`` of the reduced game over the non-forced players.
        """
        removed_players = sorted(forced_values.keys())
        removed_set = set(removed_players)
        free_players = [p for p in range(self.n) if p not in removed_set]
        n_eff = len(free_players)

        def configured_game(c: np.ndarray) -> np.ndarray:
            full = np.zeros((c.shape[0], self.n), dtype=c.dtype)
            full[:, free_players] = c
            for p, val in forced_values.items():
                full[:, p] = val
            return game(full)

        approx = self.estimator.make_base_approximator(n_eff, seed_offset=seed_offset)
        return approx.approximate(budget_per_call, configured_game)

    def pairwise_phi(
        self,
        pivots: list[int],
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[float, dict[int, dict[int, float]], float]:
        """Pairwise φ estimates via the callable path (independent sub-game sampling).

        For each pivot ``j`` the two ``(n-1)``-player wrapper games ``v⁺ⱼ`` and
        ``v⁻ⱼ`` are approximated *independently* by the base approximator, which
        samples its own coalitions (no shared sample). The total budget is split
        evenly across the ``2·len(pivots)`` sub-game calls. This is the route for
        adaptive bases such as :class:`SelectionShaplEIG`.

        Args:
            pivots: The forced players ``j`` to run a sub-game pair for.
            budget: Total budget, split evenly across the sub-game calls.
            game: The cooperative game callable.

        Returns:
            Tuple ``(baseline, phi, n_evals)`` with ``phi[j][i] ≈ φᵢ,ⱼ`` for every
            ``i != j`` and each pivot ``j`` in ``pivots``.

        Raises:
            DegenerateSubgameError: If the per-call budget is below the base's minimum.
        """
        n = self.n
        n_eff = n - 1
        n_groups = max(1, len(pivots))
        baseline_value = float(game(np.zeros((1, n), dtype=np.uint8))[0])
        if budget >= 2**n:
            # Full enumeration available: give each sub-game its full coalition
            # space (2^{n-1}); adaptive bases consume only what they need.
            budget_per_call = 2**n_eff
        else:
            # Two sub-game calls (plus/minus) per pivot.
            budget_per_call = max(2, budget // (2 * n_groups))
        self.estimator.guard_callable_subgame(n_eff, budget_per_call)

        phi: dict[int, dict[int, float]] = {}
        for gi, j in enumerate(pivots):
            iv_plus, iv_minus = self._run_shifted_pair(
                j, budget_per_call, game, seed_offset=gi
            )
            row: dict[int, float] = {}
            for i in range(n):
                if i == j:
                    continue
                eff_i = eff_idx(i, j)
                row[i] = float(iv_plus[(eff_i,)] - iv_minus[(eff_i,)])
            phi[j] = row
        # One baseline evaluation plus budget_per_call evaluations per sub-game call.
        total_evals = float(1 + 2 * n_groups * budget_per_call)
        return baseline_value, phi, total_evals

    def _interaction_general(
        self,
        interaction: tuple[int, ...],
        budget_per_call: int,
        game: Callable[[np.ndarray], np.ndarray],
        seed_base: int,
    ) -> float:
        """Estimate one arbitrary-order interaction via the decomposition (callable path).

        Args:
            interaction: The target, with the read-out player ``V`` first.
            budget_per_call: Budget of each sub-game ``approximate`` call.
            game: The cooperative game callable.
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
            iv = self._run_fixed_configuration(
                forced_values,
                budget_per_call,
                game,
                seed_offset=seed_base + term_idx,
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
        """Targets of any order, with an equal budget share per sub-game."""
        baseline_value = float(game(np.zeros((1, self.n), dtype=np.uint8))[0])
        total_configs = sum(2 ** (len(target) - 1) for target, _ in targets)
        values: dict[tuple[int, ...], float] = {}
        evaluations = 1.0
        seed_cursor = 0
        for target, oriented_target in targets:
            n_configs = 2 ** (len(target) - 1)
            n_eff = self.n - (len(target) - 1)
            if budget >= 2**self.n:
                budget_per_call = 2**n_eff
            else:
                budget_per_call = max(2, budget // max(1, total_configs))
            self.estimator.guard_callable_subgame(n_eff, budget_per_call)
            values[target] = self._interaction_general(
                oriented_target, budget_per_call, game, seed_base=seed_cursor
            )
            evaluations += n_configs * budget_per_call
            seed_cursor += n_configs + 1
        return baseline_value, values, float(evaluations)

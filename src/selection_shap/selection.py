"""The generic Selection (Decomp) estimator.

An interaction is decomposed into Shapley (or Banzhaf) values of reduced games. The pairwise
base case is ``φᵢ,ⱼ = φᵢ(v⁺ⱼ) - φᵢ(v⁻ⱼ)``: player ``i``'s value in the two games where ``j``
is forced in / out. Higher orders recurse with more forced players, so an order-``k`` target
needs ``2^{k-1}`` reduced games. Any Shapley-value approximator can solve the reduced games.

Glossary (used throughout the package):

- ``T`` — the target interactions to estimate.
- ``C`` — the constraints (forced configurations) the decomposition produces per target.
- ``V`` — the *Shapley-value* players: per target, the one player whose Shapley value is
  read in the reduced sub-games (the read-out). Sampled (free).
- ``P`` — the *pivot / forced* players: the rest of each target, forced in/out across the
  constraints. ``P_U = U \\ {V_U}`` for target ``U``; ``P = ⋃_U P_U`` is the forced union.
  These are *enumerated* (their values are needed at multiple settings).
- ``F`` — the spectators ``N \\ T``: players in no target. Always sampled (free).

The forced players ``P`` are enumerated; ``V`` and ``F`` are sampled. The sampling
strategies (:mod:`selection_shap.strategies`: global, per_target, max_sharing, clustered)
differ only in *which* players are pooled/shared when sampling vs. enumerated; they are all
approximator-agnostic.

Note: in the pairwise global/per_target strategies the single forced player is the variable
``j`` and is called the *pivot* — a member of ``P``. The read-out player there is the other
index ``i`` (a member of ``V``).

Layout of the package:

- :class:`SelectionSHAPIQ` (this module) holds the targets and the base approximator and
  assembles the result,
- :mod:`selection_shap.strategies` holds one class per sampling strategy,
- :mod:`selection_shap.pivots` decides which players of a target are forced,
- :mod:`selection_shap.estimators` holds the named estimators with a fixed base
  approximator (KernelSHAP, LeverageSHAP, SVARM, ...).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from shapiq.approximator.base import Approximator
from shapiq.approximator.regression.base import Regression
from shapiq.approximator.regression.kernelshap import KernelSHAP
from shapiq.interaction_values import InteractionValues

from .exceptions import DegenerateSubgameError
from .pivots import PIVOT_SELECTIONS
from .strategies import STRATEGIES, CallableStrategy, SamplingStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

    from shapiq.game import Game

__all__ = ["SelectionSHAPIQ"]


# The decomposition yields the interaction index of whichever value the base estimator
# computes: Shapley value ("SV") -> SII, Banzhaf value ("BV") -> BII.
_INTERACTION_TO_VALUE_INDEX: dict[str, str] = {"SII": "SV", "BII": "BV"}


def _base_value_index(index: str) -> str:
    """Return the base value-index (``"SV"``/``"BV"``) for an interaction index.

    Args:
        index: The target interaction index, ``"SII"`` or ``"BII"``.

    Returns:
        ``"SV"`` for ``"SII"``, ``"BV"`` for ``"BII"``.

    Raises:
        ValueError: If ``index`` is not a Selection-supported interaction index.
    """
    try:
        return _INTERACTION_TO_VALUE_INDEX[index]
    except KeyError:
        raise ValueError(
            f"Selection variants support index {sorted(_INTERACTION_TO_VALUE_INDEX)}, "
            f"got {index!r}."
        ) from None


class SelectionSHAPIQ(Approximator):
    """Interaction estimator via the Selection decomposition φᵢ,ⱼ = φᵢ(v⁺ⱼ) - φᵢ(v⁻ⱼ).

    This is the generic base class. Any SV approximator can serve as the base estimator
    applied to the two (n-1)-player sub-games v⁺ⱼ and v⁻ⱼ, where:

        v⁺ⱼ(S) = v(S ∪ {j})  — game with player j always included
        v⁻ⱼ(S) = v(S ∖ {j})  — game with player j always excluded

    Targets of order ``k > 2`` force ``k - 1`` players and combine ``2^{k-1}`` sub-games.

    The estimator holds the targets and the base approximator. How the sub-games obtain
    their coalitions is delegated to a sampling strategy
    (:class:`~selection_shap.strategies.SamplingStrategy`), which :meth:`approximate`
    calls. With the default ``"global"`` strategy, a single coalition sample of size
    *budget* is drawn from the n-player game, split per forced configuration (e.g. into the
    j=1 and j=0 rows of pivot j) and passed to the base approximator via
    ``approximate_given``. See ``sampling_strategy`` for the alternatives.

    Subclasses adapt the base approximator through :meth:`make_base_approximator` and, for
    adaptive approximators, :meth:`callable_min_budget`.

    Named subclasses fix the base approximator: :class:`SelectionKernelSHAP`,
    :class:`SelectionLeverageSHAP`, :class:`SelectionSVARM`, :class:`SelectionMonteCarlo`,
    :class:`SelectionProxySHAP`, :class:`SelectionPolySHAP`, :class:`SelectionOddSHAP`,
    :class:`SelectionShaplEIG`, :class:`SelectionCentralShaplEIG`.

    Attributes:
        valid_indices: ``"SII"`` (Shapley) and ``"BII"`` (cardinal Banzhaf) are
            supported; the index is set by the base value estimator (SV→SII, BV→BII).

    Example:
        >>> import numpy as np
        >>> from selection_shap import SelectionSHAPIQ
        >>> from shapiq.approximator import SVARMIQ
        >>> est = SelectionSHAPIQ(n=5, base_approximator_cls=SVARMIQ,
        ...                       base_approximator_kwargs={"max_order": 1, "index": "SV"})
        >>> iv = est.approximate(200, lambda c: c.sum(axis=1).astype(float))
    """

    valid_indices: tuple[str, ...] = ("SII", "BII")

    def __init__(
        self,
        n: int,
        *,
        base_approximator_cls: type[Approximator] = KernelSHAP,
        base_approximator_kwargs: dict | None = None,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        sampling_strategy: str | SamplingStrategy | type[SamplingStrategy] | None = None,
        pivot_selection: str = "greedy",
        paired_subgames: bool = False,
        base_uses_callable: bool = False,
        uniform_sampling: bool = True,
        index: str = "SII",
        random_state: int | None = None,
    ) -> None:
        """Initialize SelectionSHAPIQ.

        Args:
            n: Number of players.
            base_approximator_cls: Approximator class to use for sub-game estimation.
                Must accept at least ``n`` and ``random_state`` as keyword arguments.
                Defaults to :class:`~shapiq.approximator.regression.kernelshap.KernelSHAP`.
            base_approximator_kwargs: Additional keyword arguments forwarded to the base
                approximator constructor (e.g. ``pairing_trick``, ``index``, ``max_order``).
                ``n`` and ``random_state`` are always injected automatically.
            target_interaction: Controls the estimation mode:

                - ``None`` (default): **full mode** — estimate all n(n-1)/2 pairs.
                - a tuple of players, e.g. ``(i, j)``: **targeted mode** — estimate only
                  this interaction (any order >= 2).
                - a list of tuples: **set mode** — estimate only these interactions
                  (orders may be mixed), sharing sub-games across targets.
            sampling_strategy: Which coalition-sampling strategy to use (all are
                approximator-agnostic). See the module glossary for the player notation
                (T, C, V, P, F). One of:

                - ``"global"``: one shared n-player sample, split/stripped per
                  sub-game. Maximal evaluation sharing, but destroys within-sub-game
                  pairing.
                - ``"per_target"``: a fresh *paired* sample on each reduced game
                  ``M = N \\ P_U`` (one target's forced set ``P_U`` at a time). 100%
                  pairing, no cross-target sharing — budget is split across sub-games.
                - ``"max_sharing"``: one shared paired sample over the free players
                  ``N \\ P`` and full enumeration of the forced set ``P`` (with the
                  ``V``-assignment minimising ``|P|``). Restores cross-target sharing and
                  treats the forced dimension exactly; cost ``≈ B_spec · 2^{|P|}`` so only
                  viable for small ``|P|``.
                - ``"clustered"``: partition targets into player-disjoint clusters
                  (connected components) and run ``max_sharing`` within each. Balances
                  ``per_target`` and ``max_sharing``.
                - a :class:`~selection_shap.strategies.SamplingStrategy` subclass or
                  instance: a strategy of your own.

                Defaults to ``"global"`` (or ``"per_target"`` if ``paired_subgames=True``).
            pivot_selection: How a single pivot is assigned to each target in
                **set mode** (a list of target interactions). Only the ``"global"``
                and ``"per_target"`` strategies consult this; ``"max_sharing"`` /
                ``"clustered"`` use the independent-set ``V``-assignment instead, and
                full/single-target modes have no pivot choice. One of:

                - ``"greedy"`` (default): greedy drop-one set cover
                  (:func:`~selection_shap.pivots.pivot_assignment_set_cover`), which minimises the
                  number of
                  distinct pivots so the shared coalition sample and per-pivot sub-game
                  solves are reused across targets.
                - ``"random"``: pick each target's pivot uniformly at random from its
                  members (:func:`~selection_shap.pivots.pivot_assignment_random`),
                  ignoring sharing.
                  Reproducible via ``random_state`` (uses the estimator RNG).
            paired_subgames: Alias for ``sampling_strategy="per_target"``; ignored when
                ``sampling_strategy`` is given.
            base_uses_callable: If ``True``, run each sub-game through the
                **callable path** (:class:`~selection_shap.strategies.CallableStrategy`)
                — the base
                approximator is handed each reduced wrapper game (``v⁺ⱼ`` / ``v⁻ⱼ``) as a
                callable and a per-call budget, and it samples coalitions independently.
                This is required for *adaptive* approximators that choose their own
                coalitions and therefore cannot consume a fixed pre-sampled batch via
                ``approximate_given`` (e.g. :class:`SelectionShaplEIG`). The budget is
                split evenly across the sub-game calls and no coalition sample is shared
                across pivots. Defaults to ``False`` (the shared-sample given path).
            uniform_sampling: If ``True`` (default), each sub-game's base approximator
                samples coalitions under uniform per-size weights ``np.ones(n_eff + 1)``
                (leverage-style). Set ``False`` to keep the base approximator's own
                (Shapley-kernel) sampling weights, as :class:`SelectionKernelSHAP` does.
            index: The interaction index labelling the returned
                :class:`~shapiq.interaction_values.InteractionValues`: ``"SII"`` (default)
                or ``"BII"``. The decomposition produces whichever index its base value
                estimator computes (Shapley value → SII, Banzhaf value → BII), so this label
                must match the base approximator's configuration (the named variants wire
                this automatically). It does not change the computation.
            random_state: Seed for the random number generator. Defaults to ``None``.

        Raises:
            ValueError: If a target has fewer than two players, repeats a player or
                contains a player outside ``range(n)``, if the target list is empty, or
                if ``sampling_strategy`` / ``pivot_selection`` is not recognised or
                incompatible with ``base_uses_callable``.
        """
        if sampling_strategy is None:
            sampling_strategy = "per_target" if paired_subgames else "global"
        # An adaptive base approximator samples every sub-game itself, whichever of the
        # shared-sample strategies is named.
        self._base_uses_callable = base_uses_callable
        strategy = self._resolve_strategy(sampling_strategy)
        self.pivot_selection = pivot_selection
        self._index = index
        _pt = bool((base_approximator_kwargs or {}).get("pairing_trick", False))
        super().__init__(
            n,
            max_order=2,
            index=index,
            top_order=False,
            min_order=0,
            pairing_trick=_pt,
            random_state=random_state,
        )
        self._base_approximator_cls: type[Approximator] = base_approximator_cls
        self._base_approximator_kwargs: dict = dict(base_approximator_kwargs or {})
        self._uniform_sampling: bool = uniform_sampling

        if target_interaction is None:
            self._target_pair: tuple[int, int] | None = None
            self._target_interaction: tuple[int, ...] | None = None
            self._target_set: list[tuple[int, ...]] | None = None
        elif isinstance(target_interaction, list):
            if len(target_interaction) == 0:
                raise ValueError("target_interaction list must not be empty.")
            canonical: list[tuple[int, ...]] = []
            # Validate each target and canonicalise it to a sorted tuple.
            for target in target_interaction:
                if len(target) < 2:
                    raise ValueError(
                        f"target_interaction must have order >= 2, got {target}."
                    )
                if len(set(target)) != len(target):
                    raise ValueError(
                        f"target_interaction indices must be unique, got {target}."
                    )
                if any(ti not in range(n) for ti in target):
                    raise ValueError(
                        f"target_interaction indices must be in range({n}), got {target}"
                    )
                canonical.append(tuple(sorted(target)))
            self._target_set = set(canonical)
            self._target_pair = None
            self._target_interaction = None
        else:
            # Validate the single target and canonicalise it to a sorted tuple.
            if len(target_interaction) < 2:
                raise ValueError(
                    f"target_interaction must have order >= 2, got {target_interaction}."
                )
            if len(set(target_interaction)) != len(target_interaction):
                raise ValueError(
                    f"target_interaction indices must be unique, got {target_interaction}."
                )
            if any(ti not in range(n) for ti in target_interaction):
                raise ValueError(
                    f"target_interaction indices must be in range({n}), got {target_interaction}"
                )
            canonical_target = tuple(sorted(target_interaction))
            self._target_interaction = canonical_target
            if len(canonical_target) == 2:
                self._target_pair = (canonical_target[0], canonical_target[1])
            else:
                self._target_pair = None
            self._target_set = None

        self._strategy: SamplingStrategy = strategy.bind(self)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def _resolve_strategy(
        self,
        sampling_strategy: str | SamplingStrategy | type[SamplingStrategy],
    ) -> SamplingStrategy:
        """Turn a ``sampling_strategy`` argument into a strategy instance (not yet bound).

        Raises:
            ValueError: If the name is unknown, or names a strategy that an adaptive
                base approximator (``base_uses_callable``) cannot serve.
        """
        if isinstance(sampling_strategy, SamplingStrategy):
            return sampling_strategy
        if isinstance(sampling_strategy, type) and issubclass(sampling_strategy, SamplingStrategy):
            return sampling_strategy()
        if sampling_strategy not in STRATEGIES:
            raise ValueError(
                f"sampling_strategy must be one of {sorted(STRATEGIES)}, "
                f"got {sampling_strategy!r}."
            )
        if self._base_uses_callable:
            if sampling_strategy in ("max_sharing", "clustered"):
                # Both solve masked shared samples via ``approximate_given``, which an
                # adaptive base cannot consume.
                raise ValueError(
                    "base_uses_callable=True is incompatible with "
                    f"sampling_strategy={sampling_strategy!r}; the factored "
                    "strategies require approximate_given. Use 'global' or "
                    "'per_target'."
                )
            return CallableStrategy()
        return STRATEGIES[sampling_strategy]()

    @property
    def strategy(self) -> SamplingStrategy:
        """The sampling strategy object that ``approximate`` delegates to."""
        return self._strategy

    @property
    def sampling_strategy(self) -> str:
        """Name of the sampling strategy; assign a name, class or instance to change it."""
        return self._strategy.name

    @sampling_strategy.setter
    def sampling_strategy(
        self, sampling_strategy: str | SamplingStrategy | type[SamplingStrategy]
    ) -> None:
        self._strategy = self._resolve_strategy(sampling_strategy).bind(self)

    @property
    def pivot_selection(self) -> str:
        """Rule that assigns a pivot to each target in set mode: ``"greedy"`` or ``"random"``."""
        return self._pivot_selection

    @pivot_selection.setter
    def pivot_selection(self, pivot_selection: str) -> None:
        if pivot_selection not in PIVOT_SELECTIONS:
            raise ValueError(
                f"pivot_selection must be one of {sorted(PIVOT_SELECTIONS)}, "
                f"got {pivot_selection!r}."
            )
        self._pivot_selection = pivot_selection

    @property
    def uniform_sampling(self) -> bool:
        """Whether the sub-games are sampled under uniform per-size weights."""
        return self._uniform_sampling

    @uniform_sampling.setter
    def uniform_sampling(self, uniform_sampling: bool) -> None:
        self._uniform_sampling = uniform_sampling

    # ------------------------------------------------------------------
    # Base approximator hooks (used by the sampling strategies)
    # ------------------------------------------------------------------

    def make_base_approximator(self, n_eff: int, seed_offset: int) -> Approximator:
        """Construct a fresh base-approximator instance with a deterministic seed.

        Args:
            n_eff: Number of players of the reduced sub-game.
            seed_offset: Added to ``self._random_state`` (if set) to vary seeds across calls.

        Returns:
            Configured approximator instance ready for ``approximate_given``.
        """
        rs = None if self._random_state is None else self._random_state + seed_offset
        kwargs = dict(self._base_approximator_kwargs)
        kwargs["n"] = n_eff
        kwargs["random_state"] = rs
        # Sampling weights sized for another player count do not fit this sub-game; drop them.
        if "sampling_weights" in kwargs:
            sw = kwargs["sampling_weights"]
            if sw is not None and len(sw) != n_eff + 1:
                kwargs["sampling_weights"] = None
        # Default to uniform per-size (leverage) sampling weights unless the estimator opts
        # out, in which case the base approximator keeps its own Shapley-kernel weights.
        if self._uniform_sampling and kwargs.get("sampling_weights") is None:
            kwargs["sampling_weights"] = np.ones(n_eff + 1)
        return self._base_approximator_cls(**kwargs)

    def guard_regression_subgame(self, coalitions_matrix: np.ndarray) -> None:
        """Reject a degenerate regression sub-game before solving it.

        KernelSHAP (and any :class:`~shapiq.approximator.regression.base.Regression`
        base) solves a weighted least-squares with one coefficient per sub-game player
        plus an efficiency constraint. That system is well-posed only when the number of
        coalitions (the sub-game budget) is at least ``n_players + 1``; below that it is
        underdetermined and the solution explodes. Non-regression bases (SVARM,
        MonteCarlo, OddSHAP, PolySHAP, ProxySHAP) tolerate small budgets and are exempt.

        No fallback estimator (ridge, min-norm, Monte Carlo) is substituted, because that
        would silently change the method; a larger budget is the only remedy.

        Args:
            coalitions_matrix: The sub-game coalition matrix ``(n_coalitions, n_players)``
                that would be handed to the base approximator.

        Raises:
            DegenerateSubgameError: If the base is a regression approximator and the
                sub-game budget is below ``n_players + 1``.
        """
        if not issubclass(self._base_approximator_cls, Regression):
            return
        n_coalitions, n_players = coalitions_matrix.shape
        if n_coalitions < n_players + 1:
            raise DegenerateSubgameError(
                f"{self._base_approximator_cls.__name__} sub-game is degenerate: "
                f"{n_coalitions} coalitions < n_players + 1 = {n_players + 1}. "
                "Increase the budget (or use a non-regression base approximator)."
            )

    def callable_min_budget(self, n_eff: int) -> int:
        """Minimum per-call budget the callable-path base approximator needs.

        Defaults to ``2`` (any non-degenerate sub-game). Adaptive bases that
        require a minimum design override this — e.g. :class:`SelectionShaplEIG`
        needs ``initial_design_size + 1`` evaluations per sub-game.

        Args:
            n_eff: Number of players in the reduced sub-game (``self.n - 1`` for
                the pairwise routes).

        Returns:
            The minimum number of game evaluations each sub-game call needs.
        """
        return 2

    def guard_callable_subgame(self, n_eff: int, budget_per_call: int) -> None:
        """Reject a callable sub-game whose per-call budget is too small.

        Counterpart of :meth:`guard_regression_subgame` for adaptive bases; the
        minimum is given by :meth:`callable_min_budget`.

        Args:
            n_eff: Number of players in the reduced sub-game.
            budget_per_call: Budget allocated to each sub-game ``approximate`` call.

        Raises:
            DegenerateSubgameError: If ``budget_per_call`` is below the base
                approximator's minimum (see :meth:`callable_min_budget`).
        """
        min_budget = self.callable_min_budget(n_eff)
        if budget_per_call < min_budget:
            raise DegenerateSubgameError(
                f"{self._base_approximator_cls.__name__} callable sub-game is "
                f"degenerate: per-call budget {budget_per_call} < required "
                f"minimum {min_budget} for {n_eff} players. Increase the total "
                "budget (or the number of model evaluations)."
            )

    # ------------------------------------------------------------------
    # Targets and result assembly
    # ------------------------------------------------------------------

    def target_list(self) -> list[tuple[int, ...]]:
        """The interactions to estimate: the targets, or all pairs if none were given."""
        if self._target_set is not None:
            return sorted(self._target_set)
        if self._target_interaction is not None:
            return [self._target_interaction]
        return [(i, j) for i in range(self.n) for j in range(i + 1, self.n)]

    def _max_target_order(self) -> int:
        """Order of the largest target (2 when all pairs are estimated)."""
        if self._target_set is not None:
            return max(len(target) for target in self._target_set)
        if self._target_interaction is not None:
            return len(self._target_interaction)
        return 2

    def _initialize_interactions_dict(
        self,
        baseline_value: float,
        max_order: int,
    ) -> dict[tuple[int, ...], float]:
        """Initialize the result dict: baseline, zero singletons and (for order 2) zero pairs."""
        interactions: dict[tuple[int, ...], float] = {(): baseline_value}
        for i in range(self.n):
            interactions[(i,)] = 0.0
        if max_order == 2:
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    interactions[(i, j)] = 0.0
        return interactions

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def approximate(
        self,
        budget: int,
        game: Game | Callable[[np.ndarray], np.ndarray],
        **kwargs: object,  # noqa: ARG002
    ) -> InteractionValues:
        """Estimate the target interactions using the Selection decomposition.

        The sampling strategy estimates the targets; this method assembles its result
        into interaction values and records the runtime.

        Args:
            budget: Total number of game evaluations available for coalition sampling.
            game: The cooperative game as a callable ``(coalition_matrix) -> values``.
            **kwargs: Ignored; present for base-class compatibility.

        Returns:
            :class:`~shapiq.interaction_values.InteractionValues` labelled with the
            configured index, with ``max_order`` equal to the largest target order (2 in
            full mode). Singletons and non-target pairs are zero.

        Raises:
            DegenerateSubgameError: If a sub-game's budget is too small for the base
                approximator.
        """
        t_start = time.perf_counter()
        estimate = self._strategy.estimate(budget, game)

        max_order = self._max_target_order()
        interactions = self._initialize_interactions_dict(estimate.baseline_value, max_order)
        interactions.update(estimate.values)

        self.runtime_last_approximate_run = {
            "evaluations": estimate.evaluations,
            "total": time.perf_counter() - t_start,
            **estimate.info,
        }
        return InteractionValues(
            values=interactions,
            index=self._index,
            max_order=max_order,
            min_order=0,
            n_players=self.n,
            baseline_value=estimate.baseline_value,
            estimated=budget < 2**self.n,
            estimation_budget=budget,
        )

"""Selection estimators with a fixed sampling strategy or base approximator.

- :class:`GlobalSelectionSHAPIQ`, :class:`PerTargetSelectionSHAPIQ`,
  :class:`MaxSharingSelectionSHAPIQ` and :class:`ClusteredSelectionSHAPIQ` fix the
  sampling strategy and leave the base approximator free.
- The named estimators fix the base approximator: KernelSHAP, LeverageSHAP, SVARM,
  SHAP-IQ Monte Carlo, ProxySHAP, PolySHAP, OddSHAP and ShaplEIG.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from shapiq.approximator import SHAPIQ, SVARM, ProxySHAP
from shapiq.approximator.base import Approximator
from shapiq.approximator.regression.kernelshap import KernelSHAP
from shapiq.approximator.regression.oddshap import OddSHAP

from .polyshap import ExplanationFrontierGenerator, PolySHAP
from .selection import SelectionSHAPIQ, _base_value_index
from .strategies import GPGlobalStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

    from .strategies import SamplingStrategy

__all__ = [
    "GlobalSelectionSHAPIQ",
    "PerTargetSelectionSHAPIQ",
    "MaxSharingSelectionSHAPIQ",
    "ClusteredSelectionSHAPIQ",
    "SelectionKernelSHAP",
    "SelectionLeverageSHAP",
    "SelectionSVARM",
    "SelectionMonteCarlo",
    "SelectionProxySHAP",
    "SelectionPolySHAP",
    "SelectionOddSHAP",
    "SelectionShaplEIG",
    "SelectionCentralShaplEIG",
]


class _StrategySelection(SelectionSHAPIQ):
    """Shared constructor for the four sampling-strategy base classes."""

    _STRATEGY: str = "global"

    def __init__(
        self,
        n: int,
        *,
        base_approximator_cls: type[Approximator] = KernelSHAP,
        base_approximator_kwargs: dict | None = None,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        pivot_selection: str = "greedy",
        uniform_sampling: bool = True,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n,
            base_approximator_cls=base_approximator_cls,
            base_approximator_kwargs=base_approximator_kwargs,
            target_interaction=target_interaction,
            sampling_strategy=self._STRATEGY,
            pivot_selection=pivot_selection,
            uniform_sampling=uniform_sampling,
            random_state=random_state,
        )


class GlobalSelectionSHAPIQ(_StrategySelection):
    """``global`` strategy — one shared global n-player sample, split/stripped per sub-game."""

    _STRATEGY = "global"


class PerTargetSelectionSHAPIQ(_StrategySelection):
    """``per_target`` strategy — a fresh paired sample per reduced game, nothing shared."""

    _STRATEGY = "per_target"


class MaxSharingSelectionSHAPIQ(_StrategySelection):
    """``max_sharing`` strategy — one paired sample of the free players, ``P`` enumerated."""

    _STRATEGY = "max_sharing"


class ClusteredSelectionSHAPIQ(_StrategySelection):
    """``clustered`` strategy — player-disjoint target clusters, ``max_sharing`` within each."""

    _STRATEGY = "clustered"


# ---------------------------------------------------------------------------
# Named convenience subclasses
# ---------------------------------------------------------------------------


class SelectionKernelSHAP(SelectionSHAPIQ):
    """Selection-KernelSHAP: KernelSHAP-based SII estimator.

    By default uses the **given path** (sample sharing): a single coalition sample is
    drawn and split per pivot, then passed to KernelSHAP via ``approximate_given``.
    Sub-games keep KernelSHAP's Shapley-kernel sampling weights;
    :class:`SelectionLeverageSHAP` is the uniform-weight counterpart.

    Example:
        >>> from shapiq_games.synthetic.dummy import DummyGame
        >>> from selection_shap import SelectionKernelSHAP
        >>> game = DummyGame(n=5, interaction=(1, 2))
        >>> iv = SelectionKernelSHAP(n=5).approximate(budget=200, game=game)
        >>> print(iv[(1, 2)])
    """

    def __init__(
        self,
        n: int,
        *,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        sampling_strategy: str | SamplingStrategy | type[SamplingStrategy] | None = None,
        pairing_trick: bool = True,
        sampling_weights: np.ndarray | None = None,
        paired_subgames: bool = False,
        pivot_selection: str = "greedy",
        random_state: int | None = None,
    ) -> None:
        """Initialize SelectionKernelSHAP.

        Args:
            n: Number of players.
            target_interaction: Estimation mode (None/pair/list). See :class:`SelectionSHAPIQ`.
            sampling_strategy: How coalitions are shared between the sub-games:
                ``"global"``, ``"per_target"``, ``"max_sharing"`` or ``"clustered"``, or a
                :class:`~selection_shap.strategies.SamplingStrategy` of your own.
                See :class:`SelectionSHAPIQ`. Defaults to ``"global"``
                (``"per_target"`` with ``paired_subgames=True``).
            pairing_trick: If ``True``, the pairing trick is applied when sampling
                coalitions. Defaults to ``True``.
            sampling_weights: Optional per-size sampling weights of shape ``(n + 1,)``.
                Weights whose length does not match a sub-game's player count are dropped
                (see :meth:`make_base_approximator`); as every sub-game has fewer than
                ``n`` players, the sub-games use KernelSHAP's own weights. Defaults to
                ``None``.
            paired_subgames: If ``True``, use the paired sub-game path (per-pivot paired
                sampling on the reduced game) instead of the shared-sample given path.
                See :class:`SelectionSHAPIQ`. Defaults to ``False``.
            pivot_selection: ``"greedy"`` (default, greedy set-cover pivot assignment) or
                ``"random"`` (a uniformly random pivot per target). Only matters in set
                mode. See :class:`SelectionSHAPIQ`.
            random_state: Seed for the random number generator. Defaults to ``None``.

        Raises:
            ValueError: If ``sampling_weights`` does not have length ``n + 1``.
        """
        if sampling_weights is not None and len(sampling_weights) != n + 1:
            raise ValueError(
                f"sampling_weights must have length {n + 1}, got {len(sampling_weights)}"
            )
        super().__init__(
            n,
            base_approximator_cls=KernelSHAP,
            base_approximator_kwargs={
                "pairing_trick": pairing_trick,
                "sampling_weights": sampling_weights
                if sampling_weights is not None
                else np.ones(n + 1),
            },
            target_interaction=target_interaction,
            sampling_strategy=sampling_strategy,
            paired_subgames=paired_subgames,
            pivot_selection=pivot_selection,
            # Keep KernelSHAP's own Shapley-kernel sampling weights in the sub-games.
            uniform_sampling=False,
            random_state=random_state,
        )


class SelectionLeverageSHAP(SelectionSHAPIQ):
    """Selection-LeverageSHAP: KernelSHAP base with uniform (leverage) sampling.

    Same construction as :class:`SelectionKernelSHAP`, but each sub-game's KernelSHAP
    instance samples coalitions under uniform per-size weights ``np.ones(n_eff + 1)``
    (leverage sampling) instead of the Shapley-kernel weights.

    Example:
        >>> from shapiq_games.synthetic.dummy import DummyGame
        >>> from selection_shap import SelectionLeverageSHAP
        >>> game = DummyGame(n=5, interaction=(1, 2))
        >>> iv = SelectionLeverageSHAP(n=5).approximate(budget=200, game=game)
    """

    def __init__(
        self,
        n: int,
        *,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        sampling_strategy: str | SamplingStrategy | type[SamplingStrategy] | None = None,
        pairing_trick: bool = True,
        paired_subgames: bool = False,
        random_state: int | None = None,
    ) -> None:
        """Initialize SelectionLeverageSHAP.

        Args:
            n: Number of players.
            target_interaction: Estimation mode (None/pair/list). See :class:`SelectionSHAPIQ`.
            sampling_strategy: How coalitions are shared between the sub-games:
                ``"global"``, ``"per_target"``, ``"max_sharing"`` or ``"clustered"``, or a
                :class:`~selection_shap.strategies.SamplingStrategy` of your own.
                See :class:`SelectionSHAPIQ`. Defaults to ``"global"``
                (``"per_target"`` with ``paired_subgames=True``).
            pairing_trick: If ``True``, the pairing trick is applied when sampling
                coalitions. Defaults to ``True``.
            paired_subgames: If ``True``, use the paired sub-game path. Defaults to ``False``.
            random_state: Seed for the random number generator. Defaults to ``None``.
        """
        super().__init__(
            n,
            base_approximator_cls=KernelSHAP,
            base_approximator_kwargs={"pairing_trick": pairing_trick},
            target_interaction=target_interaction,
            sampling_strategy=sampling_strategy,
            paired_subgames=paired_subgames,
            uniform_sampling=True,
            random_state=random_state,
        )


class SelectionSVARM(SelectionSHAPIQ):
    """Selection-SVARM: SVARM-based SII / BII estimator.

    Uses the **given path**: each sub-game is solved by SVARM (stratification by
    coalition size only) on its share of the shared coalition sample, with the
    stratification weights recomputed for the reduced batch.

    Args:
        n: Number of players.
        target_interaction: Estimation mode (None/pair/list). See :class:`SelectionSHAPIQ`.
        sampling_strategy: How coalitions are shared between the sub-games:
            ``"global"``, ``"per_target"``, ``"max_sharing"`` or ``"clustered"``, or a
            :class:`~selection_shap.strategies.SamplingStrategy` of your own.
            See :class:`SelectionSHAPIQ`. Defaults to ``"global"``.
        pairing_trick: If ``True``, the pairing trick is applied when sampling coalitions.
        index: ``"SII"`` (default) or ``"BII"``; selects the Shapley or Banzhaf value as
            the base value.
        random_state: Seed for the random number generator.
    """

    def __init__(
        self,
        n: int,
        *,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        sampling_strategy: str | SamplingStrategy | type[SamplingStrategy] | None = None,
        pairing_trick: bool = False,
        index: str = "SII",
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n,
            base_approximator_cls=SVARM,
            base_approximator_kwargs={
                "index": _base_value_index(index),
                "pairing_trick": pairing_trick,
            },
            target_interaction=target_interaction,
            sampling_strategy=sampling_strategy,
            index=index,
            random_state=random_state,
        )


class SelectionMonteCarlo(SelectionSHAPIQ):
    """Selection-MC: SHAP-IQ-based SII / BII estimator (unbiased Monte Carlo).

    Uses the **given path**: each sub-game is solved by order-1 SHAP-IQ (no
    stratification) on its share of the shared coalition sample, with the sampling
    weights recomputed for the reduced batch.

    Args:
        n: Number of players.
        target_interaction: Estimation mode (None/pair/list). See :class:`SelectionSHAPIQ`.
        sampling_strategy: How coalitions are shared between the sub-games:
            ``"global"``, ``"per_target"``, ``"max_sharing"`` or ``"clustered"``, or a
            :class:`~selection_shap.strategies.SamplingStrategy` of your own.
            See :class:`SelectionSHAPIQ`. Defaults to ``"global"``.
        pairing_trick: If ``True``, the pairing trick is applied when sampling coalitions.
        index: ``"SII"`` (default) or ``"BII"``; selects the Shapley or Banzhaf value as
            the base value.
        random_state: Seed for the random number generator.
    """

    def __init__(
        self,
        n: int,
        *,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        sampling_strategy: str | SamplingStrategy | type[SamplingStrategy] | None = None,
        pairing_trick: bool = False,
        index: str = "SII",
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n,
            base_approximator_cls=SHAPIQ,
            base_approximator_kwargs={
                "max_order": 1,
                "index": _base_value_index(index),
                "pairing_trick": pairing_trick,
            },
            target_interaction=target_interaction,
            sampling_strategy=sampling_strategy,
            index=index,
            random_state=random_state,
        )


class SelectionProxySHAP(SelectionSHAPIQ):
    """Selection-ProxySHAP: ProxySHAP-based SII / BII estimator.

    Uses the **given path**: each sub-game is solved by ProxySHAP, which fits a tree
    surrogate on the sub-game's share of the shared coalition sample and applies a
    residual correction.

    Note:
        Requires ``lightgbm`` (ProxySHAP's default surrogate model).

    Args:
        n: Number of players.
        target_interaction: Estimation mode (None/pair/list). See :class:`SelectionSHAPIQ`.
        sampling_strategy: How coalitions are shared between the sub-games:
            ``"global"``, ``"per_target"``, ``"max_sharing"`` or ``"clustered"``, or a
            :class:`~selection_shap.strategies.SamplingStrategy` of your own.
            See :class:`SelectionSHAPIQ`. Defaults to ``"global"``.
        adjustment: Residual adjustment method passed to ProxySHAP. One of ``"none"``,
            ``"msr"`` (or its alias ``"shapiq"``, the default), ``"svarm"``, ``"kernel"``.
        pairing_trick: If ``True``, the pairing trick is applied when sampling coalitions.
        index: ``"SII"`` (default) or ``"BII"``; selects the Shapley or Banzhaf value as
            the base value.
        pivot_selection: ``"greedy"`` (default) or ``"random"``. Only matters in set
            mode. See :class:`SelectionSHAPIQ`.
        random_state: Seed for the random number generator.
    """

    def __init__(
        self,
        n: int,
        *,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        sampling_strategy: str | SamplingStrategy | type[SamplingStrategy] | None = None,
        adjustment: str = "shapiq",
        pairing_trick: bool = False,
        index: str = "SII",
        pivot_selection: str = "greedy",
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n,
            base_approximator_cls=ProxySHAP,
            base_approximator_kwargs={
                "max_order": 1,
                "index": _base_value_index(index),
                "adjustment": adjustment,
                "pairing_trick": pairing_trick,
            },
            target_interaction=target_interaction,
            sampling_strategy=sampling_strategy,
            index=index,
            pivot_selection=pivot_selection,
            random_state=random_state,
        )


class SelectionPolySHAP(SelectionSHAPIQ):
    """Selection-PolySHAP: PolySHAP-based SII estimator.

    Uses the **given path**: each sub-game receives its share of the shared coalition
    sample plus a prepended ``[empty, full]`` row pair via ``approximate_given``.
    PolySHAP's explanation frontier is built per sub-game (all singletons; pass
    ``explanation_frontier_factory`` to override).

    Args:
        n: Number of players.
        target_interaction: Estimation mode (None/pair/list). See :class:`SelectionSHAPIQ`.
        sampling_strategy: How coalitions are shared between the sub-games:
            ``"global"``, ``"per_target"``, ``"max_sharing"`` or ``"clustered"``, or a
            :class:`~selection_shap.strategies.SamplingStrategy` of your own.
            See :class:`SelectionSHAPIQ`. Defaults to ``"global"``.
        explanation_frontier_factory: Optional callable ``(n_eff) -> dict`` that
            builds PolySHAP's ``explanation_frontier`` for an ``n_eff``-player sub-game.
            Defaults to all singletons.
        pairing_trick: Apply the pairing trick when sampling coalitions. Defaults to
            ``True``.
        sampling_weights: Optional ``(n,)`` array of per-size sampling weights passed to
            each (n-1)-player PolySHAP instance; smaller sub-games use uniform weights.
        random_state: Seed.

    Raises:
        ValueError: If ``sampling_weights`` does not have length ``n``.
    """

    def __init__(
        self,
        n: int,
        *,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        sampling_strategy: str | SamplingStrategy | type[SamplingStrategy] | None = None,
        explanation_frontier_factory: Callable[[int], dict] | None = None,
        pairing_trick: bool = True,
        sampling_weights: np.ndarray | None = None,
        random_state: int | None = None,
    ) -> None:
        if sampling_weights is not None and len(sampling_weights) != n:
            raise ValueError(
                f"sampling_weights must have length {n} (n - 1 + 1), got {len(sampling_weights)}"
            )
        self._explanation_frontier_factory = explanation_frontier_factory
        super().__init__(
            n,
            base_approximator_cls=PolySHAP,
            base_approximator_kwargs={
                "pairing_trick": pairing_trick,
                "sampling_weights": sampling_weights,
            },
            target_interaction=target_interaction,
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )

    def make_base_approximator(self, n_eff: int, seed_offset: int) -> Approximator:
        """Construct a PolySHAP instance with the explanation frontier of the sub-game."""
        rs = None if self._random_state is None else self._random_state + seed_offset
        factory = self._explanation_frontier_factory or (
            lambda m: ExplanationFrontierGenerator(set(range(m))).generate_kadd(1)
        )
        sw = self._base_approximator_kwargs.get("sampling_weights")
        if sw is not None and len(sw) != n_eff + 1:
            sw = None
        if self._uniform_sampling and sw is None:
            sw = np.ones(n_eff + 1)
        return PolySHAP(
            n=n_eff,
            explanation_frontier=factory(n_eff),
            pairing_trick=bool(
                self._base_approximator_kwargs.get("pairing_trick", True)
            ),
            sampling_weights=sw,
            random_state=rs,
        )


class SelectionOddSHAP(SelectionSHAPIQ):
    """Selection-OddSHAP: OddSHAP-based SII estimator.

    Each sub-game draws a paired coalition sample on its reduced player set (the
    ``"per_target"`` strategy). OddSHAP
    (:class:`shapiq.approximator.regression.oddshap.OddSHAP`) fits a tree surrogate per
    sub-game, screens a sparse odd Fourier support from it, and solves the constrained
    odd regression.

    The sampling strategy is fixed and not a parameter: OddSHAP's odd/even decomposition
    is only valid on complement-closed (paired) coalitions.

    Args:
        n: Number of players.
        target_interaction: Estimation mode (None/pair/list). See :class:`SelectionSHAPIQ`.
        interaction_factor: ``eta``; the candidate odd support per sub-game is
            ``ceil(budget / eta)``. A sub-game batch smaller than
            ``min(eta, 2**n_eff)`` is rejected by OddSHAP rather than downgraded.
        tree_params: Optional surrogate-model kwargs (LightGBM, or a
            DecisionTreeRegressor fallback when LightGBM is absent).
        random_state: Seed.
    """

    def __init__(
        self,
        n: int,
        *,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        interaction_factor: int = 10,
        tree_params: dict | None = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n,
            base_approximator_cls=OddSHAP,
            base_approximator_kwargs={
                "interaction_factor": interaction_factor,
                "tree_params": tree_params,
            },
            target_interaction=target_interaction,
            paired_subgames=True,
            random_state=random_state,
        )


class SelectionShaplEIG(SelectionSHAPIQ):
    """Selection-ShaplEIG: ShaplEIG-based SII estimator (adaptive BED).

    Uses the **callable path**: for each pivot ``j`` the two ``(n-1)``-player
    wrapper games ``v⁺ⱼ`` and ``v⁻ⱼ`` are approximated *independently* by
    :class:`~shapiq.approximator.ShaplEIG`, which adaptively selects coalitions
    by maximising the expected information gain about the Shapley values
    (Bayesian experimental design with a Gaussian-process surrogate) and returns
    posterior-mean Shapley values. The pairwise SII is then the Selection
    decomposition ``φᵢ,ⱼ = φᵢ(v⁺ⱼ) − φᵢ(v⁻ⱼ)``.

    Because ShaplEIG chooses its own coalitions, it cannot share a coalition
    sample across pivots the way the given-path variants do
    (:class:`SelectionKernelSHAP` etc.); the budget is split evenly across the
    ``2·(#pivots)`` sub-game calls. Each sub-game call needs a budget strictly
    greater than ShaplEIG's initial design size (``n_eff + 1`` by default,
    i.e. ``n``), otherwise a :class:`DegenerateSubgameError` is raised.

    ShaplEIG only estimates Shapley values, so this variant always produces
    ``index="SII"``.

    Note:
        Requires the optional ``shapleig`` extra (torch / gpytorch / botorch /
        linear-operator): ``pip install shapiq[shapleig]``. Constructing a
        ShaplEIG sub-game without those installed raises an informative
        ``ImportError``.

    Args:
        n: Number of players.
        target_interaction: Estimation mode (None/pair/list). See
            :class:`SelectionSHAPIQ`.
        initial_design_size: ShaplEIG initial design size for each ``(n-1)``-player
            sub-game. ``None`` (default) uses ShaplEIG's own default of
            ``n_eff + 1``.
        max_candidates: Upper bound on ShaplEIG's sampled EIG candidate set per
            sub-game. Defaults to ``1024`` (as in the reference paper).
        refit: ShaplEIG GP-hyperparameter refit schedule, ``"every_iteration"``
            (default) or ``"decaying"`` (cheaper at large budgets).
        warmstart: If ``True``, ShaplEIG warmstarts hyperparameter refits.
        show_progress: If ``True``, ShaplEIG shows a per-sub-game tqdm bar.
            Defaults to ``False``.
        pivot_selection: ``"greedy"`` (default) or ``"random"``. Only matters in
            set mode. See :class:`SelectionSHAPIQ`.
        random_state: Seed for the random number generator. Defaults to ``None``.
    """

    def __init__(
        self,
        n: int,
        *,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        initial_design_size: int | None = None,
        max_candidates: int | None = 1024,
        refit: str = "every_iteration",
        warmstart: bool = False,
        show_progress: bool = False,
        pivot_selection: str = "greedy",
        random_state: int | None = None,
    ) -> None:
        """Initialize SelectionShaplEIG."""
        # Imported lazily so that importing ``selection_shap`` does not pull in torch
        # (the ``shapleig`` extra). Without the extra this resolves to a placeholder
        # that raises ImportError when the first sub-game is constructed.
        from shapiq.approximator import ShaplEIG

        self._initial_design_size = initial_design_size
        kwargs: dict = {
            "max_candidates": max_candidates,
            "refit": refit,
            "warmstart": warmstart,
            "show_progress": show_progress,
        }
        if initial_design_size is not None:
            kwargs["initial_design_size"] = initial_design_size
        super().__init__(
            n,
            base_approximator_cls=ShaplEIG,
            base_approximator_kwargs=kwargs,
            target_interaction=target_interaction,
            pivot_selection=pivot_selection,
            base_uses_callable=True,
            # ShaplEIG accepts no ``sampling_weights`` kwarg.
            uniform_sampling=False,
            index="SII",
            random_state=random_state,
        )

    def callable_min_budget(self, n_eff: int) -> int:
        """ShaplEIG needs a budget strictly above its initial design size."""
        ids = (
            self._initial_design_size
            if self._initial_design_size is not None
            else n_eff + 1
        )
        return int(ids) + 1


class SelectionCentralShaplEIG(SelectionSHAPIQ):
    """Selection-ShaplEIG with **one central GP** sampling the full game.

    Where :class:`SelectionShaplEIG` runs ``2·|P|`` *independent* ShaplEIG
    instances on a budget split ``B // (2·|P|)`` per sub-game (the callable path),
    this variant runs a **single** ShaplEIG Bayesian-experimental-design loop on the
    *full* ``n``-player game ``v`` (:class:`._central_shapleig._ShaplEIGArchive`)
    and **dispatches** that one GP-chosen coalition sample to every sub-game via
    the shared-sample strategy
    (:class:`~selection_shap.strategies.GPGlobalStrategy`).
    Each ``(n-1)``-player half ``v⁺ⱼ`` / ``v⁻ⱼ`` is
    then read out by a fixed-batch Hamming-GP shim
    (:class:`._central_shapleig.ShaplEIGReadout`), and the pairwise SII is the
    Selection decomposition ``φᵢ,ⱼ = φᵢ(v⁺ⱼ) − φᵢ(v⁻ⱼ)``.

    Because a single ``v(T)`` is reused as ``v⁺ⱼ(T\\{j})`` for every ``j∈T`` and
    ``v⁻ⱼ(T)`` for every ``j∉T`` (the given route's per-pivot row split), each
    sub-game sees ``O(B)`` observations rather than ``O(B / 2|P|)`` — so the
    budget floor drops from ``≈ 2|P|·(n+1)`` to ``n+2``, covering the low-budget /
    wide-game regime where the callable path is degenerate. The GP readout is blind
    to the sampling distribution, so no importance weights and no ``n_players+1``
    guard are needed.

    Caveats:
        * **Cost.** The central acquisition refits an ``O(t³)`` Cholesky per BED step
          (``O(B⁴)`` total), so it is cheaper than the callable path only at low
          budget (``t ≈ n``) and far more expensive at high budget.
        * **Shrinkage bias.** The GP posterior mean is a shrinkage estimator: biased
          at finite budget, and asymmetrically so across the two halves when their
          coverage differs. Starved halves (< ``min_coverage`` real observations)
          return ``NaN`` rather than a prior-dominated finite value.

    Always produces ``index="SII"``.

    Note:
        Requires the optional ``shapleig`` extra (torch / gpytorch / botorch /
        linear-operator): ``pip install shapiq[shapleig]``.

    Args:
        n: Number of players.
        target_interaction: Estimation mode (None/pair/list). See
            :class:`SelectionSHAPIQ`.
        initial_design_size: Central ShaplEIG initial design size on the full
            game. ``None`` (default) uses ShaplEIG's default ``n + 1``.
        max_candidates: Upper bound on the central EIG candidate set. Defaults to
            ``1024`` (as in the reference paper).
        refit: Central ShaplEIG GP refit schedule, ``"every_iteration"``
            (default) or ``"decaying"`` (cheaper at large budgets).
        warmstart: If ``True``, the central ShaplEIG warmstarts refits.
        show_progress: If ``True``, the central ShaplEIG shows a tqdm bar.
            Defaults to ``False``.
        min_coverage: Minimum real (non-anchor) observations a sub-game half must
            receive before the readout returns a finite estimate; below it the
            half's Shapley values are ``NaN``. Defaults to ``1``.
        pivot_selection: ``"greedy"`` (default) or ``"random"``. Only matters in
            set mode. See :class:`SelectionSHAPIQ`.
        random_state: Seed for the random number generator. Defaults to ``None``.
    """

    def __init__(
        self,
        n: int,
        *,
        target_interaction: tuple[int, ...] | list[tuple[int, ...]] | None = None,
        initial_design_size: int | None = None,
        max_candidates: int | None = 1024,
        refit: str = "every_iteration",
        warmstart: bool = False,
        show_progress: bool = False,
        min_coverage: int = 1,
        pivot_selection: str = "greedy",
        random_state: int | None = None,
    ) -> None:
        """Initialize SelectionCentralShaplEIG."""
        # Imported lazily so that importing ``selection_shap`` does not pull in torch
        # (the ``shapleig`` extra); raises ImportError without the extra.
        from ._central_shapleig import ShaplEIGReadout, _ShaplEIGArchive

        # Configuration of the full-game BED loop that draws the shared batch.
        gp_kwargs: dict = {
            "max_candidates": max_candidates,
            "refit": refit,
            "warmstart": warmstart,
            "show_progress": show_progress,
        }
        if initial_design_size is not None:
            gp_kwargs["initial_design_size"] = initial_design_size

        super().__init__(
            n,
            base_approximator_cls=ShaplEIGReadout,
            base_approximator_kwargs={"min_coverage": min_coverage},
            target_interaction=target_interaction,
            pivot_selection=pivot_selection,
            sampling_strategy=GPGlobalStrategy(_ShaplEIGArchive, gp_kwargs),
            base_uses_callable=False,
            # The readout ignores the sampling distribution; inject no sampling weights.
            uniform_sampling=False,
            index="SII",
            random_state=random_state,
        )

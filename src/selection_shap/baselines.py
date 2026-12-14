"""Baselines restricted to a target set of interactions.

``SelectedSHAPIQ`` / ``SelectedSVARMIQ`` are SHAP-IQ / SVARM-IQ restricted to a target set
of interactions of any order. They draw and evaluate the same coalitions as their parent
classes and return the same estimates for the targets; they only skip the estimation of
every non-target interaction (and never build the lookup of all ``O(n^k)`` interactions),
so their runtime does not grow with the number of interactions. This makes them the
like-for-like baseline for the Selection estimators, which also compute the requested
interactions only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from shapiq.approximator.base import Approximator
from shapiq.approximator.montecarlo import SHAPIQ, SVARMIQ
from shapiq.approximator.montecarlo.base import ValidMonteCarloIndices

if TYPE_CHECKING:
    from collections.abc import Iterable

    from shapiq.typing import FloatVector

__all__ = [
    "SelectedSHAPIQ",
    "SelectedSVARMIQ",
]


class _SelectionMixin:
    """Restricts a Monte Carlo interaction estimator to a target set of interactions.

    The estimator samples and evaluates coalitions exactly like its parent class; only
    the read-out differs. Its interaction lookup holds the target interactions (plus the
    empty set) instead of every interaction up to ``max_order``, so the estimation loop
    of :meth:`~shapiq.approximator.montecarlo.base.MonteCarlo.monte_carlo_routine`
    visits the targets only and the full lookup of size ``O(n^max_order)`` is never
    built. For the same ``random_state`` the estimates of the targets are identical to
    those of the parent class.
    """

    _selected_targets: frozenset[tuple[int, ...]] | None = None

    def _init_selected(
        self,
        n: int,
        max_order: int,
        index: ValidMonteCarloIndices,
        target_interactions: Iterable[Iterable[int]] | None,
        *,
        stratify: bool,
        top_order: bool,
        sampling_weights: FloatVector | None,
        pairing_trick: bool,
        random_state: int | None,
    ) -> None:
        """Initialise the estimator with a lookup restricted to ``target_interactions``.

        Args:
            n: Number of players.
            max_order: Maximum interaction order.
            index: Interaction index to estimate.
            target_interactions: The interactions to estimate, each a collection of
                distinct players of size ``1..max_order``. ``None`` estimates every
                interaction, as the parent class does.
            stratify: Whether coalition size and intersection are stratified (SVARM-IQ)
                or not (SHAP-IQ).
            top_order: If ``True``, only interactions of order ``max_order`` are allowed.
            sampling_weights: Optional coalition-size sampling weights of shape ``(n + 1,)``.
            pairing_trick: If ``True``, apply the pairing trick in sampling.
            random_state: Seed for reproducibility.

        Raises:
            ValueError: If a target is not a valid interaction for this estimator, or if
                a target set is combined with ``index="k-SII"``.
        """
        if index in ("FSII", "FBII"):
            top_order = True
        targets = None
        if target_interactions is not None:
            targets = _canonical_targets(target_interactions, n, max_order, top_order=top_order)
            if index == "k-SII":
                msg = (
                    "index='k-SII' aggregates the interactions of all lower orders and "
                    "cannot be restricted to a target set; use index='SII'."
                )
                raise ValueError(msg)
        # Mirrors MonteCarlo.__init__, except that the full lookup is only built when no
        # target set is given.
        Approximator.__init__(
            self,
            n,
            max_order,
            index,
            top_order=top_order,
            min_order=0,
            pairing_trick=pairing_trick,
            sampling_weights=sampling_weights,
            random_state=random_state,
            initialize_dict=targets is None,
        )
        self.stratify_coalition_size = stratify
        self.stratify_intersection = stratify
        self._selected_targets = None if targets is None else frozenset(targets)
        if targets is not None:
            entries = ([()] if self.min_order == 0 else []) + targets
            self._interaction_lookup = {interaction: pos for pos, interaction in enumerate(entries)}


def _canonical_targets(
    target_interactions: Iterable[Iterable[int]],
    n: int,
    max_order: int,
    *,
    top_order: bool,
) -> list[tuple[int, ...]]:
    """Sorted, de-duplicated target interactions in a deterministic order."""
    min_size = max_order if top_order else 1
    targets: set[tuple[int, ...]] = set()
    for raw in target_interactions:
        interaction = tuple(sorted(int(player) for player in raw))
        if len(set(interaction)) != len(interaction):
            msg = f"Target interaction {interaction} repeats a player."
            raise ValueError(msg)
        if not min_size <= len(interaction) <= max_order:
            msg = (
                f"Target interaction {interaction} has order {len(interaction)}; "
                f"expected an order between {min_size} and {max_order}."
            )
            raise ValueError(msg)
        if interaction[0] < 0 or interaction[-1] >= n:
            msg = f"Target interaction {interaction} is not a subset of the {n} players."
            raise ValueError(msg)
        targets.add(interaction)
    return sorted(targets, key=lambda interaction: (len(interaction), interaction))


class SelectedSHAPIQ(_SelectionMixin, SHAPIQ):
    """SHAP-IQ restricted to a target set of interactions of any order.

    Behaves exactly like :class:`~shapiq.approximator.montecarlo.SHAPIQ` when
    ``target_interactions`` is ``None``. With a target set, only those interactions (and
    the empty set) are estimated and returned; every other interaction reads as ``0``.
    The targets' estimates equal those of SHAP-IQ for the same ``random_state``.

    Args:
        n: Number of players.
        max_order: Maximum interaction order. Defaults to ``2``.
        index: Interaction index. Defaults to ``"SII"``.
        target_interactions: The interactions to estimate, each a collection of distinct
            players of size ``1..max_order``. ``None`` means estimate all interactions.
        top_order: If ``True``, only highest-order interactions are computed.
        sampling_weights: Optional coalition sampling weights of shape ``(n + 1,)``.
        pairing_trick: If ``True``, apply the pairing trick in sampling.
        random_state: Seed for reproducibility.
    """

    def __init__(
        self,
        n: int,
        max_order: int = 2,
        index: ValidMonteCarloIndices = "SII",
        *,
        target_interactions: Iterable[Iterable[int]] | None = None,
        top_order: bool = False,
        sampling_weights: FloatVector | None = None,
        pairing_trick: bool = False,
        random_state: int | None = None,
    ) -> None:
        self._init_selected(
            n,
            max_order,
            index,
            target_interactions,
            stratify=False,
            top_order=top_order,
            sampling_weights=sampling_weights,
            pairing_trick=pairing_trick,
            random_state=random_state,
        )


class SelectedSVARMIQ(_SelectionMixin, SVARMIQ):
    """SVARM-IQ restricted to a target set of interactions of any order.

    Behaves exactly like :class:`~shapiq.approximator.montecarlo.SVARMIQ` when
    ``target_interactions`` is ``None``. With a target set, only those interactions (and
    the empty set) are estimated and returned; every other interaction reads as ``0``.
    The targets' estimates equal those of SVARM-IQ for the same ``random_state``.

    Args:
        n: Number of players.
        max_order: Maximum interaction order. Defaults to ``2``.
        index: Interaction index. Defaults to ``"SII"``.
        target_interactions: The interactions to estimate, each a collection of distinct
            players of size ``1..max_order``. ``None`` means estimate all interactions.
        top_order: If ``True``, only highest-order interactions are computed.
        pairing_trick: If ``True``, apply the pairing trick in sampling.
        sampling_weights: Optional coalition sampling weights of shape ``(n + 1,)``.
        random_state: Seed for reproducibility.
    """

    def __init__(
        self,
        n: int,
        max_order: int = 2,
        index: ValidMonteCarloIndices = "SII",
        *,
        target_interactions: Iterable[Iterable[int]] | None = None,
        top_order: bool = False,
        pairing_trick: bool = False,
        sampling_weights: FloatVector | None = None,
        random_state: int | None = None,
    ) -> None:
        self._init_selected(
            n,
            max_order,
            index,
            target_interactions,
            stratify=True,
            top_order=top_order,
            sampling_weights=sampling_weights,
            pairing_trick=pairing_trick,
            random_state=random_state,
        )

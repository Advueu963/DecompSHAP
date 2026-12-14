"""Interface of a sampling strategy.

A sampling strategy decides how the sub-games of the decomposition obtain their
coalitions: which model evaluations are drawn, how they are shared between sub-games and
how the budget is divided. The estimator (:class:`~selection_shap.SelectionSHAPIQ`) owns
the targets and the base approximator; its ``approximate`` call hands the budget and the
game to the strategy and turns the returned :class:`Estimate` into interaction values.

To add a strategy, subclass :class:`SamplingStrategy`, implement :meth:`estimate` and pass
the class or an instance as ``sampling_strategy`` to an estimator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    from ..selection import SelectionSHAPIQ

__all__ = ["Estimate", "SamplingStrategy"]


@dataclass
class Estimate:
    """What a sampling strategy returns for one ``approximate`` call.

    Attributes:
        baseline_value: Value of the empty coalition.
        values: Estimate of every target interaction, keyed by the sorted target tuple.
        evaluations: Number of game evaluations spent.
        info: Further entries for ``runtime_last_approximate_run``.
    """

    baseline_value: float
    values: dict[tuple[int, ...], float]
    evaluations: float
    info: dict[str, float] = field(default_factory=dict)


class SamplingStrategy(ABC):
    """How the sub-games of the decomposition are sampled and solved.

    A strategy instance belongs to one estimator, set by :meth:`bind`. It reads the
    estimator's targets and uses its hooks ``make_base_approximator``,
    ``guard_regression_subgame`` and ``guard_callable_subgame`` to solve sub-games.

    Attributes:
        name: Identifier of the strategy (the ``sampling_strategy`` string).
        estimator: The estimator this strategy works for.
    """

    name: ClassVar[str]

    def __init__(self) -> None:
        self.estimator: SelectionSHAPIQ | None = None

    def bind(self, estimator: SelectionSHAPIQ) -> SamplingStrategy:
        """Attach the strategy to its estimator and return it.

        Raises:
            ValueError: If the instance already works for another estimator; a strategy
                keeps per-run state, so every estimator needs its own instance.
        """
        if self.estimator is not None and self.estimator is not estimator:
            raise ValueError(
                f"This {type(self).__name__} instance already belongs to another estimator; "
                "pass the class or a new instance."
            )
        self.estimator = estimator
        return self

    @property
    def n(self) -> int:
        """Number of players of the game."""
        return self.estimator.n

    @abstractmethod
    def estimate(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> Estimate:
        """Estimate the estimator's target interactions with ``budget`` evaluations.

        Args:
            budget: Number of game evaluations available.
            game: The cooperative game as a callable ``(coalition_matrix) -> values``.

        Returns:
            The estimates of all targets, the baseline value and the evaluations used.
        """

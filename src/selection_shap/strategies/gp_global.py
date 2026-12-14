"""The ``gp_global`` strategy: the shared sample is chosen by one central ShaplEIG run."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..exceptions import DegenerateSubgameError
from .global_ import GlobalStrategy

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["GPGlobalStrategy"]


class GPGlobalStrategy(GlobalStrategy):
    """The ``global`` strategy with a Gaussian-process-driven sampler.

    Instead of drawing the shared batch from a fixed distribution, one ShaplEIG
    experimental-design loop on the full game selects the coalitions by expected
    information gain. The batch is then split among the sub-games as in
    :class:`GlobalStrategy`.

    Args:
        archive_cls: ShaplEIG subclass whose ``run_bed_archive(budget, game)`` returns the
            evaluated coalitions and their values.
        gp_kwargs: Keyword arguments of ``archive_cls`` besides ``n`` and ``random_state``.
    """

    name = "gp_global"

    def __init__(self, archive_cls: type, gp_kwargs: dict | None = None) -> None:
        super().__init__()
        self._archive_cls = archive_cls
        self._gp_kwargs: dict = dict(gp_kwargs or {})

    def sample_and_shift(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """Build the shared batch from one central ShaplEIG BED loop on ``v``.

        Replaces the fixed-distribution sampler of the ``global`` given path with the
        central GP's information-gain acquisition on the full game. The evaluated
        coalitions are reordered so the empty coalition is row 0, shifted by ``v(∅)``,
        and returned with a placeholder weight vector (the GP readout ignores weights).

        Args:
            budget: Total number of game evaluations of the BED loop.
            game: The cooperative game callable.

        Returns:
            Tuple ``(coalitions_matrix, game_values, baseline_value,
            sampling_adjustment_weights)`` as in :meth:`GlobalStrategy.sample_and_shift`.

        Raises:
            DegenerateSubgameError: If ``budget`` does not exceed the central
                ShaplEIG initial design size (``n+1`` by default).
        """
        # Placeholder weights have no log-space counterpart.
        self._log_saw = None
        archive = self._archive_cls(
            n=self.n, random_state=self.estimator._random_state, **self._gp_kwargs
        )
        try:
            archive_x, archive_y = archive.run_bed_archive(budget, game)
        except ValueError as err:
            raise DegenerateSubgameError(
                f"Central ShaplEIG cannot run: {err}"
            ) from err

        archive_x = archive_x.astype(np.uint8)
        empty_rows = np.flatnonzero(archive_x.sum(axis=1) == 0)
        if empty_rows.size == 0:
            # Safety net only: the sampler's border trick guarantees the empty coalition.
            empty_value = float(game(np.zeros((1, self.n), dtype=np.uint8))[0])
            archive_x = np.vstack([np.zeros((1, self.n), dtype=np.uint8), archive_x])
            archive_y = np.concatenate([[empty_value], archive_y])
            empty_idx = 0
        else:
            empty_idx = int(empty_rows[0])

        order = np.concatenate(
            [[empty_idx], np.delete(np.arange(archive_x.shape[0]), empty_idx)]
        )
        coalitions_matrix = archive_x[order]
        raw_values = archive_y[order]
        baseline_value = float(raw_values[0])
        game_values = raw_values - baseline_value
        sampling_adjustment_weights = np.ones(coalitions_matrix.shape[0], dtype=float)
        return coalitions_matrix, game_values, baseline_value, sampling_adjustment_weights

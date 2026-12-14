"""Exceptions raised by the Selection estimators."""

from __future__ import annotations

__all__ = ["DegenerateSubgameError"]


class DegenerateSubgameError(ValueError):
    """Raised when a sub-game's budget is too small for its base approximator.

    For regression bases this means fewer coalitions than ``n_players + 1``, which
    leaves the weighted least-squares underdetermined; for adaptive (callable-path)
    bases it means a per-call budget below the base's minimum design size. The
    estimate would be meaningless, so it is not computed.
    """

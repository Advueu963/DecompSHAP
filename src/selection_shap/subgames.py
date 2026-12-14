"""Helpers shared by the sampling strategies to build and index reduced sub-games."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "all_subsets",
    "cached_evaluator",
    "eff_idx",
    "eff_idx_given_removed",
    "insert_forced_columns",
    "n_choose_k",
]


def eff_idx(i: int, j: int) -> int:
    """Map original player index *i* to its index in the (n-1)-player shifted game for *j*.

    Args:
        i: Original player index (must not equal *j*).
        j: The forced player that was stripped from the coalition.

    Returns:
        Effective index of player *i* in the reduced (n-1)-player game.
    """
    return i if i < j else i - 1


def eff_idx_given_removed(i: int, removed_players: list[int]) -> int:
    """Map original player index *i* to reduced index after removing ``removed_players``."""
    return i - sum(1 for r in removed_players if r < i)


def all_subsets(items: list[int]) -> list[tuple[int, ...]]:
    """Return all subsets of ``items`` as sorted tuples."""
    subsets: list[tuple[int, ...]] = []
    for r in range(len(items) + 1):
        subsets.extend(itertools.combinations(items, r))
    return subsets


def n_choose_k(n: int, k: int) -> int:
    """Compute binomial coefficient with out-of-range guard."""
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def cached_evaluator(
    game: Callable[[np.ndarray], np.ndarray]
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[bytes, float]]:
    """Return ``(ev, cache)`` where ``ev(matrix)`` evaluates ``game`` with caching.

    The returned ``cache`` maps a coalition's bytes to its (unshifted) game
    value; ``len(cache)`` is the number of distinct game evaluations performed.
    """
    cache: dict[bytes, float] = {}

    def ev(mat: np.ndarray) -> np.ndarray:
        mat = np.ascontiguousarray(mat.astype(np.uint8))
        out = np.empty(mat.shape[0], dtype=float)
        keys = [row.tobytes() for row in mat]
        todo: list[int] = []
        for r, key in enumerate(keys):
            cached = cache.get(key)
            if cached is None:
                todo.append(r)
            else:
                out[r] = cached
        if todo:
            vals = np.asarray(game(mat[todo]), dtype=float)
            for k, r in enumerate(todo):
                out[r] = vals[k]
                cache[keys[r]] = vals[k]
        return out

    return ev, cache


def insert_forced_columns(
    T: np.ndarray, forced_values: dict[int, int], n: int
) -> np.ndarray:
    """Expand a reduced ``(m, n_eff)`` matrix to ``(m, n)`` by inserting forced columns.

    The free (non-forced) columns are filled, in ascending original-index
    order, from ``T``; each ``p in forced_values`` is set to its fixed value.
    """
    m = T.shape[0]
    out = np.zeros((m, n), dtype=np.uint8)
    free = [p for p in range(n) if p not in forced_values]
    out[:, free] = T
    for p, val in forced_values.items():
        out[:, p] = val
    return out

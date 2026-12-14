"""Sampling-adjustment weights of the sub-games, built in log space.

The sub-games of the shared-sample strategies are solved on coalitions that their base
approximator did not draw itself, so the weights that undo the sampling distribution are
recomputed for each reduced batch. They are kept as logarithms because the linear
magnitude ``binom(n, s)`` overflows a float for games with more than about 1,000 players.
"""

from __future__ import annotations

import numpy as np

from shapiq.approximator.base import Approximator
from shapiq.approximator.montecarlo.base import MonteCarlo
from shapiq.approximator.regression.base import Regression
from shapiq.approximator.regression.oddshap import OddSHAP
from shapiq.utils.sets import log_binom

from .subgames import all_subsets, n_choose_k

__all__ = [
    "accepts_log_sampling_weights",
    "build_mc_log_sampling_adjustment_weights",
    "mc_log_weight_basis",
]


def mc_log_weight_basis(approx: Approximator) -> MonteCarlo | None:
    """Return the MonteCarlo whose stratification defines ``approx``'s log weights.

    A :class:`MonteCarlo` base consumes the sampling-adjustment weights itself;
    :class:`ProxySHAP` forwards them to its residual-adjustment approximator. In both
    cases the weights are built in log-space, since linear weights overflow to ``inf``
    at large ``n`` and would turn the log-space cancellation into ``NaN``.

    Returns:
        The MonteCarlo approximator, or ``None`` when ``approx`` does not consume
        MonteCarlo weights (a regression base, or ProxySHAP without a MonteCarlo
        adjustment).
    """
    if isinstance(approx, MonteCarlo):
        return approx
    adjustment = getattr(approx, "adjustment_method", None)
    if isinstance(adjustment, MonteCarlo):
        return adjustment
    return None


def accepts_log_sampling_weights(approx: Approximator) -> bool:
    """Whether ``approx.approximate_given`` consumes log-space sampling weights.

    The regression family (``KernelSHAP``/``LeverageSHAP``) and OddSHAP declare a
    ``sampling_weights_are_log`` keyword and take the sampler's log weights directly. That
    matters past ``n ~ 1030``, where the *linear* weights (``~binom(n, s)``) overflow to
    ``inf``: taking ``log`` at the callee is too late (``log(inf) == inf``), so the
    cancellation against the kernel weight yields ``nan`` and the least-squares solve fails.

    Bases without the keyword (e.g. :class:`PolySHAP`, the ShaplEIG readout) would swallow
    the flag via ``**kwargs`` and misread logs as linear weights, so they stay on the linear
    path, which is finite only below that width.
    """
    return isinstance(approx, (Regression, OddSHAP))


def build_mc_log_sampling_adjustment_weights(
    coalitions_matrix: np.ndarray,
    coalitions_counter: np.ndarray,
    interactions: list[tuple[int, ...]],
    *,
    stratify_coalition_size: bool,
    stratify_intersection: bool,
) -> np.ndarray | dict[tuple[int, ...], np.ndarray]:
    """Recompute MonteCarlo sampling-adjustment weights on a reduced batch, in log space.

    Mirrors the SHAP-IQ / SVARM / SVARM-IQ weighting of shapiq's ``MonteCarlo`` for a
    batch that was not drawn by the sub-game's own sampler. The weights are returned
    as logarithms so that ``binom(n_eff, s)`` is never converted to a float, which
    overflows for ``n_eff`` past ~1030: each ``1 / binom`` factor becomes
    ``-log_binom`` and each ``binom`` multiplier ``+log_binom``
    (see :func:`shapiq.utils.sets.log_binom`). Zero-counter rows (the prepended
    ``[empty, full]`` anchors) map to ``-inf`` and drop out once exponentiated downstream.
    Pass the result to ``approximate_given`` with ``sampling_weights_are_log=True``.

    Args:
        coalitions_matrix: Reduced coalition matrix ``(n_rows, n_eff)``.
        coalitions_counter: How often each row was sampled; ``0`` excludes a row.
        interactions: Interactions (in reduced indices) to build weights for; only
            used with intersection stratification.
        stratify_coalition_size: Whether the base stratifies by coalition size.
        stratify_intersection: Whether the base stratifies by intersection.

    Returns:
        One log weight per row, or with intersection stratification a dict mapping
        each interaction to its log-weight vector.
    """
    n_eff = coalitions_matrix.shape[1]
    coalition_sizes = np.sum(coalitions_matrix, axis=1).astype(int)

    # Infer whether a coalition size was sampled (vs. fully enumerated) from coverage.
    is_size_sampled = np.zeros(n_eff + 1, dtype=bool)
    for s in range(n_eff + 1):
        n_in_size = int(np.sum(coalition_sizes == s))
        n_all_size = n_choose_k(n_eff, s)
        if n_all_size <= 0:
            continue
        is_size_sampled[s] = n_in_size < n_all_size

    is_coalition_sampled = is_size_sampled[coalition_sizes]
    sampled_counts = coalitions_counter[is_coalition_sampled]
    n_samples = float(np.sum(sampled_counts)) if sampled_counts.size > 0 else 1.0

    # Estimate per-size sampling probabilities from observed sampled counts.
    sampling_size_probabilities = np.zeros(n_eff + 1, dtype=float)
    if n_samples > 0:
        for s in range(n_eff + 1):
            in_size_and_sampled = (coalition_sizes == s) & is_coalition_sampled
            if np.any(in_size_and_sampled):
                sampling_size_probabilities[s] = (
                    float(np.sum(coalitions_counter[in_size_and_sampled])) / n_samples
                )

    with np.errstate(divide="ignore"):
        log_counter = np.log(coalitions_counter.astype(float))

    if not stratify_coalition_size and not stratify_intersection:
        # SHAP-IQ: log_w = log(counter) - log(size_prob) + log_binom(n_eff, s) - log(n_helper).
        log_w = log_counter.copy()
        sampled = is_coalition_sampled
        if np.any(sampled):
            sizes = coalition_sizes[sampled]
            size_probs = np.maximum(sampling_size_probabilities[sizes], 1e-15)
            log_w[sampled] += (
                -np.log(size_probs)
                + log_binom(n_eff, sizes)
                - np.log(n_samples)
            )
        return log_w

    if stratify_coalition_size and not stratify_intersection:
        # SVARM: per size-stratum, log_w = log(counter) - log(stratum_n_samples)
        # + log_binom(n_eff, s) on sampled rows; non-sampled rows keep log(counter).
        log_w = log_counter.copy()
        for s in np.unique(coalition_sizes):
            in_stratum_and_sampled = (coalition_sizes == s) & is_coalition_sampled
            if not np.any(in_stratum_and_sampled):
                continue
            stratum_n_samples = float(
                np.sum(coalitions_counter[in_stratum_and_sampled])
            )
            log_w[in_stratum_and_sampled] += (
                log_binom(n_eff, int(s)) - np.log(max(stratum_n_samples, 1e-15))
            )
        return log_w

    if stratify_coalition_size and stratify_intersection:
        # SVARM-IQ: interaction-specific. log_w = log(counter)
        # + log_binom(n_eff - m, s - i) - log(stratum_n_samples) on sampled rows.
        interaction_log_weights: dict[tuple[int, ...], np.ndarray] = {}
        size_strata = np.unique(coalition_sizes)
        for interaction in interactions:
            log_w = log_counter.copy()
            interaction_binary = np.zeros(n_eff, dtype=int)
            interaction_binary[list(interaction)] = 1
            interaction_size = len(interaction)
            for intersection in all_subsets(list(interaction)):
                intersection_binary = np.zeros(n_eff, dtype=int)
                intersection_binary[list(intersection)] = 1
                in_intersection = np.prod(
                    coalitions_matrix * interaction_binary == intersection_binary,
                    axis=1,
                ).astype(bool)
                intersection_size = len(intersection)
                for size_stratum in size_strata:
                    in_stratum_and_sampled = (
                        in_intersection
                        & (coalition_sizes == size_stratum)
                        & is_coalition_sampled
                    )
                    if not np.any(in_stratum_and_sampled):
                        continue
                    stratum_n_samples = float(
                        np.sum(coalitions_counter[in_stratum_and_sampled])
                    )
                    log_w[in_stratum_and_sampled] += log_binom(
                        n_eff - interaction_size,
                        int(size_stratum) - intersection_size,
                    ) - np.log(max(stratum_n_samples, 1e-15))
            interaction_log_weights[interaction] = log_w
        return interaction_log_weights

    # Intersection-only stratification (used by none of the named variants). The
    # stratum probability is a sum of finite binomial ratios (each <= 1), accumulated in
    # linear space then logged — mirrors MonteCarlo._log_intersection_stratification.
    interaction_log_weights = {}
    for interaction in interactions:
        log_w = log_counter.copy()
        interaction_binary = np.zeros(n_eff, dtype=int)
        interaction_binary[list(interaction)] = 1
        interaction_size = len(interaction)
        for intersection in all_subsets(list(interaction)):
            intersection_binary = np.zeros(n_eff, dtype=int)
            intersection_binary[list(intersection)] = 1
            in_stratum_and_sampled = (
                np.prod(
                    coalitions_matrix * interaction_binary == intersection_binary,
                    axis=1,
                ).astype(bool)
                & is_coalition_sampled
            )
            if not np.any(in_stratum_and_sampled):
                continue
            intersection_size = len(intersection)
            stratum_probability = 0.0
            for s, p_s in enumerate(sampling_size_probabilities):
                if p_s <= 0:
                    continue
                stratum_probability += p_s * np.exp(
                    log_binom(n_eff - interaction_size, s - intersection_size)
                    - log_binom(n_eff, s)
                )
            log_stratum_prob = (
                np.log(stratum_probability) if stratum_probability > 0 else -np.inf
            )
            stratum_n_samples = float(
                np.sum(coalitions_counter[in_stratum_and_sampled])
            )
            sizes = coalition_sizes[in_stratum_and_sampled]
            log_w[in_stratum_and_sampled] += (
                log_stratum_prob
                - np.log(max(stratum_n_samples, 1e-15))
                - np.log(np.maximum(sampling_size_probabilities[sizes], 1e-15))
                + log_binom(n_eff, sizes)
            )
        interaction_log_weights[interaction] = log_w
    return interaction_log_weights

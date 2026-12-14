"""Central-GP variant of Selection-ShaplEIG (global GP sampling).

This module holds the torch/gpytorch-dependent building blocks of
:class:`~selection_shap.estimators.SelectionCentralShaplEIG`:

* :class:`ShaplEIGReadout` — a fixed-batch GP *readout* shim. It fits a Hamming
  GP on an externally-supplied ``(coalition, value)`` batch and returns
  posterior-mean Shapley values, **without** running any adaptive acquisition
  loop. Unlike KernelSHAP's WLS, the GP readout (``affine_posterior_mean``) is
  blind to the sampling distribution, so it can consume an adaptively-chosen
  batch and needs neither importance weights nor the ``n_players + 1``
  minimum-coalition guard.
* :class:`_ShaplEIGArchive` — a ShaplEIG subclass that runs the BED acquisition
  loop on the **full** ``n``-player game but returns the evaluated-coalition
  *archive* instead of the Shapley values. This is the single central,
  GP-chosen coalition sample that is then dispatched to every sub-game via the
  shared-sample given path.

The module is imported **lazily** (only inside ``SelectionCentralShaplEIG``), so
``import selection_shap`` never pulls in torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from shapiq.approximator.base import Approximator
from shapiq.interaction_values import InteractionValues

try:
    import torch

    from shapiq.approximator.shapleig import _shapley_math as sm
    from shapiq.approximator.shapleig._surrogate import HammingGP
    from shapiq.approximator.shapleig.shapleig import ShaplEIG
except ImportError as err:  # pragma: no cover - exercised only without the extra
    from shapiq.approximator.shapleig._error import _shapleig_import_error

    raise _shapleig_import_error from err

if TYPE_CHECKING:
    from collections.abc import Callable


def _dedup_rows(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop exact-duplicate coalition rows, keeping the first occurrence.

    ``_run_shifted_pair_given`` prepends ``[empty, full]`` anchor rows to each
    sub-game batch. When the central sample already contains ``{j}`` or
    ``N \\ {j}``, stripping the pivot column reproduces the empty/full anchor, so
    a duplicate row appears. Duplicate coalitions make the GP kernel singular, so
    we keep the first occurrence — which is the anchor (it carries the exact
    sub-game value), since anchors are prepended.

    Args:
        X: Binary coalition matrix ``(t, d)``.
        y: Values ``(t,)``.

    Returns:
        ``(X, y)`` restricted to unique rows, in the original order.
    """
    _uniq, first_idx = np.unique(X, axis=0, return_index=True)
    keep = np.sort(first_idx)
    return X[keep], y[keep]


class ShaplEIGReadout(Approximator):
    """Fixed-batch Hamming-GP readout of Shapley values (no acquisition loop).

    The sub-game solver for the central-GP Selection variant: the shared,
    GP-chosen central sample is dispatched per pivot by
    ``_run_shifted_pair_given``, and each ``(n-1)``-player half is read out here
    by fitting a fresh :class:`~shapiq.approximator.shapleig._surrogate.HammingGP`
    and returning its posterior-mean Shapley values via ``affine_posterior_mean``.

    Because the readout is blind to how the coalitions were chosen, it needs no
    ``sampling_adjustment_weights`` and has **no** ``n_players + 1`` degeneracy
    guard, which removes the callable path's low-budget floor. Rather than return a
    prior-dominated estimate, a starved half (fewer than ``min_coverage`` real,
    non-anchor observations) returns ``NaN`` Shapley values.
    """

    valid_indices: tuple[str, ...] = ("SV",)

    def __init__(
        self,
        n: int,
        *,
        random_state: int | None = None,
        min_coverage: int = 1,
        **_ignored: object,
    ) -> None:
        """Initialize the readout shim.

        Args:
            n: Number of players of the (sub-)game.
            random_state: Unused (the readout is deterministic given its batch);
                accepted for interface parity with the base-approximator factory.
            min_coverage: Minimum number of real (non-anchor) observations below
                which the readout returns ``NaN`` rather than a prior-dominated
                estimate.
            **_ignored: Absorbs any extra base-approximator kwargs.
        """
        super().__init__(
            n=n,
            max_order=1,
            index="SV",
            min_order=0,
            random_state=random_state,
        )
        self.min_coverage = int(min_coverage)

    def approximate(self, *_args: object, **_kwargs: object) -> InteractionValues:
        """Not supported: this shim is a fixed-batch readout only."""
        msg = (
            "ShaplEIGReadout is a fixed-batch readout; it has no adaptive "
            "sampling. Use approximate_given(coalitions, values)."
        )
        raise NotImplementedError(msg)

    def approximate_given(
        self,
        coalitions_matrix: np.ndarray,
        game_values: np.ndarray,
        sampling_adjustment_weights: np.ndarray | None = None,
        **_kwargs: object,
    ) -> InteractionValues:
        """Posterior-mean Shapley values of the game defined by the given batch.

        Args:
            coalitions_matrix: Binary coalition matrix ``(t, n)``; row 0 is the
                empty coalition (the caller prepends it).
            game_values: Values ``(t,)`` aligned with ``coalitions_matrix``.
            sampling_adjustment_weights: Ignored — the GP readout is blind to the
                sampling distribution.
            **_kwargs: Ignored (e.g. ``sampling_weights_are_log`` from the MC path).

        Returns:
            Order-1 ``InteractionValues`` (``index="SV"``): ``values[0]`` is the
            empty-coalition (baseline) value, ``values[1:]`` the Shapley values.
            When coverage is below ``min_coverage`` the Shapley values are ``NaN``.
        """
        X = np.asarray(coalitions_matrix)
        y = np.asarray(game_values, dtype=float).reshape(-1)
        baseline = float(y[0])  # row 0 = empty coalition anchor

        X, y = _dedup_rows(X, y)

        if self.n == 1:
            # A 1-player game's Shapley value is exactly v({0}) - v(∅), pinned by the
            # empty/full anchors. There are no non-anchor coalitions, so the coverage
            # guard below could never pass; return the closed-form value instead.
            full = X.sum(axis=1) == 1
            full_value = float(y[full][0]) if np.any(full) else baseline
            return self._interaction_values(np.array([full_value - baseline]), baseline)

        # Coverage guard: the empty and full coalitions are anchors the caller pins
        # exactly. With fewer than ``min_coverage`` other observations the GP posterior
        # mean is prior-dominated (shrunk toward a uniform split), so return NaN.
        n_anchors = int((X.sum(axis=1) == 0).any()) + int((X.sum(axis=1) == X.shape[1]).any())
        if X.shape[0] - n_anchors < self.min_coverage:
            return self._interaction_values(np.full(self.n, np.nan), baseline)

        X_t = torch.as_tensor(X, dtype=torch.float64)
        Y_t = torch.as_tensor(y, dtype=torch.float64).reshape(-1, 1)
        gp = HammingGP(X_t, Y_t)
        gp.fit()
        gp_tensors = gp.tensors()
        k_chol = sm.psd_chol(sm.noisy_train_kernel(gp_tensors))
        a_kzx = sm.a_kzw(gp_tensors.train_X, gp_tensors.lengthscales, gp_tensors.outputscale)
        shapley_values = sm.affine_posterior_mean(a_kzx, gp_tensors, k_chol).numpy()

        return self._interaction_values(shapley_values, baseline)

    def _interaction_values(
        self, shapley_values: np.ndarray, baseline: float
    ) -> InteractionValues:
        """Wrap posterior-mean Shapley values as order-1 ``InteractionValues``."""
        values = np.empty(self.n + 1)
        values[0] = baseline
        values[1:] = shapley_values
        interaction_lookup: dict[tuple[int, ...], int] = {(): 0}
        interaction_lookup |= {(i,): i + 1 for i in range(self.n)}
        return InteractionValues(
            values=values,
            index="SV",
            max_order=1,
            min_order=0,
            n_players=self.n,
            interaction_lookup=interaction_lookup,
            estimated=True,
            baseline_value=float(baseline),
            target_index="SV",
        )


class _ShaplEIGArchive(ShaplEIG):
    """ShaplEIG that returns the evaluated-coalition *archive* instead of SVs.

    Runs the exact BED acquisition loop of
    :meth:`ShaplEIG.approximate_with_variance` on the full ``n``-player game, but
    stops before the final Shapley-value readout and returns the archive of all
    evaluated coalitions and their values. That single central, GP-chosen sample
    is the shared batch :class:`SelectionCentralShaplEIG` dispatches to every
    sub-game.
    """

    def run_bed_archive(
        self,
        budget: int,
        game: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the BED loop and return the evaluated-coalition archive.

        Args:
            budget: Total number of game evaluations (initial design plus one per
                BED iteration). Must exceed ``initial_design_size``.
            game: The full ``n``-player game callable.

        Returns:
            ``(archive_X, archive_Y)`` with ``archive_X`` a ``(t, n)`` binary
            float64 matrix (``t == budget`` unless capped by the candidate set)
            containing the empty and full coalitions, and ``archive_Y`` the
            matching ``(t,)`` values.
        """
        if budget <= self.initial_design_size:
            msg = (
                f"Budget ({budget}) must exceed the initial design size "
                f"({self.initial_design_size})."
            )
            raise ValueError(msg)
        iterations = budget - self.initial_design_size

        if self._random_state is not None:
            torch.manual_seed(self._random_state)

        archive_X, candidate_set = self._generate_design()
        if candidate_set.shape[0] < iterations:
            iterations = candidate_set.shape[0]

        archive_Y = self._evaluate(game, archive_X)
        gp = self._surrogate(archive_X, archive_Y)
        cache = sm.ShaplEIGCache()

        best_idx: int | None = None
        for iteration_idx in range(iterations):
            refit = self._refit_scheduled(iteration_idx)
            if iteration_idx > 0:
                if refit and not self.warmstart:
                    gp = self._surrogate(archive_X, archive_Y)
                else:
                    gp.update_data(archive_X, archive_Y)
            if refit:
                gp.fit()

            utilities = self._eig(
                gp,
                cache,
                candidate_set,
                no_refit_step=(iteration_idx > 0 and not refit),
                prev_selected_idx=best_idx,
            )
            best_idx = int(torch.argmax(utilities))
            new_x = candidate_set[best_idx : best_idx + 1]
            new_y = self._evaluate(game, new_x)

            archive_X = torch.cat([archive_X, new_x], dim=0)
            archive_Y = torch.cat([archive_Y, new_y], dim=0)
            candidate_set = torch.cat([candidate_set[:best_idx], candidate_set[best_idx + 1 :]])

        return archive_X.numpy(), archive_Y.numpy().reshape(-1)

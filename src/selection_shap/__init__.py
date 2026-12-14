"""Selection (Decomp) estimators for Shapley and Banzhaf interaction indices."""

from __future__ import annotations

from .baselines import SelectedSHAPIQ, SelectedSVARMIQ
from .estimators import (
    ClusteredSelectionSHAPIQ,
    GlobalSelectionSHAPIQ,
    MaxSharingSelectionSHAPIQ,
    PerTargetSelectionSHAPIQ,
    SelectionCentralShaplEIG,
    SelectionKernelSHAP,
    SelectionLeverageSHAP,
    SelectionMonteCarlo,
    SelectionOddSHAP,
    SelectionPolySHAP,
    SelectionProxySHAP,
    SelectionShaplEIG,
    SelectionSVARM,
)
from .exceptions import DegenerateSubgameError
from .selection import SelectionSHAPIQ
from .strategies import SamplingStrategy

__all__ = [
    # Generic estimator and its sampling-strategy interface
    "SelectionSHAPIQ",
    "SamplingStrategy",
    "DegenerateSubgameError",
    # One subclass per sampling strategy
    "GlobalSelectionSHAPIQ",
    "PerTargetSelectionSHAPIQ",
    "MaxSharingSelectionSHAPIQ",
    "ClusteredSelectionSHAPIQ",
    # Named variants (fixed base approximator)
    "SelectionKernelSHAP",
    "SelectionLeverageSHAP",
    "SelectionSVARM",
    "SelectionMonteCarlo",
    "SelectionProxySHAP",
    "SelectionPolySHAP",
    "SelectionOddSHAP",
    "SelectionShaplEIG",
    "SelectionCentralShaplEIG",
    # Baselines restricted to the targets
    "SelectedSHAPIQ",
    "SelectedSVARMIQ",
]

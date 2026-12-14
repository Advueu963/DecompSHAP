"""Sampling strategies of the Selection estimators.

Each strategy is a class with one entry point, ``estimate(budget, game)``, that an
estimator calls from ``approximate``. :data:`STRATEGIES` maps the ``sampling_strategy``
names to the classes.
"""

from __future__ import annotations

from .base import Estimate, SamplingStrategy
from .callable import CallableStrategy
from .clustered import ClusteredStrategy
from .global_ import GlobalStrategy
from .gp_global import GPGlobalStrategy
from .max_sharing import MaxSharingStrategy
from .per_target import PerTargetStrategy
from .pivot import PivotStrategy

# Strategies selectable by name.
STRATEGIES: dict[str, type[SamplingStrategy]] = {
    strategy.name: strategy
    for strategy in (
        GlobalStrategy,
        PerTargetStrategy,
        MaxSharingStrategy,
        ClusteredStrategy,
        CallableStrategy,
    )
}

__all__ = [
    "STRATEGIES",
    "CallableStrategy",
    "ClusteredStrategy",
    "Estimate",
    "GPGlobalStrategy",
    "GlobalStrategy",
    "MaxSharingStrategy",
    "PerTargetStrategy",
    "PivotStrategy",
    "SamplingStrategy",
]

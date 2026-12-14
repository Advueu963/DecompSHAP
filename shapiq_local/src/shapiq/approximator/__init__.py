"""Algorithms for approximating Shapley values and interaction indices.

All approximators inherit from :class:`~shapiq.approximator.Approximator` and follow
a common interface: pass a :class:`~shapiq.Game` and a computational budget, and receive
:class:`~shapiq.interaction_values.InteractionValues` as output.
"""

from .base import Approximator
from .marginals import OwenSamplingSV, StratifiedSamplingSV
from .montecarlo import SHAPIQ, SVARM, SVARMIQ, UnbiasedKernelSHAP
from .permutation.sii import PermutationSamplingSII
from .permutation.stii import PermutationSamplingSTII
from .permutation.sv import PermutationSamplingSV
from .proxy import ProxySHAP, ProxySPEX, RegressionMSR
from .regression import (
    InconsistentKernelSHAPIQ,
    KernelSHAP,
    KernelSHAPIQ,
    OddSHAP,
    RegressionFBII,
    RegressionFSII,
    kADDSHAP,
)

try:
    from .sparse import SPEX
except ImportError as _e:

    class SPEX(Approximator):
        """Placeholder raised when the optional ``sparse`` extra is not installed."""

        _import_error = _e

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            """Raise an informative ImportError pointing to the missing extra."""
            msg = "SPEX requires the 'sparse' extra: pip install shapiq[sparse]"
            raise ImportError(msg) from self._import_error


# ShaplEIG is imported lazily (see ``__getattr__`` at the bottom of this module):
# pulling it in eagerly would import torch/gpytorch/botorch on every ``import
# shapiq``, which on macOS can crash a later lightgbm/xgboost fit in the same
# process (OpenMP/libomp conflict). Access ``shapiq.approximator.ShaplEIG`` (or
# ``shapiq.ShaplEIG``) to trigger the import only when ShaplEIG is actually used.


# contains all SV approximators
# (ShaplEIG is intentionally omitted here so this list never forces the torch
# import; it is available lazily via ``shapiq.approximator.ShaplEIG``.)
SV_APPROXIMATORS: list[Approximator.__class__] = [
    OwenSamplingSV,
    StratifiedSamplingSV,
    SVARM,
    UnbiasedKernelSHAP,
    PermutationSamplingSV,
    KernelSHAP,
    kADDSHAP,
    SPEX,
    RegressionMSR,
    ProxySPEX,
    OddSHAP,
]

# contains all SI approximators
SI_APPROXIMATORS: list[Approximator.__class__] = [
    PermutationSamplingSII,
    PermutationSamplingSTII,
    SHAPIQ,
    SVARMIQ,
    InconsistentKernelSHAPIQ,
    KernelSHAPIQ,
    RegressionFSII,
    SPEX,
    ProxySPEX,
    ProxySHAP,
]

# contains all approximators that can be used for SII
SII_APPROXIMATORS: list[Approximator.__class__] = [
    PermutationSamplingSII,
    KernelSHAPIQ,
    InconsistentKernelSHAPIQ,
    SVARMIQ,
    SHAPIQ,
    SPEX,
    ProxySPEX,
    ProxySHAP,
]


# contains all approximators that can be used for STII
STII_APPROXIMATORS: list[Approximator.__class__] = [
    PermutationSamplingSTII,
    KernelSHAPIQ,
    InconsistentKernelSHAPIQ,
    SVARMIQ,
    SHAPIQ,
    SPEX,
    ProxySPEX,
]

# contains all approximators that can be used for FSII
FSII_APPROXIMATORS: list[Approximator.__class__] = [
    RegressionFSII,
    KernelSHAPIQ,
    InconsistentKernelSHAPIQ,
    SVARMIQ,
    SHAPIQ,
    SPEX,
    ProxySPEX,
    ProxySHAP,
]

# contains all approximators that can be used for FBII
FBII_APPROXIMATORS: list[Approximator.__class__] = [RegressionFBII, SPEX, ProxySPEX, ProxySHAP]


__all__ = [
    "Approximator",
    "PermutationSamplingSII",
    "PermutationSamplingSTII",
    "PermutationSamplingSV",
    "StratifiedSamplingSV",
    "OwenSamplingSV",
    "KernelSHAP",
    "RegressionFSII",
    "RegressionFBII",
    "KernelSHAPIQ",
    "InconsistentKernelSHAPIQ",
    "ProxySPEX",
    "ProxySHAP",
    "RegressionMSR",
    "OddSHAP",
    "SHAPIQ",
    "SVARM",
    "SVARMIQ",
    "kADDSHAP",
    "SPEX",
    "ShaplEIG",
    "UnbiasedKernelSHAP",
    "SV_APPROXIMATORS",
    "SI_APPROXIMATORS",
    "SII_APPROXIMATORS",
    "STII_APPROXIMATORS",
    "FSII_APPROXIMATORS",
    "FBII_APPROXIMATORS",
]


def __getattr__(name: str) -> object:
    """Lazily resolve :class:`ShaplEIG` (PEP 562) to avoid an eager torch import.

    Importing ShaplEIG pulls in torch/gpytorch/botorch (the optional ``shapleig``
    extra). Doing so eagerly at ``import shapiq`` time can crash an unrelated
    lightgbm/xgboost fit later in the same process (an OpenMP/libomp conflict on
    macOS). Resolving it on first attribute access keeps torch out of processes
    that never use ShaplEIG, while still exposing ``shapiq.approximator.ShaplEIG``.
    """
    if name == "ShaplEIG":
        try:
            from .shapleig import ShaplEIG as _ShaplEIG
        except ImportError as _e:

            class _ShaplEIG(Approximator):  # type: ignore[no-redef]
                """Placeholder raised when the optional ``shapleig`` extra is missing."""

                _import_error = _e

                def __init__(self, *_args: object, **_kwargs: object) -> None:
                    """Raise an informative ImportError pointing to the missing extra."""
                    msg = "ShaplEIG requires the 'shapleig' extra: pip install shapiq[shapleig]"
                    raise ImportError(msg) from self._import_error

                def approximate(self, *_args: object, **_kwargs: object) -> object:
                    """Unreachable: ``__init__`` raises before any instance exists."""
                    raise self._import_error

        globals()["ShaplEIG"] = _ShaplEIG  # cache so later lookups skip __getattr__
        return _ShaplEIG
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)

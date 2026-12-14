"""Method styling and summary loading shared by the accuracy-figure scripts.

A library, not a script: it holds the colour, label, draw-order and sampling-strategy
tables of the methods in the budget-vs-NMSE benchmarks, and reads the flat
``summary.csv`` that ``aggregate_budget_mse.py`` writes into per-game frames.

A method id may carry a sampling-strategy tag, ``<method>@<strategy>``; an id without a
tag is the ``global`` strategy. Colour encodes the base method: the Selection
estimators take a vivid palette, the joint baselines are grey and told apart by their
line style.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import pandas as pd
import scienceplots  # noqa: F401  (registers the 'science' style)

# Applied on import, so every script that uses this library draws on the same base style.
plt.style.use(["science", "no-latex"])

_STRATEGY_SEP = "@"

STRATEGY_ORDER: list[str] = ["global", "per_target", "max_sharing", "clustered"]
STRATEGY_LABELS: dict[str, str] = {
    "global": "Global",
    "per_target": "Per-target",
    "max_sharing": "Max-sharing",
    "clustered": "Clustered",
}

# Sampling strategy each Selection estimator is drawn with: the one with the lowest
# geometric-mean NMSE on the order-2 benchmark. ``compute_best_strategy.py`` recomputes
# that ranking and, with ``--check``, verifies this table. Methods absent here are
# drawn at ``global``.
BEST_STRATEGY: dict[str, str] = {
    "SelectionKernelSHAP-set": "per_target",
    "SelectionLeverageSHAP-set": "per_target",
    "SelectionSVARM-set": "clustered",
    "SelectionMonteCarlo-set": "per_target",
    "SelectionProxySHAP-set": "global",
    "SelectionPolySHAP-deg3-set": "clustered",
    # OddSHAP needs paired coalitions, so it has no global variant: its untagged id
    # already samples per target.
    "SelectionOddSHAP-set": "per_target",
}

# Joint baselines: (colour, line style), drawn without markers.
BASELINE_STYLES: dict[str, tuple[str, object]] = {
    "KernelSHAPIQ": ("#000000", "-"),
    "SHAPIQ": ("#555555", "--"),
    "SVARMIQ": ("#555555", "-."),
    "ProxySHAP": ("#999999", ":"),
    "ProxySPEX": ("#999999", (0, (3, 1, 1, 1))),
}

# Selection estimators: one colour per base method, shared by all its sampling
# strategies and by every figure. The hues lie in one lightness band and above a chroma
# floor, so none of them reads as grey next to the baselines. The four methods of the
# main figure take the hues that stay pairwise distinct where lines cross, also under
# simulated protan and deutan vision. The appendix-only methods take the remaining hues,
# assigned by where their curves run: orange (close to red and amber) to ShaplEIG, which
# is drawn only up to 500 evaluations, and violet (close to blue) to MonteCarlo, whose
# curve lies well above KernelSHAP's.
SIQ_COLORS: dict[str, str] = {
    # main figure
    "SelectionKernelSHAP-set": "#257DE0",  # blue
    "SelectionLeverageSHAP-set": "#EC4647",  # red
    "SelectionProxySHAP-set": "#00B894",  # aqua
    "SelectionOddSHAP-set": "#F2A600",  # amber
    # appendix only
    "SelectionCentralShaplEIG-set": "#F47230",  # orange
    "SelectionSVARM-set": "#008A17",  # green
    "SelectionMonteCarlo-set": "#6A4CE2",  # violet
    "SelectionPolySHAP-deg3-set": "#EE7FAC",  # magenta
    # in SKIP_METHODS
    "SelectionShaplEIG-set": "#00CED1",  # turquoise
}

# Methods whose rows are in the summaries but are not drawn as curves of their own.
SKIP_METHODS: set[str] = {
    # SHAP-IQ / SVARM-IQ restricted to the targets return the estimates of SHAPIQ /
    # SVARMIQ; they are run for the runtime and memory figure only.
    "SelectedSHAPIQ",
    "SelectedSVARMIQ",
    # With paired sampling, degree-2 PolySHAP coincides with KernelSHAP / LeverageSHAP.
    "SelectionPolySHAP-deg2-set",
    # The ShaplEIG variant with one independent Gaussian process per sub-game. It has
    # per-target semantics although its id carries no strategy tag, so only the
    # strategy ablation draws it, as the per-target counterpart of the central-GP
    # variant (SelectionCentralShaplEIG-set), which is the ShaplEIG of all other figures.
    "SelectionShaplEIG-set",
}

# Display names. The Selection estimators are labelled ``Decomp-<base method>``; the
# baselines keep the names of their shapiq implementations.
METHOD_LABELS: dict[str, str] = {
    "SelectionKernelSHAP-set": "Decomp-KernelSHAP [our]",
    "SelectionLeverageSHAP-set": "Decomp-LeverageSHAP [our]",
    "SelectionSVARM-set": "Decomp-SVARM [our]",
    "SelectionMonteCarlo-set": "Decomp-MonteCarlo [our]",
    "SelectionProxySHAP-set": "Decomp-RegressionMSR [our]",
    "SelectionPolySHAP-deg3-set": "Decomp-PolySHAP-deg3 [our]",
    "SelectionOddSHAP-set": "Decomp-OddSHAP [our]",
    "SelectionShaplEIG-set": "Decomp-ShaplEIG (callable) [our]",
    "SelectionCentralShaplEIG-set": "Decomp-ShaplEIG [our]",
    "KernelSHAPIQ": "KernelSHAPIQ",
    "SHAPIQ": "SHAPIQ",
    "SVARMIQ": "SVARMIQ",
    "ProxySHAP": "ProxySHAP",
    "ProxySPEX": "ProxySPEX",
}

# Draw order of the Selection estimators (a higher value is drawn on top); the grey
# baselines lie behind all of them.
METHOD_ZORDER: dict[str, float] = {
    "SelectionPolySHAP-deg3-set": 6.0,
    "SelectionLeverageSHAP-set": 5.0,
    "SelectionProxySHAP-set": 4.0,
    "SelectionOddSHAP-set": 3.0,
    "SelectionCentralShaplEIG-set": 2.6,
    "SelectionShaplEIG-set": 2.5,
    "SelectionSVARM-set": 2.0,
    "SelectionMonteCarlo-set": 1.0,
    "SelectionKernelSHAP-set": 0.5,
}
_BASELINE_ZORDER = 0.2

# Legend order: the Selection estimators first, then the baselines.
METHOD_ORDER: list[str] = [
    "SelectionKernelSHAP-set",
    "SelectionLeverageSHAP-set",
    "SelectionSVARM-set",
    "SelectionMonteCarlo-set",
    "SelectionProxySHAP-set",
    "SelectionPolySHAP-deg3-set",
    "SelectionOddSHAP-set",
    "SelectionShaplEIG-set",
    "SelectionCentralShaplEIG-set",
    "KernelSHAPIQ",
    "SHAPIQ",
    "SVARMIQ",
    "ProxySHAP",
    "ProxySPEX",
]


def method_zorder(base: str) -> float:
    """Return the draw order of a base method (baselines lie behind the estimators)."""
    if base in METHOD_ZORDER:
        return METHOD_ZORDER[base]
    return _BASELINE_ZORDER if base in BASELINE_STYLES else 1.0


def parse_method_id(method_id: str) -> tuple[str, str]:
    """Split a method id into ``(base_method, sampling_strategy)``.

    An id without an ``@strategy`` suffix maps to the ``"global"`` strategy.
    """
    if _STRATEGY_SEP in method_id:
        base, strategy = method_id.split(_STRATEGY_SEP, 1)
        return base, strategy
    return method_id, "global"


class GameData(NamedTuple):
    """The summary rows of one game.

    Attributes:
        game_name: Game id as written by the benchmark.
        n_players: Number of players.
        n_samples: Largest ``n_samples`` over the rows of the game, the number of
            explained instances behind its best-covered curve.
        df: The summary rows of this game.
    """

    game_name: str
    n_players: int
    n_samples: int
    df: pd.DataFrame


def games_from_frame(
    df_all: pd.DataFrame,
    game_whitelist: list[str] | None,
    *,
    source: str = "<dataframe>",
) -> list[GameData]:
    """Split flat summary rows into one :class:`GameData` per game.

    Args:
        df_all: Summary rows with the columns written by ``aggregate_budget_mse.py``.
        game_whitelist: Games to keep; ``None`` keeps all.
        source: Origin of ``df_all``, named in the error message.

    Returns:
        The games, sorted by number of players.

    Raises:
        ValueError: If a required column is missing.
    """
    missing = {"game", "n_samples", "n_players"} - set(df_all.columns)
    if missing:
        raise ValueError(
            f"Columns {sorted(missing)} not found in {source}; "
            "write the summary with experiments/plot/aggregate_budget_mse.py."
        )
    games: list[GameData] = []
    for game_name, df_game in df_all.groupby("game"):
        if game_whitelist is not None and game_name not in game_whitelist:
            continue
        games.append(
            GameData(
                game_name=str(game_name),
                n_players=int(df_game["n_players"].max()),
                n_samples=int(df_game["n_samples"].max()),
                df=df_game.reset_index(drop=True),
            )
        )
    games.sort(key=lambda g: g.n_players)
    return games


def read_summary(summary_csv: Path) -> pd.DataFrame:
    """Read a flat ``summary.csv`` written by ``aggregate_budget_mse.py``.

    Raises:
        FileNotFoundError: If ``summary_csv`` does not exist.
    """
    if not summary_csv.exists():
        raise FileNotFoundError(
            f"Summary not found: {summary_csv}. "
            "Write it with experiments/plot/aggregate_budget_mse.py."
        )
    return pd.read_csv(summary_csv)


def load_games_from_csv(summary_csv: Path, game_whitelist: list[str] | None) -> list[GameData]:
    """Read a flat ``summary.csv`` and split it into one :class:`GameData` per game.

    Args:
        summary_csv: Summary written by ``aggregate_budget_mse.py``.
        game_whitelist: Games to keep; ``None`` keeps all.

    Returns:
        The games, sorted by number of players.
    """
    return games_from_frame(read_summary(summary_csv), game_whitelist, source=str(summary_csv))

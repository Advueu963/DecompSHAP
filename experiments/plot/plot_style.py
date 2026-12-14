"""Typography and stroke width shared by all figure scripts.

The figures are set in Fira Sans, which has to be installed on the system; without it
matplotlib warns and falls back to its default font.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

FONT = "Fira Sans"
W_THIN = 300  # tick labels
W_REGULAR = "normal"  # titles
W_SEMIBOLD = "semibold"  # axis labels
W_BOLD = "bold"  # legends

# Stroke width (pt) of the data curves and of the legend handles that stand for them.
# Reference strokes (parity lines, guides, background curves) are drawn thinner so that
# they recede behind the data.
LINE_WIDTH: float = 2.0


def _register_fira_sans() -> None:
    """Register the installed Fira Sans files if matplotlib does not know the family.

    Matplotlib caches its font list, so a font installed after the cache was built is
    not found until the cache is rebuilt.
    """
    if any(entry.name == FONT for entry in font_manager.fontManager.ttflist):
        return
    font_dirs = [
        *font_manager.OSXFontDirectories,
        *font_manager.X11FontDirectories,
        *font_manager.MSUserFontDirectories,
    ]
    for path in sorted(font_manager.findSystemFonts(fontpaths=font_dirs)):
        if Path(path).name.startswith("FiraSans-"):
            font_manager.fontManager.addfont(path)


_register_fira_sans()


def setup_fonts() -> None:
    """Set Fira Sans as the global matplotlib font family."""
    mpl.rcParams["font.family"] = FONT


def apply_tick_style(*axes, tick_label_fontsize: float | None = None) -> None:
    """Set the major tick labels of ``axes`` in Fira Sans at the tick weight.

    Call it just before ``fig.savefig()``, once the tick labels exist.

    Args:
        *axes: Matplotlib axes whose tick labels are styled.
        tick_label_fontsize: Optional font size for the x- and y-tick labels.
    """
    for ax in axes:
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(FONT)
            label.set_fontweight(W_THIN)
            if tick_label_fontsize is not None:
                label.set_fontsize(tick_label_fontsize)

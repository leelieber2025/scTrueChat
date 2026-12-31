from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import wraps

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_hex

# CellChat ``scPalette``
CELL_PALETTE: list[str] = [
    "#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#F29403", "#F781BF", "#BC9DCC",
    "#A65628", "#54B0E4", "#222F75", "#1B9E77", "#B2DF8A", "#E3BE00", "#FB9A99",
    "#E7298A", "#910241", "#00CDD1", "#A6CEE3", "#CE1261", "#5E4FA2", "#8CA77B",
    "#00441B", "#DEDC00", "#DCF0B9", "#8DD3C7", "#999999",
]  # fmt: skip

# Condition A / decreased, condition B / increased (CellChat differential colors)
COND_COLORS = ("#2166AC", "#B2182B")
DIFF_CMAP = LinearSegmentedColormap.from_list(
    "sctruechat_diff", [COND_COLORS[0], "#F7F7F7", COND_COLORS[1]]
)

INK = "#222222"
MUTED = "#7F7F7F"
GRID = "#E6E6E6"

_FONTS = [
    f
    for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
    if f in set(font_manager.get_font_names())
]
_RC = {
    "font.family": _FONTS,
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.6,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "legend.title_fontsize": 8,
    "figure.dpi": 150,
}


def pub_style(func: Callable) -> Callable:
    """Run a plotting function under the package style without touching global rcParams."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_RC):
            return func(*args, **kwargs)

    return wrapper


def get_palette(
    labels: Sequence[str],
    palette: dict[str, str] | list[str] | None = None,
) -> dict[str, str]:
    """Map labels to colors, interpolating when there are more labels than colors."""
    n = len(labels)
    colors = palette if isinstance(palette, list) else CELL_PALETTE
    if n > len(colors):
        ramp = LinearSegmentedColormap.from_list("cells", colors)
        colors = [to_hex(ramp(i / (n - 1))) for i in range(n)]
    mapping = dict(zip(labels, colors))
    if isinstance(palette, dict):
        mapping.update({k: v for k, v in palette.items() if k in mapping})
    return mapping


def text_width(labels: Sequence[str], fontsize: float = 8) -> float:
    """Approximate width in inches of the longest label."""
    return max((len(str(s)) for s in labels), default=0) * fontsize * 0.56 / 72

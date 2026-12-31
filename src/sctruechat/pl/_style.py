from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import wraps

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Colormap, LinearSegmentedColormap, to_hex

INK = "#222222"
MUTED = "#7F7F7F"
GRID = "#E6E6E6"

_FONTS = [
    f
    for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
    if f in set(font_manager.get_font_names())
] or ["DejaVu Sans"]
_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": _FONTS,
    "font.size": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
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


@dataclass(frozen=True)
class Style:
    """Colors of all plots. ``cond`` is condition A / decreased and condition B / increased."""

    cells: tuple[str, ...]
    cond: tuple[str, str]
    mid: tuple[str, str]  # broad amplification, focused attenuation
    heat: str | Colormap
    outgoing: str | Colormap
    incoming: str | Colormap
    overall: str | Colormap
    bubble: str | Colormap
    feature: str | Colormap

    @property
    def diff(self) -> Colormap:
        return _ramp(self.cond[0], "#F7F7F7", self.cond[1])


def _ramp(*colors: str) -> Colormap:
    return LinearSegmentedColormap.from_list("sctruechat", colors)


# The journal palettes have 10 colors, some of them nearly identical. They are ordered so that
# the first cell types differ most, and extended with lighter and darker shades.
STYLES: dict[str, Style] = {
    # CellChat ``scPalette``
    "cellchat": Style(
        cells=(
            "#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#F29403", "#F781BF", "#BC9DCC",
            "#A65628", "#54B0E4", "#222F75", "#1B9E77", "#B2DF8A", "#E3BE00", "#FB9A99",
            "#E7298A", "#910241", "#00CDD1", "#A6CEE3", "#CE1261", "#5E4FA2", "#8CA77B",
            "#00441B", "#DEDC00", "#DCF0B9", "#8DD3C7", "#999999",
        ),
        cond=("#2166AC", "#B2182B"),
        mid=("#E08214", "#1B9E77"),
        heat="Reds", outgoing="BuGn", incoming="GnBu", overall="OrRd", bubble="Spectral_r",
        feature="magma_r",
    ),  # fmt: skip
    # ggsci ``npg`` (Nature Publishing Group)
    "nature": Style(
        cells=(
            "#E64B35", "#00A087", "#3C5488", "#7E6148", "#F39B7F", "#4DBBD5", "#8491B4",
            "#91D1C2", "#B09C85", "#DC0000", "#963122", "#5E887E", "#006858", "#565E75",
            "#327A8A", "#EE8080", "#273758", "#523F2F", "#8F0000", "#9E6553",
        ),
        cond=("#3C5488", "#E64B35"),
        mid=("#F39B7F", "#00A087"),
        heat=_ramp("#FDF3F0", "#F39B7F", "#E64B35", "#8E1B0E"),
        outgoing=_ramp("#EFF8F6", "#91D1C2", "#00A087", "#00493E"),
        incoming=_ramp("#EEF1F7", "#8491B4", "#3C5488", "#1B2844"),
        overall=_ramp("#FAF5EE", "#D9BC94", "#7E6148", "#3F2F22"),
        bubble=_ramp("#3C5488", "#4DBBD5", "#F3E9D2", "#F39B7F", "#DC0000"),
        feature=_ramp("#F3F3F3", "#4DBBD5", "#3C5488", "#1B2844"),
    ),  # fmt: skip
    # ggsci ``aaas`` (American Association for the Advancement of Science)
    "science": Style(
        cells=(
            "#3B4992", "#EE0000", "#008B45", "#A20056", "#808180", "#008280", "#631879",
            "#BB0021", "#DD8090", "#80C5A2", "#B18CBC", "#7A0015", "#005A2D", "#C0C0C0",
            "#690038", "#80C0C0", "#005453", "#535453", "#262F5F", "#9DA4C8",
        ),
        cond=("#3B4992", "#BB0021"),
        mid=("#E58A00", "#008B45"),
        heat=_ramp("#FCF0F1", "#EE8A8A", "#D4101A", "#6B0013"),
        outgoing=_ramp("#EEF7F1", "#80C5A2", "#008B45", "#00401F"),
        incoming=_ramp("#F0F1F8", "#9DA4C8", "#3B4992", "#191F45"),
        overall=_ramp("#F6EFF7", "#B18CBC", "#631879", "#2C0A37"),
        bubble=_ramp("#3B4992", "#6FB1B3", "#F4EFD9", "#EE7A5A", "#BB0021"),
        feature=_ramp("#F3F3F3", "#B18CBC", "#631879", "#240830"),
    ),  # fmt: skip
    # Cell has no published palette; designed for this package
    "cell": Style(
        cells=(
            "#1F6FA8", "#E9B44C", "#C73E5A", "#2A9D8F", "#8C5A3C", "#8FB548", "#E2703A",
            "#DE8FB5", "#7B5EA7", "#6DB5D9", "#F0B89C", "#5D762F", "#BDAED3", "#905D76",
            "#94CEC7", "#81283B", "#1B665D", "#977531", "#47768D", "#503D6D",
        ),
        cond=("#1F6FA8", "#C73E5A"),
        mid=("#E9B44C", "#2A9D8F"),
        heat=_ramp("#FDF4EE", "#F0B089", "#E2703A", "#82350F"),
        outgoing=_ramp("#EEF8F7", "#94CEC7", "#2A9D8F", "#0F4841"),
        incoming=_ramp("#EEF5FA", "#8FC3DF", "#1F6FA8", "#0D3552"),
        overall=_ramp("#F4F0F8", "#BDAED3", "#7B5EA7", "#38264F"),
        bubble=_ramp("#1F6FA8", "#6DB5D9", "#F7EFD8", "#E9A04C", "#C73E5A"),
        feature=_ramp("#F3F3F3", "#F0C27A", "#C73E5A", "#4A1230"),
    ),  # fmt: skip
}
_active = STYLES["cellchat"]


def set_style(name: str = "cellchat") -> None:
    """Set the colors of all following plots.

    Covers cell types, the two conditions, differential and sequential color maps. Arguments
    such as ``palette``, ``colors`` and ``cmap`` still override it in single plots.

    Parameters
    ----------
    name
        - ``"cellchat"``: CellChat colors (default).
        - ``"nature"``: based on the NPG palette of ``ggsci``.
        - ``"science"``: based on the AAAS palette of ``ggsci``.
        - ``"cell"``: a softer palette designed for this package; Cell publishes none.
    """
    global _active
    if name not in STYLES:
        raise ValueError(f"Unknown style {name!r}. Choose from {sorted(STYLES)}.")
    _active = STYLES[name]


def current_style() -> Style:
    return _active


def pub_style(func: Callable) -> Callable:
    """Run a plotting function under the package style without touching global rcParams."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_RC):
            return func(*args, **kwargs)

    return wrapper


def save_fig(
    fig_or_ax: plt.Figure | plt.Axes,
    path: str,
    *,
    dpi: int = 300,
    bbox_inches: str = "tight",
    **kwargs,
) -> None:
    """Save a Figure or Axes to PDF, SVG, EPS, or PNG with editable Arial text."""
    fig = fig_or_ax.figure if isinstance(fig_or_ax, plt.Axes) else fig_or_ax
    with plt.rc_context(_RC):
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, **kwargs)


def get_palette(
    labels: Sequence[str],
    palette: dict[str, str] | list[str] | None = None,
) -> dict[str, str]:
    """Map labels to colors, interpolating when there are more labels than colors."""
    n = len(labels)
    colors = palette if isinstance(palette, list) else _active.cells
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

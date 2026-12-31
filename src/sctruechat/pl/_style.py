from __future__ import annotations

import matplotlib.pyplot as plt

# Nature Publishing Group (NPG) + Paul Tol muted high-contrast palette (20 colors)
NPG_PALETTE: list[str] = [
    "#E64B35",  # vermilion
    "#4DBBD5",  # sky cyan
    "#00A087",  # teal
    "#3C5488",  # deep navy
    "#F39B7F",  # salmon
    "#8491B4",  # slate blue
    "#91D1C2",  # mint
    "#DC0000",  # crimson
    "#7E6148",  # umber
    "#B09C85",  # sand
    "#E69F00",  # amber
    "#56B4E9",  # light blue
    "#009E73",  # emerald
    "#CC79A7",  # orchid
    "#6A3D9A",  # purple
    "#CAB2D6",  # lavender
    "#B15928",  # sienna
    "#1F78B4",  # steel blue
    "#33A02C",  # forest green
    "#FB9A99",  # rose
]

COND_COLORS = ("#3C5488", "#E64B35")  # Condition A (navy), Condition B (vermilion)


def get_cell_palette(
    labels: list[str],
    palette: dict[str, str] | list[str] | None = None,
) -> dict[str, str]:
    """Return a consistent discrete color mapping for cell types or pathways."""
    if isinstance(palette, dict):
        return {
            lab: palette.get(lab, NPG_PALETTE[i % len(NPG_PALETTE)])
            for i, lab in enumerate(labels)
        }
    colors = list(palette) if palette is not None else NPG_PALETTE
    return {lab: colors[i % len(colors)] for i, lab in enumerate(labels)}


def apply_pub_style(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    """Apply clean publication-grade axes styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#374151")
    ax.spines["bottom"].set_color("#374151")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors="#1F2937", width=0.8, length=3.5)
    if grid_axis is not None:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.5, color="#E5E7EB", alpha=0.85)
        ax.set_axisbelow(True)

from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch

from ._style import get_cell_palette


def _extract_pw_df(data: pd.DataFrame | ad.AnnData, key: str) -> pd.DataFrame:
    if isinstance(data, ad.AnnData):
        return data.uns[key]["pathway_res"].copy()
    return data.copy()


def circle_plot(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathway: str | None = None,
    score_col: str = "pathway_score",
    top_edges: int = 35,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] = (7.2, 7.2),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Publication-grade CellChat ``netVisual_circle`` circular network plot.

    Features proportional node sizes (total signaling degree), smooth Bezier
    directed edges colored by sender with scaled width/opacity, circular
    autocrine loops, non-overlapping radial labels, and an edge-weight legend.
    """
    df = _extract_pw_df(data, key)
    if pathway is not None:
        df = df[df["pathway_name"] == pathway]
    if df.empty:
        raise ValueError(f"No edges found for pathway={pathway!r}.")

    agg = df.groupby(["source", "target"], observed=True)[score_col].sum().reset_index()
    agg = agg[agg[score_col] > 0].nlargest(top_edges, score_col)
    if agg.empty:
        raise ValueError("No positive-weight edges to plot.")

    nodes = sorted(set(agg["source"].astype(str)) | set(agg["target"].astype(str)))
    n = len(nodes)
    # Offset by pi/n so no label sits dead-vertical at 90 deg under the title
    start_ang = np.pi / 2 - np.pi / max(n, 2)
    angles = np.linspace(start_ang, start_ang - 2 * np.pi, n, endpoint=False)
    radius = 1.0
    pos = {node: (radius * np.cos(a), radius * np.sin(a)) for node, a in zip(nodes, angles)}
    angle_map = dict(zip(nodes, angles))

    # Node total strength (outgoing + incoming) for node sizing
    strength = {node: 0.0 for node in nodes}
    for row in agg.itertuples(index=False):
        w = float(getattr(row, score_col))
        strength[str(row.source)] += w
        strength[str(row.target)] += w
    max_s = max(max(strength.values()), 1e-6)
    max_w = max(float(agg[score_col].max()), 1e-6)

    node_colors = get_cell_palette(nodes, palette)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, dpi=150)

    # Draw edges (weakest first so strongest sit on top)
    agg_sorted = agg.sort_values(score_col, ascending=True)
    for row in agg_sorted.itertuples(index=False):
        src, tgt = str(row.source), str(row.target)
        w_raw = float(getattr(row, score_col))
        w = w_raw / max_w
        x0, y0 = pos[src]
        x1, y1 = pos[tgt]
        color = node_colors[src]

        if src == tgt:
            # Clean circular autocrine loop placed radially outside the node
            ang = angle_map[src]
            loop_r = 0.085 + 0.045 * w
            cx = (radius + loop_r * 0.95) * np.cos(ang)
            cy = (radius + loop_r * 0.95) * np.sin(ang)
            loop = Circle(
                (cx, cy),
                radius=loop_r,
                fill=False,
                edgecolor=color,
                linewidth=0.9 + 2.4 * w,
                alpha=0.45 + 0.50 * w,
                zorder=2,
            )
            ax.add_patch(loop)
        else:
            arrow = FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                connectionstyle="arc3,rad=0.22",
                arrowstyle="-|>,head_length=5.5,head_width=3.2",
                color=color,
                alpha=0.28 + 0.62 * w,
                linewidth=0.65 + 3.4 * w,
                shrinkA=11,
                shrinkB=12,
                zorder=3,
            )
            ax.add_patch(arrow)

    # Draw nodes with crisp white halo
    for node in nodes:
        x, y = pos[node]
        nsize = 140 + 340 * (strength[node] / max_s)
        ax.scatter(
            [x],
            [y],
            s=nsize + 70,
            color="white",
            edgecolors="none",
            zorder=4,
        )
        ax.scatter(
            [x],
            [y],
            s=nsize,
            color=node_colors[node],
            edgecolors="#1F2937",
            linewidths=1.0,
            zorder=5,
        )

        # Outward radial label with clean orientation
        ang = angle_map[node]
        lx, ly = 1.24 * np.cos(ang), 1.24 * np.sin(ang)
        deg = float(np.degrees(ang)) % 360.0
        if 90.0 < deg < 270.0:
            rot = deg - 180.0
            ha = "right"
        else:
            rot = deg
            ha = "left"
        ax.text(
            lx,
            ly,
            node,
            ha=ha,
            va="center",
            rotation=rot,
            rotation_mode="anchor",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
            zorder=6,
        )

    # Edge-weight legend
    w_levels = [0.25, 0.60, 1.00]
    handles = [
        Line2D(
            [0],
            [0],
            color="#374151",
            lw=0.65 + 3.4 * lv,
            alpha=0.28 + 0.62 * lv,
            label=f"{lv * max_w:.2f}",
        )
        for lv in w_levels
    ]
    ax.legend(
        handles=handles,
        title="Edge weight",
        title_fontsize=8,
        fontsize=7.5,
        loc="lower right",
        frameon=False,
    )

    ax.set_xlim(-1.68, 1.68)
    ax.set_ylim(-1.68, 1.68)
    ax.set_aspect("equal")
    ax.axis("off")
    title = "Signaling Communication Network" if pathway is None else f"{pathway} Signaling Network"
    ax.set_title(title, fontsize=11, fontweight="bold", color="#111827", pad=16)
    return ax


def chord_plot(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathway: str | None = None,
    score_col: str = "pathway_score",
    top_edges: int = 40,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] = (7.2, 7.2),
) -> plt.Figure:
    """Publication-grade CellChat ``netVisual_chord_cell`` chord diagram via ``pycirclize``.

    Renders proportional cell-type sector arcs with directional ribbons colored
    by sender cell type and outward-facing radial labels.
    """
    try:
        from pycirclize import Circos
    except ImportError as exc:
        raise ImportError(
            "Install 'pycirclize' to render chord diagrams, or use `sctruechat.pl.circle_plot`."
        ) from exc

    df = _extract_pw_df(data, key)
    if pathway is not None:
        df = df[df["pathway_name"] == pathway]
    if df.empty:
        raise ValueError(f"No edges found for pathway={pathway!r}.")

    agg = df.groupby(["source", "target"], observed=True)[score_col].sum().reset_index()
    agg = agg[agg[score_col] > 0].nlargest(top_edges, score_col)
    if agg.empty:
        raise ValueError("No positive-weight edges to plot.")

    nodes = sorted(set(agg["source"].astype(str)) | set(agg["target"].astype(str)))
    mat = pd.DataFrame(0.0, index=nodes, columns=nodes)
    for row in agg.itertuples(index=False):
        mat.loc[str(row.source), str(row.target)] = float(getattr(row, score_col))

    node_colors = get_cell_palette(nodes, palette)
    circos = Circos.initialize_from_matrix(
        mat,
        space=4,
        r_lim=(90, 98),
        cmap=node_colors,
        label_kws=dict(r=102, size=8.5, orientation="vertical", color="#111827"),
        link_kws=dict(direction=1, ec="#FFFFFF", lw=0.4, alpha=0.72),
    )
    fig = circos.plotfig(figsize=figsize, dpi=150)
    title = "Signaling Chord Diagram" if pathway is None else f"{pathway} Signaling Chord Diagram"
    fig.suptitle(title, fontsize=11, fontweight="bold", color="#111827", y=0.98)
    return fig

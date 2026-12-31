from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch

from ._data import cell_types, edge_matrix, edge_table, get_table, subset
from ._style import COND_COLORS, INK, MUTED, get_palette, pub_style

_EDGE_WIDTH = 4.0  # points, at maximum weight


def _width(w: float) -> float:
    return 0.4 + _EDGE_WIDTH * w


def _node_sizes(strength: pd.Series) -> pd.Series:
    """Node diameters in points; area scales with signaling strength."""
    return 7.0 + 13.0 * np.sqrt(strength / max(float(strength.max()), 1e-12))


def _arrow(ax, start, end, color, w, shrink_a, shrink_b, *, rad=0.0, zorder=2.0) -> None:
    lw = _width(w)
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle=f"simple,tail_width={lw},head_width={lw + 4},head_length={lw + 4}",
            mutation_scale=1,
            shrinkA=shrink_a,
            shrinkB=shrink_b,
            facecolor=color,
            edgecolor="white",
            linewidth=0.25,
            alpha=0.35 + 0.5 * w,
            zorder=zorder,
        )
    )


def _weight_legend(ax, max_w: float, title: str, extra: list[Line2D] | None = None, **kws) -> None:
    handles = [
        Line2D([], [], color=MUTED, lw=_width(f), label=f"{f * max_w:.2g}") for f in (0.25, 0.5, 1)
    ]
    ax.legend(handles=[*(extra or []), *handles], title=title, handlelength=1.8, **kws)


def _draw_circle(
    ax: plt.Axes,
    edges: pd.DataFrame,
    n_total: int,
    strength: pd.Series,
    node_colors: dict[str, str],
    edge_colors: list[str],
    title: str,
    legend_title: str,
    legend_extra: list[Line2D] | None = None,
) -> None:
    cells = list(strength.index)
    angles = dict(zip(cells, np.pi / 2 - 2 * np.pi * np.arange(len(cells)) / len(cells)))
    pos = {c: np.array([np.cos(a), np.sin(a)]) for c, a in angles.items()}
    sizes = _node_sizes(strength)
    max_w = float(edges["weight"].abs().max())
    loops = set(edges.loc[edges["source"] == edges["target"], "source"])
    loop_r = 0.11
    radial = len(cells) > 16  # horizontal labels would collide

    # Strongest edges are drawn last so they stay on top
    for rank, (row, color) in enumerate(zip(edges.itertuples(index=False), edge_colors)):
        w = abs(row.weight) / max_w
        z = 2 + (len(edges) - rank) / len(edges)
        if row.source == row.target:
            ax.add_patch(
                Circle(
                    pos[row.source] * (1 + loop_r),
                    loop_r,
                    fill=False,
                    edgecolor=color,
                    linewidth=_width(w),
                    alpha=0.35 + 0.5 * w,
                    zorder=z,
                )
            )
        else:
            _arrow(
                ax, pos[row.source], pos[row.target], color, w,
                sizes[row.source] / 2, sizes[row.target] / 2 + 1.5, rad=0.18, zorder=z,
            )  # fmt: skip

    for c in cells:
        ax.plot(
            *pos[c], "o", ms=sizes[c], mfc=node_colors[c], mec="white", mew=1.2, zorder=4
        )
        x, y = pos[c] * (1.16 + (2 * loop_r if c in loops else 0))
        ha = "center" if abs(pos[c][0]) < 0.1 else ("left" if x > 0 else "right")
        va = "center" if ha != "center" else ("bottom" if y > 0 else "top")
        rotation = 0.0
        if radial:
            ha, va = "left" if pos[c][0] > -1e-9 else "right", "center"
            rotation = np.degrees(np.arctan2(y, x)) - (180 if ha == "right" else 0)
        ax.text(
            x, y, c, ha=ha, va=va, rotation=rotation, rotation_mode="anchor", fontsize=8.5, zorder=5
        )

    ax.set_xlim(*((-2.2, 2.2) if radial else (-1.75, 1.75)))
    ax.set_ylim(*((-2.2, 2.2) if radial else (-1.6, 1.6)))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    _weight_legend(
        ax, max_w, legend_title, legend_extra, loc="lower left", bbox_to_anchor=(0.96, 0.02)
    )
    if len(edges) < n_total:
        ax.text(
            0.5, 0, f"Top {len(edges)} of {n_total} edges", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7, color=MUTED,
        )  # fmt: skip


@pub_style
def circle_plot(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathway: str | None = None,
    score_col: str = "pathway_score",
    top_edges: int | None = 40,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] = (5.6, 5.0),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Circular communication network (CellChat ``netVisual_circle``).

    Edges take the sender's color, with width proportional to the communication
    score. Node area is proportional to total outgoing + incoming strength, computed
    on all edges. ``top_edges`` limits the drawn edges (``None`` draws all).
    """
    df = get_table(data, "pathway_res", key)
    cells = cell_types(df)
    colors = get_palette(cells, palette)
    df = subset(df, pathways=pathway)
    mat = edge_matrix(df, score_col, cells)
    edges = edge_table(df, score_col, top_edges)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    _draw_circle(
        ax,
        edges,
        int((mat != 0).to_numpy().sum()),
        mat.sum(axis=1) + mat.sum(axis=0),
        colors,
        [colors[s] for s in edges["source"]],
        f"{pathway or 'Aggregated'} signaling network",
        "Strength",
    )
    return ax


@pub_style
def diff_circle_plot(
    pathway_diff: pd.DataFrame,
    *,
    pathway: str | None = None,
    metric: str = "delta_pathway",
    top_edges: int | None = 40,
    palette: dict[str, str] | list[str] | None = None,
    figsize: tuple[float, float] = (5.6, 5.0),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Differential network, B vs. A (CellChat ``netVisual_diffInteraction``).

    Red edges are increased and blue edges decreased in condition B; width is
    proportional to the absolute change.
    """
    df = get_table(pathway_diff, "pathway_diff", "")
    cells = cell_types(df)
    df = subset(df, pathways=pathway)
    mat = edge_matrix(df, metric, cells)
    edges = edge_table(df, metric, top_edges)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    _draw_circle(
        ax,
        edges,
        int((mat != 0).to_numpy().sum()),
        mat.abs().sum(axis=1) + mat.abs().sum(axis=0),
        get_palette(cells, palette),
        [COND_COLORS[int(w > 0)] for w in edges["weight"]],
        f"{pathway or 'Aggregated'} differential signaling",
        "Change",
        [
            Line2D([], [], color=COND_COLORS[1], lw=2.5, label="Increased"),
            Line2D([], [], color=COND_COLORS[0], lw=2.5, label="Decreased"),
        ],
    )
    return ax


@pub_style
def hierarchy_plot(
    data: pd.DataFrame | ad.AnnData,
    *,
    receivers: list[str],
    pathway: str | None = None,
    score_col: str = "pathway_score",
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Hierarchical network (CellChat ``netVisual_hierarchy1`` / ``netVisual_hierarchy2``).

    All senders (filled) signal to the ``receivers`` of interest in the left panel and
    to the remaining cell types in the right panel (open circles). Widths share one scale.
    """
    df = get_table(data, "pathway_res", key)
    cells = cell_types(df)
    unknown = set(receivers) - set(cells)
    if unknown:
        raise ValueError(f"Unknown receivers: {sorted(unknown)}.")
    others = [c for c in cells if c not in receivers]
    if not receivers or not others:
        raise ValueError("`receivers` must be a non-empty proper subset of the cell types.")
    colors = get_palette(cells, palette)
    df = subset(df, pathways=pathway)
    mat = edge_matrix(df, score_col, cells)
    edges = edge_table(df, score_col)
    max_w = float(edges["weight"].max())
    out_size = _node_sizes(mat.sum(axis=1))
    in_size = _node_sizes(mat.sum(axis=0))

    fig, axes = plt.subplots(
        1, 2, figsize=figsize or (9.0, max(3.0, 0.36 * len(cells) + 0.9)),
        gridspec_kw={"wspace": 0.35},
    )  # fmt: skip
    y_src = dict(zip(cells, np.linspace(1, 0, len(cells))))
    for ax, group, title in zip(axes, (receivers, others), ("Selected receivers", "Other receivers")):
        pad = 0.5 / len(group)
        y_tgt = dict(zip(group, np.linspace(1 - pad, pad, len(group))))
        for row in edges[edges["target"].isin(group)].iloc[::-1].itertuples(index=False):
            _arrow(
                ax, (0, y_src[row.source]), (1, y_tgt[row.target]), colors[row.source],
                row.weight / max_w, out_size[row.source] / 2, in_size[row.target] / 2 + 1.5,
            )  # fmt: skip
        for c, y in y_src.items():
            ax.plot(0, y, "o", ms=out_size[c], mfc=colors[c], mec="white", zorder=4)
            ax.annotate(c, (0, y), (-13, 0), textcoords="offset points", ha="right", va="center")
        for c, y in y_tgt.items():
            ax.plot(1, y, "o", ms=in_size[c], mfc="white", mec=colors[c], mew=1.8, zorder=4)
            ax.annotate(c, (1, y), (13, 0), textcoords="offset points", ha="left", va="center")
        for x, label in ((0, "Source"), (1, "Target")):
            ax.text(x, 1.09, label, ha="center", va="bottom", color=MUTED)
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.07, 1.16)
        ax.axis("off")
        ax.set_title(title, fontsize=9)
    _weight_legend(axes[1], max_w, "Strength", loc="center left", bbox_to_anchor=(1.28, 0.5))
    fig.suptitle(f"{pathway or 'Aggregated'} signaling network", fontsize=10, color=INK, y=1.0)
    return fig

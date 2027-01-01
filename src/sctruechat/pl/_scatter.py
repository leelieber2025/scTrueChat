from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PathCollection
from matplotlib.lines import Line2D

from ._data import cell_types, get_table, subset
from ._style import MUTED, current_style, get_palette, pub_style


def _label_points(ax: plt.Axes, points: PathCollection, labels: pd.Series) -> None:
    """Label a subset of points (position -> name) while avoiding all of them."""
    from adjustText import adjust_text

    xy = points.get_offsets()
    texts = [ax.text(*xy[i], name, fontsize=7.5, zorder=5) for i, name in labels.items()]
    adjust_text(
        texts, x=xy[:, 0], y=xy[:, 1], objects=points, ax=ax, expand=(1.15, 1.35), iter_lim=300,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5),
    )  # fmt: skip


def _zero_lines(ax: plt.Axes) -> None:
    ax.axhline(0, color=MUTED, ls="--", lw=0.6, zorder=1)
    ax.axvline(0, color=MUTED, ls="--", lw=0.6, zorder=1)


def _size_handles(max_value: float, scale) -> list[Line2D]:
    return [
        Line2D([], [], ls="", marker="o", color=MUTED, mew=0, ms=np.sqrt(scale(v)), label=f"{v:.0f}")
        for v in (max_value / 4, max_value / 2, max_value)
    ]


def _side_legend(ax: plt.Axes, handles: list[Line2D], title: str | None = None, y: float = 1):
    return ax.legend(
        handles=handles, title=title, loc="upper left", bbox_to_anchor=(1.01, y), alignment="left"
    )


@pub_style
def signaling_roles_scatter(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathways: str | list[str] | None = None,
    score_col: str = "pathway_score",
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] = (4.6, 3.8),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Dominant senders and receivers (CellChat ``netAnalysis_signalingRole_scatter``).

    Dot size is the number of pathway-level links a cell type takes part in.
    """
    df = get_table(data, "pathway_res", key)
    cells = cell_types(df)
    colors = get_palette(cells, palette)
    df = subset(df, pathways=pathways)
    df = df[df[score_col] > 0]
    if df.empty:
        raise ValueError("No positive signaling scores to plot.")
    x = df.groupby("source")[score_col].sum().reindex(cells, fill_value=0.0)
    y = df.groupby("target")[score_col].sum().reindex(cells, fill_value=0.0)
    links = pd.Series({c: int(((df["source"] == c) | (df["target"] == c)).sum()) for c in cells})
    top = int(links.max())

    def scale(v):
        return 15 + 135 * v / top

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    points = ax.scatter(
        x, y, s=scale(links), c=[colors[c] for c in cells], alpha=0.8, ec="white", lw=0.6, zorder=3
    )
    ax.margins(0.12)
    ax.set_xlabel("Outgoing interaction strength")
    ax.set_ylabel("Incoming interaction strength")
    _side_legend(ax, _size_handles(top, scale), "Links")
    _label_points(ax, points, pd.Series(cells))
    return ax


@pub_style
def signaling_changes_scatter(
    pathway_diff: pd.DataFrame,
    *,
    cell_type: str,
    condition_a_label: str = "Condition A",
    condition_b_label: str = "Condition B",
    top_labels: int = 12,
    figsize: tuple[float, float] = (4.6, 3.8),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Pathway changes of one cell type (CellChat ``netAnalysis_signalingChanges_scatter``).

    Shows the change (B - A) in outgoing vs. incoming strength of each pathway, colored by
    whether the pathway is active in both conditions or only one for this cell type.
    """
    df = get_table(pathway_diff, "pathway_diff", "")
    if cell_type not in cell_types(df):
        raise ValueError(f"Unknown cell type {cell_type!r}.")
    cols = ["pathway_score_a", "pathway_score_b"]
    out = df[df["source"] == cell_type].groupby("pathway_name", observed=True)[cols].sum()
    inc = df[df["target"] == cell_type].groupby("pathway_name", observed=True)[cols].sum()
    out, inc = out.align(inc, fill_value=0.0)
    total = out + inc
    x = out[cols[1]] - out[cols[0]]
    y = inc[cols[1]] - inc[cols[0]]
    group = np.select([total[cols[1]] == 0, total[cols[0]] == 0], [1, 2], 0)
    cond = current_style().cond
    styles = [
        ("Shared", MUTED),
        (f"{condition_a_label} specific", cond[0]),
        (f"{condition_b_label} specific", cond[1]),
    ]

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    _zero_lines(ax)
    points = ax.scatter(
        x, y, s=32, c=[styles[g][1] for g in group], alpha=0.8, ec="white", lw=0.5, zorder=3
    )
    ax.margins(0.12)
    ax.set_xlabel("Differential outgoing strength")
    ax.set_ylabel("Differential incoming strength")
    ax.set_title(f"Signaling changes of {cell_type}")
    _side_legend(ax, [Line2D([], [], ls="", marker="o", color=c, label=n) for n, c in styles])
    names = pd.Series(x.index)
    top = pd.Series(np.hypot(x, y).to_numpy()).nlargest(top_labels).index
    _label_points(ax, points, names[top])
    return ax


@pub_style
def rewiring_scatter(
    pathway_diff: pd.DataFrame,
    *,
    top_labels: int = 12,
    figsize: tuple[float, float] = (5.2, 4.2),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Magnitude shift vs. specificity rewiring of each pathway.

    Plots the mean ``delta_cdf`` (x) against the mean ``delta_spec`` (y), separating global
    amplitude changes from cell-type specificity rewiring. Dot size is the information flow
    in condition B.
    """
    df = get_table(pathway_diff, "pathway_diff", "")
    agg = df.groupby("pathway_name", observed=True).agg(
        x=("delta_cdf", "mean"), y=("delta_spec", "mean"), flow=("pathway_score_b", "sum")
    )
    top_flow = float(agg["flow"].max()) or 1.0

    def scale(v):
        return 12 + 130 * v / top_flow

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    _zero_lines(ax)
    style = current_style()
    styles = [
        ("Amplified, focused", style.cond[1]),
        ("Amplified, broad", style.mid[0]),
        ("Attenuated, focused", style.mid[1]),
        ("Attenuated, broad", style.cond[0]),
    ]
    quadrant = 2 * (agg["x"] < 0) + (agg["y"] < 0)
    points = ax.scatter(
        agg["x"], agg["y"], s=scale(agg["flow"]), c=[styles[q][1] for q in quadrant],
        alpha=0.75, ec="white", lw=0.5, zorder=3,
    )  # fmt: skip
    ax.margins(0.12)
    ax.set_xlabel("Magnitude shift (Δ strength)")
    ax.set_ylabel("Specificity rewiring (Δ specificity)")
    handles = [Line2D([], [], ls="", marker="o", color=c, label=n) for n, c in styles]
    ax.add_artist(_side_legend(ax, handles)).set_clip_on(False)
    _side_legend(ax, _size_handles(top_flow, scale), "Information flow", y=0.65)
    # Rank on axis-normalized distance so both dimensions count equally
    dist = np.hypot(agg["x"] / (agg["x"].abs().max() or 1), agg["y"] / (agg["y"].abs().max() or 1))
    top = pd.Series(dist.to_numpy()).nlargest(top_labels).index
    _label_points(ax, points, pd.Series(agg.index)[top])
    return ax

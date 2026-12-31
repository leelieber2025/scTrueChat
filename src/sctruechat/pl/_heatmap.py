from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Colormap, Normalize

from ._data import cell_types, edge_matrix, get_table, subset
from ._style import INK, current_style, get_palette, pub_style, text_width


def _bars(ax: plt.Axes, values: np.ndarray, colors: list[str] | str, horizontal: bool) -> None:
    """Marginal bars; a 2-column ``values`` holds separate losses and gains."""
    pos = np.arange(len(values))
    draw = ax.barh if horizontal else ax.bar
    size = {"height": 0.72} if horizontal else {"width": 0.72}
    if values.ndim == 2:
        for col, color in zip(values.T, current_style().cond):
            draw(pos, col, color=color, **size)
        (ax.axvline if horizontal else ax.axhline)(0, color=INK, lw=0.5)
    else:
        draw(pos, values, color=colors, **size)
    ax.locator_params(axis="x" if horizontal else "y", nbins=2)
    ax.tick_params(labelsize=7)
    if horizontal:
        ax.set_ylim(len(values) - 0.5, -0.5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    else:
        ax.set_xlim(-0.5, len(values) - 0.5)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)


def _annotated_heatmap(
    mat: pd.DataFrame,
    *,
    cmap: str | Colormap,
    norm: Normalize,
    title: str,
    cbar_label: str,
    col_colors: dict[str, str],
    row_colors: dict[str, str] | None = None,
    top: np.ndarray | None = None,
    right: np.ndarray | None = None,
    xlabel: str = "",
    ylabel: str = "",
    annotate: bool = False,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """ComplexHeatmap-style layout in inches: color strips, marginal bars, compact colorbar."""
    n_rows, n_cols = mat.shape
    strip, gap, bar = 0.07, 0.04, 0.5
    left = text_width(mat.index) + 0.2 + (0.25 if ylabel else 0)
    bottom = text_width(mat.columns) + 0.2 + (0.25 if xlabel else 0)
    pad_r = (bar + 0.1 if right is not None else 0) + 0.85
    pad_t = (bar + 0.1 if top is not None else 0) + 0.35
    if figsize is None:
        figsize = (left + 0.24 * n_cols + pad_r, bottom + max(0.2 * n_rows, 0.8) + pad_t)
    fw, fh = figsize
    w, h = fw - left - pad_r, fh - bottom - pad_t
    if w <= 0 or h <= 0:
        raise ValueError(f"figsize={figsize} is too small for the labels.")

    fig = plt.figure(figsize=figsize)

    def add(x: float, y: float, width: float, height: float) -> plt.Axes:
        return fig.add_axes((x / fw, y / fh, width / fw, height / fh))

    ax = add(left, bottom, w, h)
    values = mat.to_numpy(dtype=float)
    mesh = ax.pcolormesh(
        np.ma.masked_equal(values, 0), cmap=cmap, norm=norm, edgecolors="white", linewidth=0.5
    )
    ax.invert_yaxis()
    ax.set_xticks(np.arange(n_cols) + 0.5, mat.columns, rotation=90)
    ax.set_yticks(np.arange(n_rows) + 0.5, mat.index)
    ax.tick_params(length=0, pad=2 + 72 * (strip + gap) if row_colors else 3)
    ax.tick_params(axis="x", pad=2 + 72 * (strip + gap))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for spine in ax.spines.values():
        spine.set(visible=True, color="#BDBDBD", linewidth=0.5)
    if annotate:
        for (i, j), v in np.ndenumerate(values):
            if v != 0:
                r, g, b, _ = mesh.cmap(norm(v))
                dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.55
                ax.text(
                    j + 0.5, i + 0.5, f"{v:.2g}", ha="center", va="center",
                    fontsize=5.5, color="white" if dark else INK,
                )  # fmt: skip

    ax_col = add(left, bottom - strip - gap, w, strip)
    ax_col.bar(range(n_cols), 1, width=1, color=[col_colors[c] for c in mat.columns])
    ax_col.set_xlim(-0.5, n_cols - 0.5)
    ax_col.set_ylim(0, 1)
    ax_col.axis("off")
    if row_colors:
        ax_row = add(left - strip - gap, bottom, strip, h)
        ax_row.barh(range(n_rows), 1, height=1, color=[row_colors[r] for r in mat.index])
        ax_row.set_xlim(0, 1)
        ax_row.set_ylim(n_rows - 0.5, -0.5)
        ax_row.axis("off")

    ax_title = ax
    if top is not None:
        ax_title = add(left, bottom + h + 0.06, w, bar)
        _bars(ax_title, top, [col_colors[c] for c in mat.columns], horizontal=False)
    ax_title.set_title(title)
    if right is not None:
        ax_right = add(left + w + 0.06, bottom, bar, h)
        colors = [row_colors[r] for r in mat.index] if row_colors else "#8C8C8C"
        _bars(ax_right, right, colors, horizontal=True)

    cbar_h = min(0.9, h)
    cax = add(fw - 0.65, bottom + (h - cbar_h) / 2, 0.08, cbar_h)
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.outline.set_visible(False)
    cbar.locator = plt.MaxNLocator(4)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.set_label(cbar_label, fontsize=7.5)
    return fig


@pub_style
def network_heatmap(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathway: str | None = None,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    measure: str = "weight",
    score_col: str = "pathway_score",
    cmap: str | Colormap | None = None,
    annotate: bool = False,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Sender x receiver communication heatmap (CellChat ``netVisual_heatmap``).

    Rows are sender clusters and columns are receiver clusters; top and right
    bars give total incoming and outgoing strength (or interaction count when
    ``measure="count"``). Pass ``sources`` and/or ``targets`` to zoom into
    specific sender/receiver clusters.
    """
    if measure not in {"weight", "count"}:
        raise ValueError(f"Unknown measure {measure!r}. Choose from 'weight', 'count'.")
    if measure == "count":
        df = get_table(data, "lr_res", key)
        cells = cell_types(df)
        colors = get_palette(cells, palette)
        sub = subset(df, pathways=pathway, sources=sources, targets=targets)
        row_cells = (
            [sources]
            if isinstance(sources, str)
            else list(sources)
            if sources is not None
            else cells
        )
        col_cells = (
            [targets]
            if isinstance(targets, str)
            else list(targets)
            if targets is not None
            else cells
        )
        counts = sub.groupby(["source", "target"], observed=True).size().reset_index(name="_count")
        mat = edge_matrix(counts, "_count", cells, row_cells=row_cells, col_cells=col_cells)
        cbar_label = "Number of interactions"
    else:
        df = get_table(data, "pathway_res", key)
        cells = cell_types(df)
        colors = get_palette(cells, palette)
        sub = subset(df, pathways=pathway, sources=sources, targets=targets)
        row_cells = (
            [sources]
            if isinstance(sources, str)
            else list(sources)
            if sources is not None
            else cells
        )
        col_cells = (
            [targets]
            if isinstance(targets, str)
            else list(targets)
            if targets is not None
            else cells
        )
        mat = edge_matrix(sub, score_col, cells, row_cells=row_cells, col_cells=col_cells)
        cbar_label = "Communication score"
    return _annotated_heatmap(
        mat,
        cmap=cmap or current_style().heat,
        norm=Normalize(0, float(mat.to_numpy().max()) or 1.0),
        title=f"{pathway or 'Aggregated'} signaling network",
        cbar_label=cbar_label,
        col_colors=colors,
        row_colors=colors,
        top=mat.sum(axis=0).to_numpy(),
        right=mat.sum(axis=1).to_numpy(),
        xlabel="Targets (Receiver)",
        ylabel="Sources (Sender)",
        annotate=annotate,
        figsize=figsize,
    )


@pub_style
def diff_heatmap(
    pathway_diff: pd.DataFrame,
    *,
    pathway: str | None = None,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    metric: str = "delta_pathway",
    cmap: str | Colormap | None = None,
    annotate: bool = False,
    palette: dict[str, str] | list[str] | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Differential sender x receiver heatmap, B vs. A (CellChat ``netVisual_heatmap``).

    The color scale is symmetric around zero. Marginal bars show gained and lost signaling
    separately, so opposite changes do not cancel out. Pass ``sources`` and/or ``targets``
    to zoom into specific sender/receiver clusters.
    """
    df = get_table(pathway_diff, "pathway_diff", "")
    cells = cell_types(df)
    colors = get_palette(cells, palette)
    sub = subset(df, pathways=pathway, sources=sources, targets=targets)
    row_cells = [sources] if isinstance(sources, str) else list(sources) if sources is not None else cells
    col_cells = [targets] if isinstance(targets, str) else list(targets) if targets is not None else cells
    mat = edge_matrix(sub, metric, cells, row_cells=row_cells, col_cells=col_cells)
    vmax = float(mat.abs().to_numpy().max()) or 1.0
    loss, gain = mat.clip(upper=0), mat.clip(lower=0)
    return _annotated_heatmap(
        mat,
        cmap=cmap or current_style().diff,
        norm=Normalize(-vmax, vmax),
        title=f"{pathway or 'Aggregated'} differential signaling",
        cbar_label="Change in score" if metric == "delta_pathway" else metric,
        col_colors=colors,
        row_colors=colors,
        top=np.column_stack([loss.sum(axis=0), gain.sum(axis=0)]),
        right=np.column_stack([loss.sum(axis=1), gain.sum(axis=1)]),
        xlabel="Targets (Receiver)",
        ylabel="Sources (Sender)",
        annotate=annotate,
        figsize=figsize,
    )


@pub_style
def signaling_roles_heatmap(
    data: pd.DataFrame | ad.AnnData,
    *,
    pattern: str = "outgoing",
    top_n: int = 20,
    cmap: str | Colormap | None = None,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Pathway x cell-type signaling patterns (CellChat ``netAnalysis_signalingRole_heatmap``).

    Colors are scaled per pathway; bars give the unscaled totals of the displayed pathways.
    ``pattern`` is ``"outgoing"``, ``"incoming"`` or ``"overall"``.
    """
    patterns = {"outgoing": "sender", "incoming": "receiver", "overall": "influencer"}
    if pattern not in patterns:
        raise ValueError(f"Unknown pattern {pattern!r}. Choose from {sorted(patterns)}.")
    role = patterns[pattern]
    df = get_table(data, "signaling_roles", key)
    raw = df.pivot_table(index="pathway_name", columns="cell_type", values=role, fill_value=0.0)
    raw = raw.loc[raw.sum(axis=1).nlargest(top_n).index]
    row_max = raw.max(axis=1)
    return _annotated_heatmap(
        raw.div(row_max.where(row_max > 0, 1.0), axis=0),
        cmap=cmap or getattr(current_style(), pattern),
        norm=Normalize(0, 1),
        title=f"{pattern.capitalize()} signaling patterns",
        cbar_label="Relative strength",
        col_colors=get_palette(list(raw.columns), palette),
        top=raw.sum(axis=0).to_numpy(),
        right=raw.sum(axis=1).to_numpy(),
        figsize=figsize,
    )


@pub_style
def signaling_roles_network(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathway: str,
    cmap: str | Colormap | None = None,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Sender / receiver / mediator / influencer importance of each cell type in one pathway.

    Equivalent to CellChat ``netAnalysis_signalingRole_network``.
    """
    df = get_table(data, "signaling_roles", key)
    colors = get_palette(sorted(df["cell_type"].unique()), palette)
    df = df[df["pathway_name"] == pathway]
    if df.empty:
        raise ValueError(f"Pathway {pathway!r} not found.")
    roles = ["sender", "receiver", "mediator", "influencer"]
    mat = df.set_index("cell_type")[[f"{r}_norm" for r in roles]].T
    mat.index = [r.capitalize() for r in roles]
    return _annotated_heatmap(
        mat,
        cmap=cmap or current_style().outgoing,
        norm=Normalize(0, 1),
        title=f"{pathway} signaling roles",
        cbar_label="Importance",
        col_colors=colors,
        figsize=figsize,
    )

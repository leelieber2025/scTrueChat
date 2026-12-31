from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PathCollection
from matplotlib.colors import Colormap
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from scipy.sparse import issparse
from scipy.spatial import cKDTree

from ..tl._expression import resolve_expression_matrix
from ..tl._spatial import spatial_local_scores
from ._data import cell_types, edge_matrix, edge_table, get_table, subset
from ._network import _arrow, _node_sizes, _weight_legend
from ._scatter import _label_points
from ._style import current_style, get_palette, pub_style

_BACKGROUND = "#E3E3E3"


def _coords(adata: ad.AnnData, spatial_key: str) -> np.ndarray:
    if spatial_key not in adata.obsm:
        raise KeyError(f"Key {spatial_key!r} not found in adata.obsm.")
    return np.asarray(adata.obsm[spatial_key], dtype=float)[:, :2]


def _cell_colors(
    labels: pd.Series, adata: ad.AnnData, groupby: str, key: str, palette
) -> dict[str, str]:
    """Same colors as the network plots; cell types that were not scored are gray."""
    present = sorted(labels.unique())
    result = adata.uns.get(key, {})
    if result.get("params", {}).get("groupby") != groupby or result["lr_res"].empty:
        return get_palette(present, palette)
    colors = get_palette(cell_types(get_table(adata, "lr_res", key)), palette)
    return {c: colors.get(c, "#BDBDBD") for c in present}


def _tissue_figure(coords: np.ndarray, n: int, figsize, scale: float = 1.0) -> tuple[plt.Figure, np.ndarray]:
    """Up to four panels per row, shaped like the tissue."""
    ncols = min(n, 4)
    nrows = -(-n // ncols)
    if figsize is None:
        width, height = np.ptp(coords, axis=0)
        aspect = np.clip(height / max(width, 1e-12), 0.4, 1.6)
        figsize = ((3.2 * scale + 1.1) * ncols, (3.2 * scale * aspect + 0.4) * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, layout="constrained")
    for ax in axes.flat[n:]:
        ax.axis("off")
    return fig, axes.flat[:n]


def _format_tissue(ax: plt.Axes, coords: np.ndarray, invert_y: bool, title: str | None) -> None:
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    pad = 0.03 * float((hi - lo).max() or 1)
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(*((hi[1] + pad, lo[1] - pad) if invert_y else (lo[1] - pad, hi[1] + pad)))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or "")


def _fit_spots(ax: plt.Axes, coords: np.ndarray, spot_size: float | None) -> None:
    """Size spots to the cell spacing (4th neighbor, exact on grids) at the final axes size."""
    if spot_size is None:
        ax.figure.draw_without_rendering()
        dist = cKDTree(coords).query(coords, k=min(5, len(coords)))[0][:, -1]
        dist = dist[np.isfinite(dist) & (dist > 0)]
        spacing = float(np.median(dist)) if len(dist) else 0.0
        points = spacing * abs(ax.transData.get_matrix()[0, 0]) * 72 / ax.figure.dpi
        spot_size = float(np.clip(points, 1.2, 9.0)) ** 2
    for artist in ax.collections:
        if isinstance(artist, PathCollection):
            artist.set_sizes([spot_size])


def _draw_groups(
    ax: plt.Axes, coords: np.ndarray, labels: pd.Series, colors: dict[str, str], alpha: float = 1.0
) -> None:
    """Draw all groups in one call so that no cell type systematically covers another."""
    ax.scatter(*coords.T, c=labels.map(colors).tolist(), lw=0, alpha=alpha, rasterized=True)


def _group_legend(ax: plt.Axes, colors: dict[str, str]) -> None:
    ax.legend(
        handles=[Line2D([], [], ls="", marker="o", ms=5, color=c, label=k) for k, c in colors.items()],
        loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.2,
        ncols=1 + (len(colors) - 1) // 18,
    )  # fmt: skip


def _draw_values(ax: plt.Axes, coords: np.ndarray, values: np.ndarray, cmap: str | Colormap | None, label: str) -> None:
    """Zeros in gray, positive values on top in increasing order, clipped at the 99th percentile."""
    on = values > 0
    ax.scatter(*coords[~on].T, c=_BACKGROUND, lw=0, rasterized=True)
    if not on.any():
        return
    order = np.flatnonzero(on)[np.argsort(values[on])]
    vmax = float(np.percentile(values[on], 99))
    points = ax.scatter(
        *coords[order].T, c=values[order], cmap=cmap or current_style().feature, vmin=0, vmax=vmax, lw=0, rasterized=True
    )
    cbar = ax.figure.colorbar(
        points, ax=ax, shrink=0.45, aspect=14, pad=0.02,
        extend="max" if values.max() > vmax else "neither",
    )  # fmt: skip
    cbar.outline.set_visible(False)
    cbar.locator = plt.MaxNLocator(4)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.set_label(label, fontsize=7.5)


@pub_style
def spatial_cells(
    adata: ad.AnnData,
    groupby: str,
    *,
    highlight: list[str] | None = None,
    spatial_key: str = "spatial",
    spot_size: float | None = None,
    invert_y: bool = True,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Cell types on the tissue (CellChat ``spatialDimPlot``).

    ``highlight`` colors only the given cell types and grays out the others. Spots are sized
    from the cell spacing unless ``spot_size`` (points squared) is given.
    """
    coords = _coords(adata, spatial_key)
    labels = adata.obs[groupby].astype(str)
    colors = _cell_colors(labels, adata, groupby, key, palette)
    if highlight is not None:
        unknown = set(highlight) - set(colors)
        if unknown:
            raise ValueError(f"Unknown cell types: {sorted(unknown)}.")
        labels = labels.where(labels.isin(highlight), "Other")
        colors = {**{c: colors[c] for c in highlight}, "Other": _BACKGROUND}
        order = np.argsort((labels != "Other").to_numpy(), kind="stable")
        coords, labels = coords[order], labels.iloc[order]
    if ax is None:
        ax = _tissue_figure(coords, 1, figsize)[1][0]
    _draw_groups(ax, coords, labels, colors)
    _format_tissue(ax, coords, invert_y, None)
    _group_legend(ax, colors)
    _fit_spots(ax, coords, spot_size)
    return ax


@pub_style
def spatial_network(
    adata: ad.AnnData,
    *,
    pathway: str | None = None,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    score_col: str = "pathway_score",
    top_edges: int | None = 25,
    spatial_key: str = "spatial",
    spot_size: float | None = None,
    invert_y: bool = True,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Communication network on 2D or 3D tissue coordinates (CellChat ``netVisual_spatial``).

    Each node sits on the cell closest to the median position of its cell type, so it always
    falls on tissue. Edges take the sender's color; autocrine signaling is not drawn but
    counts towards node size. Automatically renders a 3D network when
    ``adata.obsm[spatial_key]`` has 3 columns.
    """
    if spatial_key not in adata.obsm:
        raise KeyError(f"Key {spatial_key!r} not found in adata.obsm.")
    raw_coords = np.asarray(adata.obsm[spatial_key], dtype=float)
    is_3d = raw_coords.shape[1] >= 3
    groupby = adata.uns[key]["params"]["groupby"]
    labels = adata.obs[groupby].astype(str)
    colors = _cell_colors(labels, adata, groupby, key, palette)
    df = get_table(adata, "pathway_res", key)
    cells = cell_types(df)
    df = subset(df, pathways=pathway, sources=sources, targets=targets)
    mat = edge_matrix(df, score_col, cells)
    edges = edge_table(df[df["source"] != df["target"]], score_col, top_edges)
    sizes = 0.6 * _node_sizes(mat.sum(axis=1) + mat.sum(axis=0))

    if is_3d:
        coords3 = raw_coords[:, :3]
        pos3 = {}
        for c in cells:
            pts = coords3[(labels == c).to_numpy()]
            pos3[c] = pts[np.linalg.norm(pts - np.median(pts, axis=0), axis=1).argmin()]
        if ax is None:
            _, ax = plt.subplots(figsize=figsize or (6.4, 5.8), subplot_kw={"projection": "3d"})
        s_bg = 10.0 if spot_size is None else float(spot_size)
        for c in cells:
            pts = coords3[(labels == c).to_numpy()]
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=s_bg, c=colors[c], alpha=0.22)
        max_w = float(edges["weight"].max()) or 1.0
        for row in edges.iloc[::-1].itertuples(index=False):
            p0, p1 = pos3[row.source], pos3[row.target]
            w = float(row.weight) / max_w
            ax.plot(
                [p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                color=colors[row.source], lw=0.8 + 3.0 * w, alpha=0.45 + 0.50 * w,
            )
        for c in cells:
            p = pos3[c]
            ax.scatter([p[0]], [p[1]], [p[2]], s=float(sizes[c]) ** 2, c=colors[c], ec="white", lw=1.0)
            ax.text(p[0], p[1], p[2], f"  {c}", fontsize=8, fontweight="bold")
        ax.set_title(f"{pathway or 'Aggregated'} 3D spatial signaling network")
        return ax

    coords = raw_coords[:, :2]
    pos = {}
    for c in cells:
        pts = coords[(labels == c).to_numpy()]
        pos[c] = pts[np.linalg.norm(pts - np.median(pts, axis=0), axis=1).argmin()]

    if ax is None:
        ax = _tissue_figure(coords, 1, figsize, scale=1.5)[1][0]
    _draw_groups(ax, coords, labels, colors, alpha=0.25)
    max_w = float(edges["weight"].max())
    _format_tissue(ax, coords, invert_y, f"{pathway or 'Aggregated'} signaling network")
    _weight_legend(ax, max_w, "Strength", loc="center left", bbox_to_anchor=(1.0, 0.5))
    _fit_spots(ax, coords, spot_size)
    for rank, row in enumerate(edges.iloc[::-1].itertuples(index=False)):
        _arrow(
            ax, pos[row.source], pos[row.target], colors[row.source], row.weight / max_w,
            sizes[row.source] / 2, sizes[row.target] / 2 + 1.5,
            rad=0.18, zorder=2 + rank / len(edges),
        )  # fmt: skip
    nodes = ax.scatter(
        *np.array([pos[c] for c in cells]).T, s=sizes[cells] ** 2, c=[colors[c] for c in cells],
        ec="white", lw=1.2, zorder=4,
    )  # fmt: skip
    _label_points(ax, nodes, pd.Series(cells))
    for text in ax.texts:
        text.set_path_effects([withStroke(linewidth=2, foreground="white")])
    return ax


@pub_style
def spatial_feature(
    adata: ad.AnnData,
    features: str | list[str],
    *,
    layer: str | None = None,
    use_raw: bool = False,
    input: str = "auto",
    spatial_key: str = "spatial",
    spot_size: float | None = None,
    cmap: str | Colormap | None = None,
    invert_y: bool = True,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Genes or numeric ``adata.obs`` columns on the tissue (CellChat ``spatialFeaturePlot``)."""
    features = [features] if isinstance(features, str) else features
    coords = _coords(adata, spatial_key)
    fig, axes = _tissue_figure(coords, len(features), figsize)
    gene_feats = [f for f in features if f not in adata.obs]
    X_expr = var_idx = None
    if gene_feats:
        X_expr, var_names, _ = resolve_expression_matrix(
            adata, layer=layer, use_raw=use_raw, input=input
        )
        var_idx = {str(g): i for i, g in enumerate(var_names)}
    for ax, name in zip(axes, features):
        if name in adata.obs:
            values = adata.obs[name].to_numpy(dtype=float)
            label = "Value"
        else:
            if var_idx is None or name not in var_idx:
                raise KeyError(f"Feature {name!r} not found in adata.obs or expression var_names.")
            column = X_expr[:, var_idx[name]]
            values = np.asarray(column.toarray() if issparse(column) else column, float).ravel()
            label = "Expression"
        _draw_values(ax, coords, values, cmap, label)
        _format_tissue(ax, coords, invert_y, name)
    for ax in axes:
        _fit_spots(ax, coords, spot_size)
    return fig


@pub_style
def spatial_coexpression(
    adata: ad.AnnData,
    interaction: str,
    *,
    cutoff: float = 0.0,
    resource: str | pd.DataFrame = "sctruechat_human",
    layer: str | None = None,
    use_raw: bool = False,
    input: str = "auto",
    spatial_key: str = "spatial",
    spot_size: float | None = None,
    invert_y: bool = True,
    figsize: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Cells expressing the ligand, the receptor or both above ``cutoff``.

    Equivalent to CellChat ``spatialFeaturePlot(do.binary = TRUE)``. Complexes use their
    lowest expressed subunit.
    """
    local = spatial_local_scores(
        adata, interaction, spatial_key=spatial_key, resource=resource, layer=layer,
        use_raw=use_raw, input=input, use_cofactors=False,
    )  # fmt: skip
    lig, rec = local["ligand_expr"] > cutoff, local["receptor_expr"] > cutoff
    code = (lig + 2 * rec).to_numpy()
    names = ["None", "Ligand", "Receptor", "Both"]
    style = current_style()
    colors = dict(zip(names, [_BACKGROUND, style.cond[1], style.cond[0], style.mid[1]]))
    order = np.argsort(code, kind="stable")
    coords = _coords(adata, spatial_key)
    if ax is None:
        ax = _tissue_figure(coords, 1, figsize)[1][0]
    _draw_groups(ax, coords[order], pd.Series(np.array(names)[code[order]]), colors)
    _format_tissue(ax, coords, invert_y, interaction.replace("_", " - ", 1).replace("_", "+"))
    _group_legend(ax, {n: colors[n] for n in ("Ligand", "Receptor", "Both", "None")})
    _fit_spots(ax, coords, spot_size)
    return ax


@pub_style
def spatial_signal(
    adata: ad.AnnData,
    interaction: str,
    *,
    groupby: str | None = None,
    score: str = "local",
    spatial_key: str = "spatial",
    sample_key: str | None = None,
    resource: str | pd.DataFrame = "sctruechat_human",
    layer: str | None = None,
    use_raw: bool = False,
    input: str = "auto",
    radius: float | None = None,
    include_self: bool = False,
    spot_size: float | None = None,
    cmap: str | Colormap | None = None,
    invert_y: bool = True,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Hotspots of one ligand-receptor pair from :func:`sctruechat.tl.spatial_local_scores`.

    ``score`` is ``"local"``, ``"sending"`` or ``"receiving"``. With ``groupby``, a cell-type
    map is drawn next to the hotspots.
    """
    if score not in {"local", "sending", "receiving"}:
        raise ValueError(f"Unknown score {score!r}. Choose from 'local', 'sending', 'receiving'.")
    params = adata.uns.get(key, {}).get("params", {})
    eff_sample_key = sample_key if sample_key is not None else params.get("sample_key")
    local = spatial_local_scores(
        adata, interaction, spatial_key=spatial_key, sample_key=eff_sample_key,
        resource=resource, layer=layer, use_raw=use_raw, input=input, radius=radius,
        include_self=include_self,
    )  # fmt: skip
    title = interaction.replace("_", " - ", 1).replace("_", "+")
    values = local[f"{score}_score"].to_numpy()
    if "z" in local.columns:
        x, y, z = local["x"].to_numpy(), local["y"].to_numpy(), local["z"].to_numpy()
        n_panels = 1 if groupby is None else 2
        fig, axes = plt.subplots(
            1, n_panels, figsize=figsize or (6.0 * n_panels, 5.2), subplot_kw={"projection": "3d"}
        )
        axes = [axes] if n_panels == 1 else list(axes)
        s_pt = 12.0 if spot_size is None else float(spot_size)
        if groupby is not None:
            labels = adata.obs[groupby].astype(str)
            colors = _cell_colors(labels, adata, groupby, key, palette)
            for c, col in colors.items():
                m = (labels == c).to_numpy()
                axes[0].scatter(x[m], y[m], z[m], s=s_pt, c=col, label=c, alpha=0.85)
            axes[0].set_title("Cell types")
            axes[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
        bg = values <= 0
        if np.any(bg):
            axes[-1].scatter(x[bg], y[bg], z[bg], s=s_pt * 0.7, c=_BACKGROUND, alpha=0.35)
        fg = ~bg
        if np.any(fg):
            sc = axes[-1].scatter(
                x[fg], y[fg], z[fg], s=s_pt * 1.1, c=values[fg],
                cmap=cmap or current_style().heat, alpha=0.95,
            )
            fig.colorbar(sc, ax=axes[-1], shrink=0.65, label=f"{score.capitalize()} signaling score")
        axes[-1].set_title(f"{title} (3D)")
        return fig

    coords = _coords(adata, spatial_key)
    fig, axes = _tissue_figure(coords, 1 if groupby is None else 2, figsize)
    if groupby is not None:
        labels = adata.obs[groupby].astype(str)
        colors = _cell_colors(labels, adata, groupby, key, palette)
        _draw_groups(axes[0], coords, labels, colors)
        _format_tissue(axes[0], coords, invert_y, "Cell types")
        _group_legend(axes[0], colors)
    _draw_values(axes[-1], coords, values, cmap, f"{score.capitalize()} signaling score")
    _format_tissue(axes[-1], coords, invert_y, title)
    for ax in axes:
        _fit_spots(ax, coords, spot_size)
    return fig

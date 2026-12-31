from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from ..tl._pathway import lr_score
from ._data import cell_types, edge_table, get_table, subset
from ._style import INK, get_palette, pub_style


def order_cells(cells: list[str], groups: dict[str, str] | None) -> list[str]:
    """Put cell types of a group side by side, groups in order of first appearance."""
    if groups is None:
        return cells
    missing = [c for c in cells if c not in groups]
    if missing:
        raise ValueError(f"`groups` misses cell types: {missing}.")
    rank = {g: i for i, g in enumerate(dict.fromkeys(groups.values()))}
    return sorted(cells, key=lambda c: rank[groups[c]])


def sector_gaps(sectors: list[str], within: float, between: float) -> list[float]:
    """Degrees after each sector, wider where the block label changes."""
    following = [*sectors[1:], sectors[0]]
    return [within if a == b else between for a, b in zip(sectors, following)]


def _draw_chord(
    ax: plt.Axes,
    links: pd.DataFrame,
    order: list[str],
    sector_colors: dict[str, str],
    labels: dict[str, str],
    space: list[float],
    *,
    degrees_per_unit: float | None = None,
    groups: dict[str, str] | None = None,
) -> None:
    """Draw directed ``a -> b`` ribbons; an inner ring at the sender end shows the target color.

    ``degrees_per_unit`` fixes the scale, widening the gaps to fill the circle.
    """
    try:
        from pycirclize import Circos
    except ImportError as exc:
        raise ImportError("Chord diagrams need pycirclize: pip install 'sctruechat[plot]'") from exc

    n = len(order)
    idx = {s: i for i, s in enumerate(order)}
    links = links.reset_index(drop=True)
    sizes = links.groupby("a")["weight"].sum().add(links.groupby("b")["weight"].sum(), fill_value=0)

    # Within a sector: outgoing then incoming, each ordered by partner position to limit crossings
    ends = pd.concat(
        [
            pd.DataFrame({"sector": links["a"], "partner": links["b"], "incoming": False}),
            pd.DataFrame({"sector": links["b"], "partner": links["a"], "incoming": True}),
        ]
    )
    ends["link"] = ends.index
    ends["weight"] = links["weight"].reindex(ends["link"]).to_numpy()
    offset = (ends["partner"].map(idx) - ends["sector"].map(idx)) % n
    ends["offset"] = offset.where(~(ends["incoming"] & (offset == 0)), n)
    ends = ends.sort_values(["incoming", "offset"], ascending=[True, False])
    ends["end"] = ends.groupby("sector")["weight"].cumsum()
    ends["start"] = ends["end"] - ends["weight"]
    region = {
        (e.link, e.incoming): (e.sector, e.start, min(e.end, sizes[e.sector]))
        for e in ends.itertuples(index=False)
    }

    if degrees_per_unit is not None:
        spare = 360 - sum(space) - degrees_per_unit * float(sizes.sum())
        space = [s + max(spare, 0.0) / n for s in space]
    circos = Circos({s: float(sizes[s]) for s in order}, space=space)
    for sector in circos.sectors:
        sector.add_track((95, 100)).axis(fc=sector_colors[sector.name], ec="none")
        sector.add_track((91.5, 94))
        sector.text(
            labels[sector.name], r=103 if groups is None else 117, size=8, orientation="vertical", adjust_rotation=True
        )
    for row in links.sort_values("weight").itertuples():
        src, tgt = region[(row.Index, False)], region[(row.Index, True)]
        ring = circos.get_sector(row.a).tracks[1]
        ring.rect(src[1], src[2], fc=sector_colors[row.b], ec="none")
        circos.link(
            src, tgt, r1=90.5, r2=94, direction=1, arrow_length_ratio=0.06,
            color=sector_colors[row.a], alpha=0.6, ec="white", lw=0.2,
        )  # fmt: skip
    if groups is not None:
        for name in dict.fromkeys(groups[s] for s in order):
            block = [circos.get_sector(s) for s in order if groups[s] == name]
            lim = (block[0].deg_lim[0], block[-1].deg_lim[1])
            circos.rect(r_lim=(102, 111), deg_lim=lim, fc="#E3E3E3", ec="none")
            circos.text(
                name, r=106.5, deg=sum(lim) / 2, size=7.5, color=INK, ha="center", va="center",
                adjust_rotation=True,
            )  # fmt: skip
    circos.plotfig(ax=ax)


@pub_style
def chord_plot(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathway: str | None = None,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    groups: dict[str, str] | None = None,
    score_col: str = "pathway_score",
    top_edges: int | None = 40,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] = (5.5, 5.5),
) -> plt.Figure:
    """Cell-level chord diagram (CellChat ``netVisual_chord_cell``).

    Ribbons take the sender's color; the thin inner ring shows the receiver of each
    outgoing ribbon. ``groups`` maps every cell type to a broader group (e.g. a lineage);
    each group is drawn as one labeled block. Pass ``sources`` and/or ``targets`` to
    restrict to specific sender/receiver clusters.
    """
    df = get_table(data, "pathway_res", key)
    cells = cell_types(df)
    colors = get_palette(cells, palette)
    links = edge_table(subset(df, pathways=pathway, sources=sources, targets=targets), score_col, top_edges)
    links = links.rename(columns={"source": "a", "target": "b"})
    used = set(links["a"]) | set(links["b"])
    order = [c for c in order_cells(cells, groups) if c in used]
    space = sector_gaps([groups[c] if groups else "" for c in order], 2.0, 8.0)
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"})
    _draw_chord(ax, links, order, colors, {c: c for c in order}, space, groups=groups)
    fig.suptitle(f"{pathway or 'Aggregated'} signaling network", fontsize=10, y=1.02)
    return fig


@pub_style
def chord_gene_plot(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathways: str | list[str] | None = None,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    score_col: str | None = None,
    top_n: int = 40,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] = (6.0, 6.0),
) -> plt.Figure:
    """Gene-level chord diagram of ligand-receptor pairs (CellChat ``netVisual_chord_gene``).

    Each sector is a ligand or receptor within a cell type, grouped and colored by cell type.
    """
    df = get_table(data, "lr_res", key)
    colors = get_palette(cell_types(df), palette)
    df = subset(df, pathways=pathways, sources=sources, targets=targets)
    score_col = score_col or lr_score(df)
    df = df[df[score_col] > 0].nlargest(top_n, score_col)
    if df.empty:
        raise ValueError("No positive-weight interactions to plot.")

    lig = pd.DataFrame({"cell": df["source"], "role": "L", "gene": df["ligand"].astype(str)})
    rec = pd.DataFrame({"cell": df["target"], "role": "R", "gene": df["receptor"].astype(str)})
    links = pd.DataFrame(
        {"a": lig.agg("|".join, axis=1), "b": rec.agg("|".join, axis=1), "weight": df[score_col]}
    )
    sectors = pd.concat([lig, rec]).drop_duplicates().sort_values(["cell", "role", "gene"])
    order = sectors.agg("|".join, axis=1).tolist()
    cells = sectors["cell"].tolist()
    if pathways is None:
        title = "Ligand-receptor signaling"
    else:
        title = f"{pathways if isinstance(pathways, str) else ', '.join(pathways)} signaling"
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"})
    _draw_chord(
        ax,
        links,
        order,
        {s: colors[c] for s, c in zip(order, cells)},
        dict(zip(order, sectors["gene"])),
        sector_gaps(cells, 1.0, 6.0),
    )
    fig.suptitle(title, fontsize=10, y=1.02)
    fig.legend(
        handles=[Patch(color=colors[c], label=c) for c in dict.fromkeys(cells)],
        title="Cell type",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        handlelength=1,
        handleheight=1,
    )
    return fig

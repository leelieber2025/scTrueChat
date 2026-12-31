from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from ._data import cell_types, edge_table, get_table, subset
from ._style import get_palette, pub_style


def _draw_chord(
    links: pd.DataFrame,
    order: list[str],
    sector_colors: dict[str, str],
    labels: dict[str, str],
    space: float | list[float],
    figsize: tuple[float, float],
    title: str,
) -> plt.Figure:
    """Draw directed ``a -> b`` ribbons; an inner ring at the sender end shows the target color."""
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

    circos = Circos({s: float(sizes[s]) for s in order}, space=space)
    for sector in circos.sectors:
        sector.add_track((95, 100)).axis(fc=sector_colors[sector.name], ec="none")
        sector.add_track((91.5, 94))
        sector.text(
            labels[sector.name], r=103, size=8, orientation="vertical", adjust_rotation=True
        )
    for row in links.sort_values("weight").itertuples():
        src, tgt = region[(row.Index, False)], region[(row.Index, True)]
        ring = circos.get_sector(row.a).tracks[1]
        ring.rect(src[1], src[2], fc=sector_colors[row.b], ec="none")
        circos.link(
            src, tgt, r1=90.5, r2=94, direction=1, arrow_length_ratio=0.06,
            color=sector_colors[row.a], alpha=0.6, ec="white", lw=0.2,
        )  # fmt: skip
    fig = circos.plotfig(figsize=figsize)
    fig.suptitle(title, fontsize=10, y=1.02)
    return fig


@pub_style
def chord_plot(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathway: str | None = None,
    score_col: str = "pathway_score",
    top_edges: int | None = 40,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] = (5.5, 5.5),
) -> plt.Figure:
    """Cell-level chord diagram (CellChat ``netVisual_chord_cell``).

    Ribbons take the sender's color; the thin inner ring shows the receiver of each
    outgoing ribbon.
    """
    df = get_table(data, "pathway_res", key)
    cells = cell_types(df)
    colors = get_palette(cells, palette)
    links = edge_table(subset(df, pathways=pathway), score_col, top_edges)
    links = links.rename(columns={"source": "a", "target": "b"})
    used = set(links["a"]) | set(links["b"])
    order = [c for c in cells if c in used]
    title = f"{pathway or 'Aggregated'} signaling network"
    return _draw_chord(links, order, colors, {c: c for c in order}, 2, figsize, title)


@pub_style
def chord_gene_plot(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathways: str | list[str] | None = None,
    sources: list[str] | None = None,
    targets: list[str] | None = None,
    score_col: str = "ortho_score",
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
    space = [1.0 if c == nxt else 6.0 for c, nxt in zip(cells, [*cells[1:], cells[0]])]
    if pathways is None:
        title = "Ligand-receptor signaling"
    else:
        title = f"{pathways if isinstance(pathways, str) else ', '.join(pathways)} signaling"
    fig = _draw_chord(
        links,
        order,
        {s: colors[c] for s, c in zip(order, cells)},
        dict(zip(order, sectors["gene"])),
        space,
        figsize,
        title,
    )
    fig.legend(
        handles=[Patch(color=colors[c], label=c) for c in dict.fromkeys(cells)],
        title="Cell type",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        handlelength=1,
        handleheight=1,
    )
    return fig

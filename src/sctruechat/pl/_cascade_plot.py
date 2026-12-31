from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from ._data import cell_types
from ._style import INK, MUTED, get_palette, pub_style


def _draw_ribbon(
    ax: plt.Axes,
    x0: float,
    y0_bot: float,
    y0_top: float,
    x1: float,
    y1_bot: float,
    y1_top: float,
    color: str,
    alpha: float = 0.45,
) -> None:
    """Draw a smooth horizontal cubic Bezier ribbon between two vertical intervals."""
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_top),
        (xm, y0_top),
        (xm, y1_top),
        (x1, y1_top),
        (x1, y1_bot),
        (xm, y1_bot),
        (xm, y0_bot),
        (x0, y0_bot),
        (x0, y0_top),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.LINETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    patch = PathPatch(
        Path(verts, codes),
        facecolor=color,
        edgecolor="white",
        linewidth=0.3,
        alpha=alpha,
        zorder=2,
    )
    ax.add_patch(patch)


@pub_style
def cascade_sankey(
    cascades: dict[str, pd.DataFrame] | pd.DataFrame,
    *,
    primary_pathway: str | None = None,
    sources: str | list[str] | None = None,
    mediators: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    top_n: int = 18,
    palette: dict[str, str] | list[str] | None = None,
    figsize: tuple[float, float] = (6.8, 4.2),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Alluvial diagram of 2-hop cascades: sender (ligand), mediator (relay ligand), target.

    Blocks are colored by cell type, consistently across the three columns. Each ribbon
    takes the color of the cell type sending that hop. Pass ``sources``, ``mediators``,
    or ``targets`` to filter to specific clusters.
    """
    full = cascades["paths"] if isinstance(cascades, dict) else cascades
    df = full.copy()
    if primary_pathway is not None:
        df = df[df["primary_pathway"] == primary_pathway]
    for col, keep in (("source", sources), ("mediator", mediators), ("target", targets)):
        if keep is not None:
            keep_list = [keep] if isinstance(keep, str) else list(keep)
            df = df[df[col].astype(str).isin(keep_list)]
    if df.empty:
        raise ValueError(
            f"No 2-hop cascade paths found for primary_pathway={primary_pathway!r}, "
            f"sources={sources}, mediators={mediators}, targets={targets}."
        )
    df = df.nlargest(top_n, "cascade_score").astype(
        {c: str for c in ("source", "primary_ligand", "mediator", "relay_ligand", "target")}
    )
    cells = {*full["source"].astype(str), *full["mediator"].astype(str), *full["target"].astype(str)}
    if isinstance(cascades, dict):
        cells |= set(cell_types(cascades["summary"].astype({"source": str, "target": str})))
    colors = get_palette(sorted(cells), palette)

    cols = ["left", "mid", "right"]
    df["left"] = df["source"] + " (" + df["primary_ligand"] + ")"
    df["mid"] = df["mediator"] + " (" + df["relay_ligand"] + ")"
    df["right"] = df["target"]
    block_cell = [dict(zip(df[c], df[s])) for c, s in zip(cols, ("source", "mediator", "target"))]
    total = float(df["cascade_score"].sum())
    gap = 0.03 * total
    height = total + gap * (max(df[c].nunique() for c in cols) - 1)

    # Order blocks by the mean position of their upstream partners to limit crossings
    boxes: list[dict[str, tuple[float, float]]] = []
    for i, col in enumerate(cols):
        size = df.groupby(col)["cascade_score"].sum()
        if i == 0:
            order = size.sort_values().index
        else:
            centers = {k: sum(v) / 2 for k, v in boxes[-1].items()}
            pos = df[cols[i - 1]].map(centers) * df["cascade_score"]
            order = (pos.groupby(df[col]).sum() / size).sort_values().index
        size = size[order]
        start = np.r_[0, np.cumsum(size + gap)[:-1]] + (height - total - gap * (len(size) - 1)) / 2
        boxes.append({k: (a, a + s) for k, a, s in zip(order, start, size)})

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    bar_w = 0.06
    for i in (0, 1):
        a, b = cols[i], cols[i + 1]
        flows = df.groupby([a, b], as_index=False)["cascade_score"].sum()
        flows["ya"] = flows[a].map({k: v[0] for k, v in boxes[i].items()})
        flows["yb"] = flows[b].map({k: v[0] for k, v in boxes[i + 1].items()})
        w = flows["cascade_score"]
        by_target = flows.sort_values(["ya", "yb"])
        flows["y0"] = flows["ya"] + by_target.groupby(a)["cascade_score"].cumsum() - w
        by_source = flows.sort_values(["yb", "ya"])
        flows["y1"] = flows["yb"] + by_source.groupby(b)["cascade_score"].cumsum() - w
        for name, y0, y1, size in zip(flows[a], flows["y0"], flows["y1"], w):
            color = colors[block_cell[i][name]]
            _draw_ribbon(ax, i + bar_w, y0, y0 + size, i + 1, y1, y1 + size, color)

    headers = ("Sender (ligand)", "Mediator (relay ligand)", "Target")
    for x, (blocks, cell_of, header) in enumerate(zip(boxes, block_cell, headers)):
        for name, (y0, y1) in blocks.items():
            ax.add_patch(Rectangle((x, y0), bar_w, y1 - y0, fc=colors[cell_of[name]], zorder=4))
            ax.text(
                x - 0.03 if x == 0 else x + bar_w + 0.03,
                (y0 + y1) / 2,
                name,
                ha="right" if x == 0 else "left",
                va="center",
                color=INK,
                zorder=5,
            )
        ax.text(x + bar_w / 2, height * 1.03, header, ha="center", va="bottom", color=MUTED)
    ax.set_xlim(-0.02, 2 + bar_w + 0.02)
    ax.set_ylim(-0.01 * height, height * 1.09)
    ax.axis("off")
    ax.set_title(f"{primary_pathway or 'Paracrine'} signaling cascades")
    return ax

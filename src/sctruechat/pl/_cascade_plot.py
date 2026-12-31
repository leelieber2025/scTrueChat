from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from ._style import get_cell_palette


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
        edgecolor="none",
        alpha=alpha,
        zorder=2,
    )
    ax.add_patch(patch)


def cascade_sankey(
    cascades: dict[str, pd.DataFrame] | pd.DataFrame,
    *,
    primary_pathway: str | None = None,
    top_n: int = 18,
    palette: dict[str, str] | list[str] | None = None,
    figsize: tuple[float, float] = (10.5, 6.2),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Publication-grade 3-column Alluvial / Sankey diagram for 2-hop cascades.

    Visualizes secondary paracrine signaling paths:
    ``Primary Signal (Source: L1)  →  Mediator Cell (Relay L2)  →  Target Cell``.
    """
    paths = cascades["paths"].copy() if isinstance(cascades, dict) else cascades.copy()
    if primary_pathway is not None:
        paths = paths[paths["primary_pathway"] == primary_pathway]
    if paths.empty:
        raise ValueError(f"No 2-hop cascade paths found for primary_pathway={primary_pathway!r}.")

    df = paths.nlargest(top_n, "cascade_score").copy()
    df["col_l"] = df["source"].astype(str) + " (" + df["primary_ligand"].astype(str) + ")"
    df["col_m"] = df["mediator"].astype(str) + " → " + df["relay_ligand"].astype(str)
    df["col_r"] = df["target"].astype(str)

    def _layout_column(col_name: str, gap_frac: float = 0.04) -> tuple[dict[str, tuple[float, float]], list[str]]:
        totals = df.groupby(col_name, observed=True)["cascade_score"].sum().sort_values(ascending=False)
        items = totals.index.tolist()
        total_w = float(totals.sum())
        gap = gap_frac * total_w
        cursor = 0.0
        boxes = {}
        for item in reversed(items):
            h = float(totals[item])
            boxes[item] = (cursor, cursor + h)
            cursor += h + gap
        return boxes, items

    box_l, items_l = _layout_column("col_l")
    box_m, items_m = _layout_column("col_m")
    box_r, items_r = _layout_column("col_r")

    max_y = max(
        max(v[1] for v in box_l.values()),
        max(v[1] for v in box_m.values()),
        max(v[1] for v in box_r.values()),
    )

    # Center each column vertically
    def _center(boxes: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        top = max(v[1] for v in boxes.values())
        shift = 0.5 * (max_y - top)
        return {k: (v0 + shift, v1 + shift) for k, (v0, v1) in boxes.items()}

    box_l, box_m, box_r = _center(box_l), _center(box_m), _center(box_r)

    pal_l = get_cell_palette(items_l, palette)
    pal_m = get_cell_palette(items_m)
    pal_r = get_cell_palette(items_r)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, dpi=150)

    x_l, x_m, x_r = 0.0, 1.0, 2.0
    bar_w = 0.07

    # Track running vertical cursors for ribbon stacking
    cur_l = {k: v[0] for k, v in box_l.items()}
    cur_m_in = {k: v[0] for k, v in box_m.items()}
    cur_m_out = {k: v[0] for k, v in box_m.items()}
    cur_r = {k: v[0] for k, v in box_r.items()}

    # Draw ribbons sorted by left-column order for clean crossing minimization
    df_ord = df.sort_values(["col_l", "col_m", "col_r"])
    for row in df_ord.itertuples(index=False):
        w = float(row.cascade_score)
        c = pal_l[row.col_l]

        y0_b, y0_t = cur_l[row.col_l], cur_l[row.col_l] + w
        ym_ib, ym_it = cur_m_in[row.col_m], cur_m_in[row.col_m] + w
        ym_ob, ym_ot = cur_m_out[row.col_m], cur_m_out[row.col_m] + w
        y1_b, y1_t = cur_r[row.col_r], cur_r[row.col_r] + w

        _draw_ribbon(ax, x_l + bar_w, y0_b, y0_t, x_m, ym_ib, ym_it, color=c, alpha=0.45)
        _draw_ribbon(ax, x_m + bar_w, ym_ob, ym_ot, x_r, y1_b, y1_t, color=c, alpha=0.45)

        cur_l[row.col_l] = y0_t
        cur_m_in[row.col_m] = ym_it
        cur_m_out[row.col_m] = ym_ot
        cur_r[row.col_r] = y1_t

    # Draw column blocks and crisp labels
    for col_x, boxes, pal, align, dx in [
        (x_l, box_l, pal_l, "right", -0.03),
        (x_m, box_m, pal_m, "center", bar_w * 0.5),
        (x_r, box_r, pal_r, "left", bar_w + 0.03),
    ]:
        for label, (y0, y1) in boxes.items():
            rect = Rectangle(
                (col_x, y0),
                bar_w,
                y1 - y0,
                facecolor=pal[label],
                edgecolor="#1F2937",
                linewidth=0.6,
                zorder=4,
            )
            ax.add_patch(rect)
            if align == "center":
                ax.text(
                    col_x + dx,
                    0.5 * (y0 + y1),
                    label,
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#111827",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#D1D5DB", alpha=0.88),
                    zorder=5,
                )
            else:
                ax.text(
                    col_x + dx,
                    0.5 * (y0 + y1),
                    label,
                    ha=align,
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#111827",
                    zorder=5,
                )

    # Column headers
    header_y = max_y * 1.05
    ax.text(x_l + bar_w * 0.5, header_y, "Primary Signal\n(Source + L1)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#374151")
    ax.text(x_m + bar_w * 0.5, header_y, "Paracrine Mediator\n(Cell Y → Relay L2)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#374151")
    ax.text(x_r + bar_w * 0.5, header_y, "Target Cell\n(Receiver X)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#374151")

    ax.set_xlim(-0.55, 2.62)
    ax.set_ylim(-0.04 * max_y, max_y * 1.16)
    ax.axis("off")
    title = "2-Hop Paracrine Signaling Cascades" if primary_pathway is None else f"{primary_pathway}: 2-Hop Paracrine Cascades"
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#111827", pad=12)
    return ax

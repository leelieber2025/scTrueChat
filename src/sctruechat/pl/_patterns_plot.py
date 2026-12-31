from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from ._cascade_plot import _draw_ribbon
from ._style import INK, get_palette, pub_style


@pub_style
def river_plot(
    patterns: dict | ad.AnnData,
    *,
    pattern: str = "outgoing",
    cutoff: float = 0.25,
    top_pathways: int = 24,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] = (8.2, 5.2),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """3-column Alluvial / River diagram of NMF communication patterns (CellChat ``netAnalysis_river``).

    Connects ``Cell Groups  →  Communication Patterns  →  Signaling Pathways``.
    """
    if isinstance(patterns, ad.AnnData):
        pat_dict = patterns.uns[key][f"patterns_{pattern}"]
    else:
        pat_dict = patterns

    cell_df = pat_dict["cell_patterns"].copy()
    pw_df = pat_dict["pathway_patterns"].copy()
    pat_type = pat_dict.get("pattern_type", pattern)

    cell_edges = cell_df[cell_df["contribution"] >= cutoff].copy()
    pw_edges = pw_df[pw_df["contribution"] >= cutoff].copy()
    if cell_edges.empty or pw_edges.empty:
        raise ValueError(f"No edges remain at cutoff={cutoff}. Try lowering `cutoff`.")

    # Keep top pathways by max pattern contribution for readability
    top_pws = (
        pw_edges.groupby("pathway_name")["contribution"]
        .max()
        .nlargest(top_pathways)
        .index.tolist()
    )
    pw_edges = pw_edges[pw_edges["pathway_name"].isin(top_pws)].copy()

    def _layout(totals: pd.Series, gap_frac: float = 0.045) -> dict[str, tuple[float, float]]:
        tot = float(totals.sum())
        gap = gap_frac * tot
        cur = 0.0
        boxes = {}
        for k in reversed(totals.index.tolist()):
            h = float(totals[k])
            boxes[k] = (cur, cur + h)
            cur += h + gap
        return boxes

    cell_tot = cell_edges.groupby("cell_type")["contribution"].sum().sort_values(ascending=False)
    pat_l_tot = cell_edges.groupby("pattern")["contribution"].sum()
    pat_r_tot = pw_edges.groupby("pattern")["contribution"].sum()
    pat_names = sorted(set(pat_l_tot.index) | set(pat_r_tot.index))
    pat_tot = pd.Series(
        {p: max(float(pat_l_tot.get(p, 0.0)), float(pat_r_tot.get(p, 0.0))) for p in pat_names}
    )
    # Order pathways by their dominant pattern so ribbons cross minimally
    dom_pat = pw_edges.sort_values("contribution", ascending=False).drop_duplicates("pathway_name")
    dom_map = dict(zip(dom_pat["pathway_name"], dom_pat["pattern"]))
    pw_tot = pw_edges.groupby("pathway_name")["contribution"].sum()
    pw_order = sorted(pw_tot.index, key=lambda p: (dom_map.get(p, ""), -pw_tot[p]))
    pw_tot = pw_tot.reindex(pw_order)

    box_l = _layout(cell_tot)
    box_m = _layout(pat_tot, gap_frac=0.08)
    box_r = _layout(pw_tot, gap_frac=0.03)

    # Normalize all 3 columns to [0, 1] height so left/middle/right align cleanly
    def _rescale(boxes: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        top = max(v[1] for v in boxes.values()) or 1.0
        return {k: (v0 / top, v1 / top) for k, (v0, v1) in boxes.items()}

    box_l, box_m, box_r = _rescale(box_l), _rescale(box_m), _rescale(box_r)

    pal_c = get_palette(sorted(cell_tot.index.tolist()), palette)
    pal_p = get_palette(pat_names)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, dpi=150)

    x_l, x_m, x_r = 0.0, 1.0, 2.0
    bw = 0.07

    # Left -> Middle ribbons (Cell types -> Patterns)
    cur_l = {k: v[0] for k, v in box_l.items()}
    cur_m_in = {k: v[0] for k, v in box_m.items()}
    l_scale = {k: (box_l[k][1] - box_l[k][0]) / cell_tot[k] for k in box_l}
    m_in_scale = {
        k: (box_m[k][1] - box_m[k][0]) / max(float(pat_l_tot.get(k, 1e-12)), 1e-12) for k in box_m
    }
    for row in cell_edges.sort_values(["pattern", "cell_type"]).itertuples(index=False):
        hl = float(row.contribution) * l_scale[row.cell_type]
        hm = float(row.contribution) * m_in_scale[row.pattern]
        _draw_ribbon(
            ax,
            x_l + bw,
            cur_l[row.cell_type],
            cur_l[row.cell_type] + hl,
            x_m,
            cur_m_in[row.pattern],
            cur_m_in[row.pattern] + hm,
            color=pal_c[row.cell_type],
            alpha=0.45,
        )
        cur_l[row.cell_type] += hl
        cur_m_in[row.pattern] += hm

    # Middle -> Right ribbons (Patterns -> Pathways)
    cur_m_out = {k: v[0] for k, v in box_m.items()}
    cur_r = {k: v[0] for k, v in box_r.items()}
    m_out_scale = {
        k: (box_m[k][1] - box_m[k][0]) / max(float(pat_r_tot.get(k, 1e-12)), 1e-12) for k in box_m
    }
    r_scale = {k: (box_r[k][1] - box_r[k][0]) / pw_tot[k] for k in box_r}
    for row in pw_edges.sort_values(["pattern", "pathway_name"]).itertuples(index=False):
        hm = float(row.contribution) * m_out_scale[row.pattern]
        hr = float(row.contribution) * r_scale[row.pathway_name]
        _draw_ribbon(
            ax,
            x_m + bw,
            cur_m_out[row.pattern],
            cur_m_out[row.pattern] + hm,
            x_r,
            cur_r[row.pathway_name],
            cur_r[row.pathway_name] + hr,
            color=pal_p[row.pattern],
            alpha=0.45,
        )
        cur_m_out[row.pattern] += hm
        cur_r[row.pathway_name] += hr

    # Draw blocks & labels
    for col_x, boxes, color_fn, ha, dx in [
        (x_l, box_l, lambda k: pal_c[k], "right", -0.03),
        (x_m, box_m, lambda k: pal_p[k], "center", bw * 0.5),
        (x_r, box_r, lambda k: pal_p[dom_map[k]], "left", bw + 0.03),
    ]:
        for lab, (y0, y1) in boxes.items():
            ax.add_patch(
                Rectangle((col_x, y0), bw, y1 - y0, facecolor=color_fn(lab), edgecolor=INK, lw=0.5, zorder=4)
            )
            if ha == "center":
                ax.text(
                    col_x + dx,
                    0.5 * (y0 + y1),
                    lab,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=INK,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#D1D5DB", alpha=0.9),
                    zorder=5,
                )
            else:
                ax.text(
                    col_x + dx,
                    0.5 * (y0 + y1),
                    lab,
                    ha=ha,
                    va="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color=INK,
                    zorder=5,
                )

    ax.text(x_l + bw * 0.5, 1.04, "Cell groups", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(x_m + bw * 0.5, 1.04, "Patterns", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(x_r + bw * 0.5, 1.04, "Signaling pathways", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xlim(-0.55, 2.65)
    ax.set_ylim(-0.04, 1.12)
    ax.axis("off")
    ax.set_title(f"{str(pat_type).capitalize()} communication patterns", fontsize=11, fontweight="bold", pad=10)
    return ax

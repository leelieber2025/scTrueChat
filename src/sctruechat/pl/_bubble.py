from __future__ import annotations

import anndata as ad
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ._style import get_cell_palette


def dotplot(
    data: pd.DataFrame | ad.AnnData,
    *,
    sources: list[str] | None = None,
    targets: list[str] | None = None,
    pathways: list[str] | None = None,
    top_n: int = 20,
    cmap: str = "YlOrRd",
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
    title: str = "scTrueChat: Specificity (color) × Strength (size)",
) -> plt.Figure:
    """Publication-grade CellChat ``netVisual_bubble``-style dual-encoded dotplot.

    Encodes both orthogonal axes simultaneously with pathway and sender-group
    annotation strips:
    - **Color**: ``natmi_spec`` (row specificity — *which cell types carry it*)
    - **Dot size**: ``scseq_cdf`` (within-cell-type strength — *how strongly expressed*)
    - **Left strip**: signaling pathway grouping blocks
    - **Top strip**: source (sender) cell-type color bar with subtle dividers
    - **Dark ring**: marks statistically significant pairs (``pvalue < 0.05``) if present.
    """
    df = data.uns[key]["lr_res"].copy() if isinstance(data, ad.AnnData) else data.copy()
    if sources is not None:
        df = df[df["source"].isin(sources)]
    if targets is not None:
        df = df[df["target"].isin(targets)]
    if pathways is not None:
        df = df[df["pathway_name"].isin(pathways)]

    if df.empty:
        raise ValueError("No interactions left after filtering.")

    top_inters = (
        df.groupby("interaction_name", observed=True)["ortho_score"]
        .max()
        .nlargest(top_n)
        .index.tolist()
    )
    df = df[df["interaction_name"].isin(top_inters)].copy()

    # Order interactions grouped by pathway (strongest pathways on top)
    inter_meta = (
        df.groupby(["interaction_name", "pathway_name"], observed=True)["ortho_score"]
        .max()
        .reset_index()
    )
    pw_order = (
        inter_meta.groupby("pathway_name", observed=True)["ortho_score"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )
    inter_meta["pw_rank"] = inter_meta["pathway_name"].map({p: i for i, p in enumerate(pw_order)})
    inter_meta = inter_meta.sort_values(["pw_rank", "ortho_score"], ascending=[True, False])
    inters = list(reversed(inter_meta["interaction_name"].tolist()))
    inter_to_pw = dict(zip(inter_meta["interaction_name"], inter_meta["pathway_name"]))

    # Order pairs grouped by source then target
    df["pair"] = df["source"].astype(str) + " → " + df["target"].astype(str)
    pair_meta = df[["pair", "source", "target"]].drop_duplicates().sort_values(["source", "target"])
    pairs = pair_meta["pair"].tolist()
    pair_sources = pair_meta["source"].tolist()

    x_map = {p: i for i, p in enumerate(pairs)}
    y_map = {it: i for i, it in enumerate(inters)}

    n_x, n_y = len(pairs), len(inters)
    if figsize is None:
        figsize = (max(7.2, 0.44 * n_x + 3.6), max(4.8, 0.34 * n_y + 2.2))

    fig = plt.figure(figsize=figsize, dpi=150)
    gs = gridspec.GridSpec(
        2,
        4,
        width_ratios=[max(4.2, 0.36 * n_x), 0.14, 0.95, 1.35],
        height_ratios=[0.28, max(3.5, 0.28 * n_y)],
        wspace=0.05,
        hspace=0.04,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_pw = fig.add_subplot(gs[1, 1])
    ax_pw_txt = fig.add_subplot(gs[1, 2])
    ax_leg = fig.add_subplot(gs[1, 3])
    ax_pw_txt.axis("off")
    ax_leg.axis("off")

    # Subtle grid and source-group dividers on main axes
    ax_main.set_xlim(-0.6, n_x - 0.4)
    ax_main.set_ylim(-0.6, n_y - 0.4)
    ax_main.grid(True, linestyle=":", linewidth=0.5, color="#E5E7EB", zorder=0)
    ax_main.set_axisbelow(True)

    # Vertical dividers between source groups
    for i in range(1, n_x):
        if pair_sources[i] != pair_sources[i - 1]:
            ax_main.axvline(i - 0.5, color="#CBD5E1", linewidth=0.8, zorder=1)

    # Horizontal dividers between pathway groups
    for j in range(1, n_y):
        if inter_to_pw[inters[j]] != inter_to_pw[inters[j - 1]]:
            ax_main.axhline(j - 0.5, color="#CBD5E1", linewidth=0.7, zorder=1)

    # Scatter bubbles
    spec_vals = df["natmi_spec"].to_numpy(dtype=float)
    cdf_vals = df["scseq_cdf"].to_numpy(dtype=float)
    vmax = max(float(np.percentile(spec_vals, 98)), 1e-4)
    sizes = (np.clip(cdf_vals, 0.05, 1.0) ** 1.15) * 210.0

    has_pval = "pvalue" in df.columns
    if has_pval:
        sig = df["pvalue"].to_numpy(dtype=float) < 0.05
        edgecolors = np.where(sig, "#111827", "#6B7280")
        lw = np.where(sig, 1.2, 0.35)
    else:
        edgecolors = "#374151"
        lw = 0.45

    sc = ax_main.scatter(
        df["pair"].map(x_map),
        df["interaction_name"].map(y_map),
        s=sizes,
        c=spec_vals,
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        edgecolors=edgecolors,
        linewidths=lw,
        zorder=3,
    )

    ax_main.set_xticks(range(n_x))
    ax_main.set_xticklabels(pairs, rotation=45, ha="right", fontsize=8, color="#1F2937")
    ax_main.set_yticks(range(n_y))
    ax_main.set_yticklabels(inters, fontsize=8.2, color="#1F2937")
    ax_main.tick_params(axis="y", length=0, pad=4)
    for sp_name in ("top", "right", "bottom", "left"):
        ax_main.spines[sp_name].set_color("#D1D5DB")
        ax_main.spines[sp_name].set_linewidth(0.7)

    # Top source cell-type color strip
    unique_sources = list(dict.fromkeys(pair_sources))
    src_pal = get_cell_palette(unique_sources, palette)
    ax_top.set_xlim(-0.6, n_x - 0.4)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")
    run_start = 0
    for i in range(1, n_x + 1):
        if i == n_x or pair_sources[i] != pair_sources[run_start]:
            src_name = pair_sources[run_start]
            rect = Rectangle(
                (run_start - 0.46, 0.08),
                (i - run_start) - 0.08,
                0.84,
                facecolor=src_pal[src_name],
                edgecolor="none",
                alpha=0.9,
            )
            ax_top.add_patch(rect)
            if (i - run_start) >= 2:
                ax_top.text(
                    0.5 * (run_start + i - 1),
                    0.5,
                    src_name,
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    fontweight="bold",
                    color="white",
                    clip_on=True,
                )
            run_start = i
    ax_top.set_title(title, fontsize=10.5, fontweight="bold", color="#111827", pad=8)

    # Right pathway color strip + non-overlapping pathway labels
    pw_pal = get_cell_palette(pw_order)
    ax_pw.set_xlim(0, 1)
    ax_pw.set_ylim(-0.6, n_y - 0.4)
    ax_pw.axis("off")
    ax_pw_txt.set_xlim(0, 1)
    ax_pw_txt.set_ylim(-0.6, n_y - 0.4)
    run_start = 0
    for j in range(1, n_y + 1):
        if j == n_y or inter_to_pw[inters[j]] != inter_to_pw[inters[run_start]]:
            pw_name = inter_to_pw[inters[run_start]]
            rect = Rectangle(
                (0.15, run_start - 0.42),
                0.70,
                (j - run_start) - 0.16,
                facecolor=pw_pal[pw_name],
                edgecolor="none",
                alpha=0.92,
            )
            ax_pw.add_patch(rect)
            ax_pw_txt.text(
                0.04,
                0.5 * (run_start + j - 1),
                pw_name,
                ha="left",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color="#374151",
            )
            run_start = j

    # External colorbar + size legend in right panel
    cax = ax_leg.inset_axes([0.12, 0.56, 0.14, 0.36])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("NATMI specificity", fontsize=8, color="#1F2937")
    cbar.ax.tick_params(labelsize=7.5)
    cbar.outline.set_linewidth(0.6)

    size_levels = [0.25, 0.50, 0.75, 1.00]
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#6B7280",
            markeredgecolor="#1F2937",
            markeredgewidth=0.5,
            markersize=np.sqrt((lv**1.15) * 210.0),
            label=f"{lv:.2f}",
        )
        for lv in size_levels
    ]
    if has_pval:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor="#111827",
                markeredgewidth=1.4,
                markersize=7,
                label="p < 0.05",
            )
        )
    ax_leg.legend(
        handles=handles,
        title="Strength\n(scSeqComm CDF)",
        title_fontsize=8,
        fontsize=7.5,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.05),
        frameon=False,
        labelspacing=0.9,
        handletextpad=0.8,
    )

    fig.subplots_adjust(left=0.14, right=0.96, top=0.92, bottom=0.18)
    return fig

from __future__ import annotations

import anndata as ad
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._style import COND_COLORS, apply_pub_style, get_cell_palette


def info_flow(
    pathway_diff: pd.DataFrame,
    *,
    condition_a_label: str = "Condition A",
    condition_b_label: str = "Condition B",
    mode: str = "dual",
    top_n: int = 20,
    colors: tuple[str, str] = COND_COLORS,
    figsize: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure | plt.Axes:
    """Publication-grade CellChat ``rankNet`` information flow comparison.

    Modes:
    - ``"dual"`` (default): Two-panel figure combining CellChat's iconic stacked
      0–100% relative information flow (left, with 0.5 midline and condition-colored
      y-axis pathway labels) and paired absolute information flow (right).
    - ``"stacked"``: Single-panel relative stacked bar plot.
    - ``"paired"``: Single-panel paired absolute bar plot.
    """
    if pathway_diff.empty:
        raise ValueError("pathway_diff is empty.")
    if mode not in {"dual", "stacked", "paired"}:
        raise ValueError(f"Unknown mode {mode!r}. Choose from 'dual', 'stacked', 'paired'.")

    summary = (
        pathway_diff.groupby("pathway_name", observed=True)[["pathway_score_a", "pathway_score_b"]]
        .sum()
        .reset_index()
    )
    summary["total"] = summary["pathway_score_a"] + summary["pathway_score_b"]
    summary = summary[summary["total"] > 0].nlargest(top_n, "total").copy()
    summary["frac_a"] = summary["pathway_score_a"] / summary["total"]
    summary["frac_b"] = summary["pathway_score_b"] / summary["total"]
    summary = summary.sort_values("frac_b", ascending=True).reset_index(drop=True)

    y = np.arange(len(summary))
    col_a, col_b = colors

    def _color_yticklabels(target_ax: plt.Axes) -> None:
        for tick_lbl, fb in zip(target_ax.get_yticklabels(), summary["frac_b"]):
            if fb >= 0.55:
                tick_lbl.set_color(col_b)
                tick_lbl.set_fontweight("bold")
            elif fb <= 0.45:
                tick_lbl.set_color(col_a)
                tick_lbl.set_fontweight("bold")
            else:
                tick_lbl.set_color("#374151")

    if mode == "dual":
        if figsize is None:
            figsize = (9.6, max(4.6, 0.30 * len(summary) + 1.5))
        fig, (ax_l, ax_r) = plt.subplots(
            1, 2, figsize=figsize, dpi=150, sharey=True, gridspec_kw={"wspace": 0.10}
        )

        # Left: CellChat-style stacked relative information flow
        ax_l.barh(y, summary["frac_a"], height=0.72, color=col_a, label=condition_a_label, alpha=0.92)
        ax_l.barh(
            y,
            summary["frac_b"],
            left=summary["frac_a"],
            height=0.72,
            color=col_b,
            label=condition_b_label,
            alpha=0.92,
        )
        ax_l.axvline(0.5, color="#111827", linestyle="--", linewidth=0.9, alpha=0.75)
        ax_l.set_xlim(0.0, 1.0)
        ax_l.set_yticks(y)
        ax_l.set_yticklabels(summary["pathway_name"], fontsize=8.5)
        _color_yticklabels(ax_l)
        ax_l.set_xlabel("Relative Information Flow", fontsize=9, fontweight="bold")
        ax_l.set_title("Relative Proportion", fontsize=10, fontweight="bold", color="#111827")
        apply_pub_style(ax_l)

        # Right: paired absolute information flow
        h = 0.36
        ax_r.barh(y - h / 2, summary["pathway_score_a"], height=h, color=col_a, alpha=0.92)
        ax_r.barh(y + h / 2, summary["pathway_score_b"], height=h, color=col_b, alpha=0.92)
        ax_r.set_xlabel("Total Information Flow", fontsize=9, fontweight="bold")
        ax_r.set_title("Absolute Magnitude", fontsize=10, fontweight="bold", color="#111827")
        apply_pub_style(ax_r, grid_axis="x")
        ax_r.tick_params(axis="y", length=0)

        handles, labels = ax_l.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.54, 0.99),
        )
        fig.subplots_adjust(left=0.18, right=0.97, top=0.88, bottom=0.12)
        return fig

    if ax is None:
        if figsize is None:
            figsize = (6.8, max(4.5, 0.30 * len(summary) + 1.4))
        _, ax = plt.subplots(figsize=figsize, dpi=150)

    if mode == "stacked":
        ax.barh(y, summary["frac_a"], height=0.72, color=col_a, label=condition_a_label, alpha=0.92)
        ax.barh(
            y,
            summary["frac_b"],
            left=summary["frac_a"],
            height=0.72,
            color=col_b,
            label=condition_b_label,
            alpha=0.92,
        )
        ax.axvline(0.5, color="#111827", linestyle="--", linewidth=0.9, alpha=0.75)
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Relative Information Flow", fontsize=9, fontweight="bold")
    else:
        h = 0.38
        ax.barh(y - h / 2, summary["pathway_score_a"], height=h, label=condition_a_label, color=col_a)
        ax.barh(y + h / 2, summary["pathway_score_b"], height=h, label=condition_b_label, color=col_b)
        ax.set_xlabel("Aggregated Pathway Information Flow", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(summary["pathway_name"], fontsize=8.5)
    _color_yticklabels(ax)
    ax.set_title("Differential Signaling Information Flow", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    apply_pub_style(ax, grid_axis="x" if mode == "paired" else None)
    return ax


def diff_heatmap(
    pathway_diff: pd.DataFrame,
    *,
    pathway: str | None = None,
    metric: str = "delta_pathway",
    cmap: str = "RdBu_r",
    annotate: bool = False,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Publication-grade CellChat ``netVisual_heatmap`` with marginal barplots.

    Displays the ``source × target`` differential signaling matrix flanked by:
    - **Top barplot**: net incoming differential signaling per Target (Receiver).
    - **Right barplot**: net outgoing differential signaling per Source (Sender).
    """
    df = pathway_diff.copy()
    if pathway is not None:
        df = df[df["pathway_name"] == pathway]
    if df.empty:
        raise ValueError(f"No rows found for pathway={pathway!r}.")

    piv = df.pivot_table(index="source", columns="target", values=metric, aggfunc="sum", fill_value=0.0)
    mat = piv.to_numpy(dtype=float)
    n_rows, n_cols = mat.shape
    vmax = max(float(np.abs(mat).max()), 1e-6)

    if figsize is None:
        figsize = (max(6.8, 0.45 * n_cols + 3.2), max(5.8, 0.42 * n_rows + 2.6))

    fig = plt.figure(figsize=figsize, dpi=150)
    gs = gridspec.GridSpec(
        2,
        3,
        width_ratios=[max(4.0, 0.42 * n_cols), 1.05, 0.25],
        height_ratios=[1.05, max(4.0, 0.42 * n_rows)],
        wspace=0.08,
        hspace=0.08,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])
    ax_cbar = fig.add_subplot(gs[1, 2])

    im = ax_main.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax_main.set_xticks(range(n_cols))
    ax_main.set_xticklabels(piv.columns, rotation=45, ha="right", fontsize=8.5, color="#1F2937")
    ax_main.set_yticks(range(n_rows))
    ax_main.set_yticklabels(piv.index, fontsize=8.5, color="#1F2937")
    ax_main.set_xlabel("Target (Receiver)", fontsize=9.5, fontweight="bold", color="#111827")
    ax_main.set_ylabel("Source (Sender)", fontsize=9.5, fontweight="bold", color="#111827")

    # Crisp white cell borders
    ax_main.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax_main.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax_main.grid(which="minor", color="white", linestyle="-", linewidth=0.9)
    ax_main.tick_params(which="minor", bottom=False, left=False)

    if annotate and n_rows * n_cols <= 100:
        for i in range(n_rows):
            for j in range(n_cols):
                val = mat[i, j]
                if abs(val) > 1e-3:
                    txt_col = "white" if abs(val) > 0.55 * vmax else "#111827"
                    ax_main.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7, color=txt_col)

    # Top marginal barplot (column sums = incoming change per target)
    col_sums = mat.sum(axis=0)
    col_colors = [COND_COLORS[1] if v >= 0 else COND_COLORS[0] for v in col_sums]
    ax_top.bar(np.arange(n_cols), col_sums, color=col_colors, width=0.72, alpha=0.9)
    ax_top.axhline(0, color="#374151", linewidth=0.7)
    ax_top.set_xlim(-0.5, n_cols - 0.5)
    ax_top.set_xticks([])
    ax_top.set_ylabel("Incoming", fontsize=8, color="#374151")
    apply_pub_style(ax_top, grid_axis="y")
    title = f"Differential Signaling ({metric})" if pathway is None else f"{pathway}: {metric}"
    ax_top.set_title(title, fontsize=10.5, fontweight="bold", color="#111827", pad=8)

    # Right marginal barplot (row sums = outgoing change per source)
    row_sums = mat.sum(axis=1)
    row_colors = [COND_COLORS[1] if v >= 0 else COND_COLORS[0] for v in row_sums]
    ax_right.barh(np.arange(n_rows), row_sums, color=row_colors, height=0.72, alpha=0.9)
    ax_right.axvline(0, color="#374151", linewidth=0.7)
    ax_right.set_ylim(n_rows - 0.5, -0.5)
    ax_right.set_yticks([])
    ax_right.set_xlabel("Outgoing", fontsize=8, color="#374151")
    apply_pub_style(ax_right, grid_axis="x")

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label(metric, fontsize=8.5, color="#1F2937")
    cbar.ax.tick_params(labelsize=7.5)
    cbar.outline.set_linewidth(0.6)

    fig.subplots_adjust(left=0.16, right=0.93, top=0.90, bottom=0.18)
    return fig


def signaling_roles_heatmap(
    data: pd.DataFrame | ad.AnnData,
    *,
    pattern: str = "outgoing",
    top_n: int = 20,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Publication-grade CellChat ``netAnalysis_signalingRole_heatmap``.

    Displays a ``pathway × cell_type`` heatmap of normalized signaling strength
    with marginal barplots showing total strength per cell type (top) and per
    pathway (right).

    Parameters
    ----------
    data
        Output from :func:`sctruechat.tl.signaling_roles` or an ``AnnData``
        object after :func:`sctruechat.tl.communicate`.
    pattern
        ``"outgoing"`` (Sender), ``"incoming"`` (Receiver), or ``"overall"``
        (Influencer).
    """
    roles_df = (
        data.uns[key]["signaling_roles"].copy() if isinstance(data, ad.AnnData) else data.copy()
    )
    if roles_df.empty:
        raise ValueError("signaling_roles DataFrame is empty.")

    pattern_map = {
        "outgoing": ("sender_norm", "sender", "YlGnBu", "Outgoing Signaling Patterns (Sender)"),
        "incoming": ("receiver_norm", "receiver", "BuPu", "Incoming Signaling Patterns (Receiver)"),
        "overall": ("influencer_norm", "influencer", "YlOrRd", "Overall Signaling Patterns"),
    }
    if pattern not in pattern_map:
        raise ValueError(f"Unknown pattern {pattern!r}. Choose from {sorted(pattern_map)}.")
    norm_col, raw_col, cmap, title = pattern_map[pattern]

    pw_totals = roles_df.groupby("pathway_name", observed=True)[raw_col].sum()
    top_pws = pw_totals.nlargest(top_n).index.tolist()
    sub = roles_df[roles_df["pathway_name"].isin(top_pws)]

    piv_norm = sub.pivot_table(
        index="pathway_name", columns="cell_type", values=norm_col, fill_value=0.0
    ).reindex(top_pws)
    piv_raw = sub.pivot_table(
        index="pathway_name", columns="cell_type", values=raw_col, fill_value=0.0
    ).reindex(top_pws)

    mat = piv_norm.to_numpy(dtype=float)
    n_rows, n_cols = mat.shape
    ct_names = list(piv_norm.columns)
    ct_pal = get_cell_palette(ct_names, palette)

    if figsize is None:
        figsize = (max(7.2, 0.44 * n_cols + 3.4), max(5.2, 0.30 * n_rows + 2.4))

    fig = plt.figure(figsize=figsize, dpi=150)
    gs = gridspec.GridSpec(
        2,
        3,
        width_ratios=[max(4.0, 0.40 * n_cols), 1.05, 0.24],
        height_ratios=[0.95, max(4.0, 0.30 * n_rows)],
        wspace=0.08,
        hspace=0.08,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])
    ax_cbar = fig.add_subplot(gs[1, 2])

    im = ax_main.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax_main.set_xticks(range(n_cols))
    ax_main.set_xticklabels(ct_names, rotation=45, ha="right", fontsize=8.2, color="#1F2937")
    ax_main.set_yticks(range(n_rows))
    ax_main.set_yticklabels(piv_norm.index, fontsize=8.2, color="#1F2937")
    ax_main.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax_main.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax_main.grid(which="minor", color="white", linestyle="-", linewidth=0.7)
    ax_main.tick_params(which="minor", bottom=False, left=False)

    # Top barplot: total signaling per cell type (colored by cell-type palette)
    ct_sums = piv_raw.sum(axis=0).to_numpy(dtype=float)
    ax_top.bar(
        np.arange(n_cols),
        ct_sums,
        color=[ct_pal[c] for c in ct_names],
        width=0.72,
        alpha=0.92,
    )
    ax_top.set_xlim(-0.5, n_cols - 0.5)
    ax_top.set_xticks([])
    ax_top.set_ylabel("Total", fontsize=8, color="#374151")
    ax_top.set_title(title, fontsize=10.5, fontweight="bold", color="#111827", pad=8)
    apply_pub_style(ax_top, grid_axis="y")

    # Right barplot: total signaling per pathway
    pw_sums = piv_raw.sum(axis=1).to_numpy(dtype=float)
    ax_right.barh(np.arange(n_rows), pw_sums, color="#4B5563", height=0.70, alpha=0.85)
    ax_right.set_ylim(n_rows - 0.5, -0.5)
    ax_right.set_yticks([])
    ax_right.set_xlabel("Pathway\nStrength", fontsize=8, color="#374151")
    apply_pub_style(ax_right, grid_axis="x")

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("Relative strength", fontsize=8.5, color="#1F2937")
    cbar.ax.tick_params(labelsize=7.5)
    cbar.outline.set_linewidth(0.6)

    fig.subplots_adjust(left=0.16, right=0.93, top=0.90, bottom=0.18)
    return fig


def rewiring_scatter(
    pathway_diff: pd.DataFrame,
    *,
    top_labels: int = 12,
    figsize: tuple[float, float] = (7.2, 6.0),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """scTrueChat signature 2D decomposition: Magnitude Shift vs Specificity Rewiring.

    Plots each signaling pathway by its mean change in within-cell-type strength
    (``delta_cdf``, x-axis) against its mean change in specificity
    (``delta_spec``, y-axis), distinguishing global amplitude surges from true
    cell-type specificity rewiring.
    """
    if pathway_diff.empty:
        raise ValueError("pathway_diff is empty.")

    agg = (
        pathway_diff.groupby("pathway_name", observed=True)
        .agg(
            delta_cdf=("delta_cdf", "mean"),
            delta_spec=("delta_spec", "mean"),
            flow=("pathway_score_b", "sum"),
        )
        .reset_index()
    )
    agg["dist"] = np.hypot(agg["delta_cdf"], agg["delta_spec"])

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, dpi=150)

    x = agg["delta_cdf"].to_numpy(dtype=float)
    y = agg["delta_spec"].to_numpy(dtype=float)
    max_x = max(float(np.abs(x).max()), 0.05) * 1.18
    max_y = max(float(np.abs(y).max()), 0.02) * 1.18

    # Subtle quadrant shading
    ax.axvspan(0, max_x, ymin=0.5, ymax=1.0, color="#FEE2E2", alpha=0.25, zorder=0)
    ax.axvspan(-max_x, 0, ymin=0.0, ymax=0.5, color="#DBEAFE", alpha=0.25, zorder=0)
    ax.axhline(0, color="#6B7280", linestyle="--", linewidth=0.8, zorder=1)
    ax.axvline(0, color="#6B7280", linestyle="--", linewidth=0.8, zorder=1)

    colors = np.where(
        (x >= 0) & (y >= 0),
        "#E64B35",
        np.where((x < 0) & (y < 0), "#3C5488", "#00A087"),
    )
    sizes = 35.0 + 180.0 * (agg["flow"] / max(float(agg["flow"].max()), 1e-6))

    ax.scatter(x, y, s=sizes, c=colors, alpha=0.82, edgecolors="#1F2937", linewidths=0.6, zorder=3)

    # Label top shifted/rewired pathways with simple greedy y-repulsion to avoid overlap
    top_df = agg.nlargest(top_labels, "dist").sort_values("delta_spec", ascending=True)
    min_dy = 0.068 * (2.0 * max_y)
    placed_right: list[tuple[float, float]] = []
    placed_left: list[tuple[float, float]] = []

    for row in top_df.itertuples(index=False):
        side_list = placed_right if row.delta_cdf >= 0 else placed_left
        tx = row.delta_cdf + (0.045 * max_x if row.delta_cdf >= 0 else -0.045 * max_x)
        ty = float(row.delta_spec)
        for px, py in side_list:
            if abs(tx - px) < 0.35 * max_x and abs(ty - py) < min_dy:
                ty = py + min_dy
        ty = float(np.clip(ty, -0.92 * max_y, 0.92 * max_y))
        side_list.append((tx, ty))
        ha = "left" if row.delta_cdf >= 0 else "right"
        ax.annotate(
            row.pathway_name,
            xy=(row.delta_cdf, row.delta_spec),
            xytext=(tx, ty),
            fontsize=7.8,
            fontweight="bold",
            color="#111827",
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6, shrinkA=1, shrinkB=3),
            zorder=4,
        )

    ax.text(max_x * 0.96, max_y * 0.94, "Amplified & Focused", ha="right", va="top", fontsize=7.5, color="#B91C1C", style="italic")
    ax.text(-max_x * 0.96, -max_y * 0.94, "Attenuated", ha="left", va="bottom", fontsize=7.5, color="#1D4ED8", style="italic")
    ax.text(-max_x * 0.96, max_y * 0.94, "Rewired (Focused)", ha="left", va="top", fontsize=7.5, color="#047857", style="italic")
    ax.text(max_x * 0.96, -max_y * 0.94, "Global Surge (Broad)", ha="right", va="bottom", fontsize=7.5, color="#047857", style="italic")

    ax.set_xlim(-max_x, max_x)
    ax.set_ylim(-max_y, max_y)
    ax.set_xlabel("Magnitude Shift (Δ scSeqComm CDF)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Specificity Rewiring (Δ NATMI Specificity)", fontsize=9.5, fontweight="bold")
    ax.set_title("Orthogonal Signaling Shift vs. Rewiring", fontsize=11, fontweight="bold", pad=10)
    apply_pub_style(ax)
    return ax

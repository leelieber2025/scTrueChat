from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..tl._pathway import lr_score
from ._data import get_table, subset
from ._style import INK, MUTED, current_style, pub_style


@pub_style
def info_flow(
    pathway_diff: pd.DataFrame,
    *,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    condition_a_label: str = "Condition A",
    condition_b_label: str = "Condition B",
    mode: str = "dual",
    top_n: int = 20,
    colors: tuple[str, str] | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Information flow per pathway in two conditions (CellChat ``rankNet``).

    ``mode`` is ``"stacked"`` (relative), ``"paired"`` (absolute) or ``"dual"`` (both).
    Pathway labels take the color of the condition holding at least 55% of the flow.
    Pass ``sources`` and/or ``targets`` to restrict to specific sender/receiver clusters.
    """
    panels = {"dual": ("stacked", "paired"), "stacked": ("stacked",), "paired": ("paired",)}
    colors = colors or current_style().cond
    if mode not in panels:
        raise ValueError(f"Unknown mode {mode!r}. Choose from {sorted(panels)}.")
    df = subset(get_table(pathway_diff, "pathway_diff", ""), sources=sources, targets=targets)
    flow = df.groupby("pathway_name", observed=True)[["pathway_score_a", "pathway_score_b"]].sum()
    flow = flow.loc[flow.sum(axis=1).nlargest(top_n).index]
    flow = flow[flow.sum(axis=1) > 0]
    frac = flow.div(flow.sum(axis=1), axis=0).sort_values("pathway_score_b")
    flow = flow.loc[frac.index]
    y = np.arange(len(flow))
    names = (condition_a_label, condition_b_label)

    n = len(panels[mode])
    fig, axes = plt.subplots(
        1, n, sharey=True, squeeze=False, layout="constrained",
        figsize=figsize or (1.2 + 2.6 * n, 0.19 * len(flow) + 1.1),
    )  # fmt: skip
    for ax, panel in zip(axes[0], panels[mode]):
        if panel == "stacked":
            ax.barh(y, frac.iloc[:, 0], 0.75, color=colors[0], label=names[0])
            ax.barh(y, frac.iloc[:, 1], 0.75, left=frac.iloc[:, 0], color=colors[1], label=names[1])
            ax.axvline(0.5, color="white", ls="--", lw=0.9)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Relative information flow")
        else:
            for i in (0, 1):
                y_i = y + (i - 0.5) * 0.38
                ax.barh(y_i, flow.iloc[:, i], 0.38, color=colors[i], label=names[i])
            ax.set_xlabel("Information flow")
        ax.margins(y=0.01)
        ax.tick_params(axis="y", length=0)
    axes[0, 0].set_yticks(y, flow.index)
    for tick, b in zip(axes[0, 0].get_yticklabels(), frac["pathway_score_b"]):
        tick.set_color(colors[1] if b >= 0.55 else colors[0] if b <= 0.45 else INK)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2,
        handlelength=1, handleheight=1,
    )  # fmt: skip
    return fig


@pub_style
def compare_interactions(
    lr_diff: pd.DataFrame,
    *,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    pathways: str | list[str] | None = None,
    condition_a_label: str = "Condition A",
    condition_b_label: str = "Condition B",
    colors: tuple[str, str] | None = None,
    figsize: tuple[float, float] = (4.4, 2.8),
) -> plt.Figure:
    """Total number and strength of interactions per condition (CellChat ``compareInteractions``).

    Takes the ``"lr"`` table of :func:`sctruechat.tl.compare_conditions`; the number is
    the count expected at equal cell numbers, so larger samples do not gain interactions.
    Pass ``sources``, ``targets``, or ``pathways`` to compare specific clusters/pathways.
    """
    colors = colors or current_style().cond
    df = subset(
        get_table(lr_diff, "lr_diff", ""), pathways=pathways, sources=sources, targets=targets
    )
    totals = {
        "Number of interactions": df[["detection_a", "detection_b"]].sum().to_numpy(),
        "Interaction strength": df[["ortho_score_a", "ortho_score_b"]].sum().to_numpy(),
    }
    fig, axes = plt.subplots(1, 2, figsize=figsize, layout="constrained")
    for ax, (label, vals) in zip(axes, totals.items()):
        bars = ax.bar([condition_a_label, condition_b_label], vals, 0.6, color=colors)
        ax.bar_label(bars, [f"{v:,.0f}" for v in vals], padding=2, fontsize=7.5)
        ax.set_ylabel(label)
        ax.margins(x=0.2, y=0.12)
    return fig


@pub_style
def contribution(
    data: pd.DataFrame | ad.AnnData,
    *,
    pathway: str,
    score_col: str | None = None,
    top_n: int = 15,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Share of each ligand-receptor pair in a pathway (CellChat ``netAnalysis_contribution``)."""
    df = subset(get_table(data, "lr_res", key), pathways=pathway)
    score_col = score_col or lr_score(df)
    total = df.groupby("interaction_name", observed=True)[score_col].sum()
    if total.sum() <= 0:
        raise ValueError("No positive-score interactions to plot.")
    share = (100 * total / total.sum()).nlargest(top_n)[::-1]
    if ax is None:
        _, ax = plt.subplots(
            figsize=figsize or (3.8, 0.2 * len(share) + 0.8), layout="constrained"
        )
    labels = [n.replace("_", " - ", 1).replace("_", "+") for n in share.index]
    bars = ax.barh(labels, share, 0.7, color=MUTED)
    ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.15, y=0.02)
    ax.set_xlabel("Relative contribution (%)")
    ax.set_title(f"{pathway}: contribution of each L-R pair")
    return ax

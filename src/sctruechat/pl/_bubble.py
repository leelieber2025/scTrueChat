from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Colormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ..tl._pathway import lr_score
from ._data import cell_types, get_table, subset
from ._style import INK, MUTED, current_style, get_palette, pub_style, text_width

_CELL = 0.23  # inches per dot


def _runs(values: list[str]) -> list[tuple[str, int, int]]:
    """Consecutive equal values as ``(value, start, stop)``."""
    cuts = [0, *(i for i in range(1, len(values)) if values[i] != values[i - 1]), len(values)]
    return [(values[a], a, b) for a, b in zip(cuts[:-1], cuts[1:])]


def _dot_size(cdf: np.ndarray) -> np.ndarray:
    return 6 + 114 * np.clip(cdf, 0, 1) ** 2


def _bubble(
    df: pd.DataFrame,
    rank: pd.Series,
    columns: pd.DataFrame,
    *,
    colors: dict[str, str],
    cmap: str | Colormap | None,
    title: str | None,
    figsize: tuple[float, float] | None,
) -> plt.Figure:
    """Draw ``natmi_spec`` (color) and ``scseq_cdf`` (size) dots.

    ``rank`` orders interactions; ``columns`` holds ``source, target`` and optionally
    ``condition`` (0 / 1) with a ``label`` per x position.
    """
    rows = df[["interaction_name", "pathway_name"]].drop_duplicates()
    rows["rank"] = rows["interaction_name"].map(rank)
    rows["pw_rank"] = rows.groupby("pathway_name", observed=True)["rank"].transform("max")
    rows = rows.sort_values(["pw_rank", "pathway_name", "rank"], ascending=[False, True, False])
    names = rows["interaction_name"].tolist()
    n_x, n_y = len(columns), len(names)
    on = [c for c in ("source", "target", "condition") if c in columns]
    df = df.merge(columns.assign(x=range(n_x)), on=on)
    y = df["interaction_name"].map({n: i for i, n in enumerate(names)})

    labels = [n.replace("_", " - ", 1).replace("_", "+") for n in names]
    source_runs = _runs(columns["source"].tolist())
    left, bottom = text_width(labels) + 0.15, text_width(columns["label"]) + 0.15
    if figsize is None:
        pad_top = 0.75 + text_width(columns["source"]) * 0.75
        figsize = (
            left + _CELL * n_x + text_width(rows["pathway_name"]) + 1.6,
            bottom + max(_CELL * n_y, 2.4) + pad_top,
        )
    fw, fh = figsize
    pad_right = text_width(rows["pathway_name"]) + 1.6
    pad_top = 0.75 + text_width(columns["source"]) * 0.75
    w, h = fw - left - pad_right, fh - bottom - pad_top
    if w <= 0 or h <= 0:
        raise ValueError(f"figsize={figsize} is too small for the labels.")
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes((left / fw, bottom / fh, w / fw, h / fh))

    ax.set_xlim(-0.5, n_x - 0.5)
    ax.set_ylim(n_y - 0.5, -0.5)
    ax.vlines(np.arange(0.5, n_x - 1), -0.5, n_y - 0.5, color="#EBEBEB", lw=0.4, zorder=0)
    ax.hlines(np.arange(0.5, n_y - 1), -0.5, n_x - 0.5, color="#EBEBEB", lw=0.4, zorder=0)
    if "fdr" in df:
        sig = df["fdr"].to_numpy() < 0.05
    elif "pvalue" in df:
        sig = df["pvalue"].to_numpy() < 0.05
    else:
        sig = np.zeros(len(df), dtype=bool)
    vmax = max(float(np.percentile(df["natmi_spec"], 98)), 1e-4)
    sc = ax.scatter(
        df["x"],
        y,
        s=_dot_size(df["scseq_cdf"].to_numpy()),
        c=df["natmi_spec"],
        cmap=cmap or current_style().bubble,
        norm=PowerNorm(0.5, 0, vmax, clip=True),  # specificity is right-skewed
        edgecolors=np.where(sig, "black", "#9E9E9E"),
        linewidths=np.where(sig, 1.0, 0.25),
        zorder=3,
    )
    ax.set_xticks(range(n_x), columns["label"], rotation=90)
    ax.set_yticks(range(n_y), labels)
    ax.tick_params(length=0)
    if "condition" in columns:
        for tick, cond in zip(ax.get_xticklabels(), columns["condition"]):
            tick.set_color(current_style().cond[cond])
        for _, _, stop in _runs((columns["source"] + "|" + columns["target"]).tolist())[:-1]:
            ax.axvline(stop - 0.5, color="#BDBDBD", lw=0.5, ls="--", zorder=1)
    for spine in ax.spines.values():
        spine.set(visible=True, color=MUTED)

    # Sender strip on top, pathway strip on the right
    dx, dy = n_x / w, n_y / h  # data units per inch
    tilt = any(text_width([s]) > (b - a) / dx for s, a, b in source_runs)
    for name, a, b in source_runs:
        ax.add_patch(
            Rectangle(
                (a - 0.45, -0.5 - 0.13 * dy), b - a - 0.1, 0.08 * dy, fc=colors[name], clip_on=False
            )
        )
        ax.text(
            (a + b - 1) / 2, -0.5 - 0.18 * dy, name, va="bottom",
            ha="left" if tilt else "center", rotation=45 if tilt else 0, rotation_mode="anchor",
        )  # fmt: skip
        if b < n_x:
            ax.axvline(b - 0.5, color=MUTED, lw=0.7, zorder=2)
    for name, a, b in _runs(rows["pathway_name"].tolist()):
        x0 = n_x - 0.5 + 0.06 * dx
        ax.plot([x0, x0], [a - 0.35, b - 0.65], color=INK, lw=1.2, clip_on=False)
        ax.text(x0 + 0.06 * dx, (a + b - 1) / 2, name, va="center")
        if b < n_y:
            ax.axhline(b - 0.5, color=MUTED, lw=0.7, zorder=2)

    x_leg = fw - 1.35
    cax = fig.add_axes((x_leg / fw, (bottom + h - 1.0) / fh, 0.09 / fw, 0.85 / fh))
    cbar = fig.colorbar(sc, cax=cax, ticks=[0, vmax / 4, vmax])
    cbar.ax.set_yticklabels([f"{v:.2g}" for v in (0, vmax / 4, vmax)])
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.ax.minorticks_off()
    cbar.outline.set_visible(False)
    cbar.ax.set_title("Specificity", fontsize=8, loc="left")
    handles = [
        Line2D([], [], ls="", marker="o", color=MUTED, mew=0, ms=np.sqrt(_dot_size(v)), label=v)
        for v in (0.25, 0.5, 0.75, 1.0)
    ]
    if sig.any():
        sig_label = "FDR < 0.05" if "fdr" in df else "p < 0.05"
        handles.append(
            Line2D([], [], ls="", marker="o", mfc="white", mec="black", ms=8, label=sig_label)
        )
    fig.legend(
        handles=handles, title="Strength", alignment="left", loc="upper left",
        bbox_to_anchor=((x_leg - 0.1) / fw, (bottom + h - 1.1) / fh), borderpad=0,
    )  # fmt: skip
    if title:
        fig.text((left + w / 2) / fw, 1 - 0.12 / fh, title, ha="center", va="top", fontsize=10)
    return fig


@pub_style
def dotplot(
    data: pd.DataFrame | ad.AnnData,
    *,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    pathways: str | list[str] | None = None,
    top_n: int = 20,
    cmap: str | Colormap | None = None,
    palette: dict[str, str] | list[str] | None = None,
    key: str = "sctruechat",
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Ligand-receptor bubble plot (CellChat ``netVisual_bubble``).

    Color is ``natmi_spec`` (which cell types carry the signal, square-root scale) and dot
    size is ``scseq_cdf`` (within-cell-type strength). Columns are receivers grouped by
    sender; rows are grouped by pathway. Black rings mark ``pvalue < 0.05`` if available.
    For spatial results, pairs without neighboring cells (zero weight) are left out.
    """
    df = get_table(data, "lr_res", key)
    colors = get_palette(cell_types(df), palette)
    df = subset(df, pathways=pathways, sources=sources, targets=targets)
    score = lr_score(df)
    df = df[df[score] > 0]
    if df.empty:
        raise ValueError("No positive-score interactions to plot.")
    rank = df.groupby("interaction_name", observed=True)[score].max().nlargest(top_n)
    df = df[df["interaction_name"].isin(rank.index)]
    columns = df[["source", "target"]].drop_duplicates().sort_values(["source", "target"])
    columns["label"] = columns["target"]
    return _bubble(df, rank, columns, colors=colors, cmap=cmap, title=title, figsize=figsize)


@pub_style
def diff_dotplot(
    lr_diff: pd.DataFrame,
    *,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    pathways: str | list[str] | None = None,
    direction: str = "both",
    top_n: int = 20,
    condition_a_label: str = "A",
    condition_b_label: str = "B",
    cmap: str | Colormap | None = None,
    palette: dict[str, str] | list[str] | None = None,
    figsize: tuple[float, float] | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Side-by-side bubble plot of two conditions (CellChat ``netVisual_bubble(comparison=)``).

    Takes the ``"lr"`` table of :func:`sctruechat.tl.compare_conditions` and shows the
    interactions with the largest ``delta_spec``. ``direction`` is ``"both"``, ``"up"``
    (higher in B) or ``"down"``. Black rings mark a B vs. A donor-level ``pvalue < 0.05``.
    """
    signs = {"both": 0, "up": 1, "down": -1}
    if direction not in signs:
        raise ValueError(f"Unknown direction {direction!r}. Choose from {sorted(signs)}.")
    df = get_table(lr_diff, "lr_diff", "")
    colors = get_palette(cell_types(df), palette)
    df = subset(df, pathways=pathways, sources=sources, targets=targets)
    change = df["delta_spec"] * signs[direction] if signs[direction] else df["delta_spec"].abs()
    rank = change[change > 0].groupby(df["interaction_name"], observed=True).max().nlargest(top_n)
    if rank.empty:
        raise ValueError(f"No interactions changed in direction={direction!r}.")
    df = df[df["interaction_name"].isin(rank.index)]

    keep = ["source", "target", "interaction_name", "pathway_name"]
    keep += [c for c in ("fdr", "pvalue") if c in df]
    long = pd.concat(
        [
            df[keep].assign(
                condition=i, natmi_spec=df[f"natmi_spec_{s}"], scseq_cdf=df[f"scseq_cdf_{s}"]
            )
            for i, s in enumerate("ab")
        ]
    )
    long = long[long["natmi_spec"] > 0]
    pairs = df[["source", "target"]].drop_duplicates()
    columns = pairs.merge(pd.DataFrame({"condition": [0, 1]}), how="cross")
    columns = columns.sort_values(["source", "target", "condition"])
    names = columns["condition"].map({0: condition_a_label, 1: condition_b_label})
    columns["label"] = columns["target"] + " (" + names + ")"
    return _bubble(long, rank, columns, colors=colors, cmap=cmap, title=title, figsize=figsize)

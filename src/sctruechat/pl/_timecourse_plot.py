from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Colormap, Normalize
from matplotlib.lines import Line2D

from ._data import edge_matrix, edge_table
from ._network import _draw_circle
from ._style import INK, MUTED, current_style, get_palette, pub_style, text_width


def _check_timecourse(res: dict) -> tuple[list[str], str, str, list[str]]:
    if not isinstance(res, dict) or "meta" not in res or "pathway" not in res:
        raise TypeError("Expected the dictionary returned by sctruechat.tl.compare_timecourse().")
    meta = res["meta"]
    return (
        list(meta["timepoints"]),
        str(meta["control"]),
        str(meta["treated"]),
        list(meta["cell_types"]),
    )


def _order_rows(mat: pd.DataFrame, order_by: str) -> pd.DataFrame:
    if mat.empty:
        return mat
    arr = mat.to_numpy(dtype=float)
    abs_arr = np.abs(arr)
    peak_idx = np.argmax(abs_arr, axis=1)
    peak_val = arr[np.arange(len(arr)), peak_idx]
    max_abs = abs_arr.max(axis=1)
    if order_by == "peak":
        # Group by peak timepoint (early -> late), then sign (up before down), then magnitude
        order = sorted(
            range(len(mat)),
            key=lambda i: (int(peak_idx[i]), 0 if peak_val[i] >= 0 else 1, -float(max_abs[i])),
        )
    elif order_by == "magnitude":
        order = list(np.argsort(-max_abs))
    else:
        raise ValueError(f"Unknown order_by {order_by!r}. Choose from 'peak', 'magnitude'.")
    return mat.iloc[order]


@pub_style
def timepoint_diff_heatmap(
    res: dict,
    *,
    pathway: str | None = None,
    cluster: str | None = None,
    role: str = "both",
    top_n: int = 20,
    order_by: str = "peak",
    metric: str = "delta_score",
    fdr_thresh: float = 0.05,
    annotate: bool = False,
    cmap: str | Colormap | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Timepoint × feature differential heatmap (Treated − Control).

    Supports three views on the same common scale:
    - **Global** (default): rows are signaling pathways, columns are timepoints.
    - **Single pathway** (``pathway="CXCL"``): rows are ``sender → receiver`` pairs
      within that pathway, showing which cellular axes drive the temporal response.
    - **Single cluster** (``cluster="Mono"``): rows are characteristic pathways of
      that cluster (controlled by ``role="outgoing" | "incoming" | "both"``).

    Rows are ordered by peak response timepoint (``order_by="peak"``) or overall
    magnitude (``order_by="magnitude"``). When donor-level FDR is present, significant
    cells (``fdr < fdr_thresh``) are marked with ``*``.
    """
    if pathway is not None and cluster is not None:
        raise ValueError("Specify at most one of `pathway` or `cluster`.")
    if role not in {"both", "outgoing", "incoming"}:
        raise ValueError(f"Unknown role {role!r}. Choose from 'both', 'outgoing', 'incoming'.")

    timepoints, control, treated, _ = _check_timecourse(res)
    sig_mat: pd.DataFrame | None = None

    if pathway is not None:
        pw_df = res["pathway"]
        if "composition" in pw_df.columns:
            pw_df = pw_df.loc[pw_df["composition"] == "shared"]
        sub = pw_df.loc[pw_df["pathway_name"] == pathway].copy()
        if sub.empty:
            raise ValueError(f"Pathway {pathway!r} not found in shared timecourse results.")
        sub["edge"] = sub["source"].astype(str) + " → " + sub["target"].astype(str)
        mat = sub.pivot_table(
            index="edge", columns="timepoint", values=metric, aggfunc="sum"
        )
        title = f"{pathway}: {treated} vs. {control}"
        ylabel = "Sender → Receiver"
    elif cluster is not None:
        cp_df = res["cluster_pathway"]
        sub = cp_df.loc[cp_df["cluster"] == cluster].copy()
        if sub.empty:
            raise ValueError(f"Cluster {cluster!r} not found in timecourse results.")
        if role == "outgoing":
            mat = sub.pivot_table(
                index="pathway_name",
                columns="timepoint",
                values="delta_outgoing",
                aggfunc="sum",
                fill_value=0.0,
            )
            title = f"{cluster} outgoing pathways ({treated} − {control})"
        elif role == "incoming":
            mat = sub.pivot_table(
                index="pathway_name",
                columns="timepoint",
                values="delta_incoming",
                aggfunc="sum",
                fill_value=0.0,
            )
            title = f"{cluster} incoming pathways ({treated} − {control})"
        else:
            m_out = sub.pivot_table(
                index="pathway_name",
                columns="timepoint",
                values="delta_outgoing",
                aggfunc="sum",
                fill_value=0.0,
            )
            m_in = sub.pivot_table(
                index="pathway_name",
                columns="timepoint",
                values="delta_incoming",
                aggfunc="sum",
                fill_value=0.0,
            )
            m_out.index = [f"{p} (out)" for p in m_out.index]
            m_in.index = [f"{p} (in)" for p in m_in.index]
            mat = pd.concat([m_out, m_in], axis=0)
            title = f"{cluster} signaling pathways ({treated} − {control})"
        ylabel = "Pathway"
    else:
        pw_sum = res["pathway_summary"]
        if pw_sum.empty:
            raise ValueError("Timecourse pathway_summary is empty.")
        mat = pw_sum.pivot_table(
            index="pathway_name", columns="timepoint", values=metric, aggfunc="sum", fill_value=0.0
        )
        if "fdr" in pw_sum.columns:
            sig_mat = pw_sum.pivot_table(
                index="pathway_name", columns="timepoint", values="fdr", aggfunc="min"
            )
        title = f"Pathway dynamics ({treated} − {control})"
        ylabel = "Pathway"

    mat = mat.reindex(columns=timepoints)
    # Keep top_n rows by max absolute delta across timepoints
    max_abs = mat.abs().max(axis=1).fillna(0.0)
    mat = mat.loc[max_abs > 0]
    if mat.empty:
        raise ValueError("No non-zero differential signal to plot.")
    if top_n is not None and len(mat) > top_n:
        keep = max_abs.loc[mat.index].nlargest(top_n).index
        mat = mat.loc[keep]
    mat = _order_rows(mat.fillna(0.0), order_by=order_by).where(mat.reindex(index=_order_rows(mat.fillna(0.0), order_by=order_by).index).notna())
    if sig_mat is not None:
        sig_mat = sig_mat.reindex(index=mat.index, columns=timepoints)

    n_rows, n_cols = mat.shape
    left = text_width(mat.index) + 0.45
    bottom = 0.65
    right_pad = 0.95
    top_pad = 0.45
    if figsize is None:
        figsize = (
            max(3.4, left + 0.52 * n_cols + right_pad),
            max(2.6, bottom + 0.24 * n_rows + top_pad),
        )
    fw, fh = figsize
    w, h = max(fw - left - right_pad, 0.8), max(fh - bottom - top_pad, 0.8)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes((left / fw, bottom / fh, w / fw, h / fh))
    vals = mat.to_numpy(dtype=float)
    vmax = float(np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else 1.0
    vmax = vmax or 1.0
    norm = Normalize(-vmax, vmax)
    cmap_obj = plt.get_cmap(cmap or current_style().diff).copy()
    cmap_obj.set_bad("#EDEDED")
    mesh = ax.pcolormesh(
        np.ma.masked_invalid(vals),
        cmap=cmap_obj,
        norm=norm,
        edgecolors="white",
        linewidth=0.6,
    )
    ax.invert_yaxis()
    ax.set_xticks(np.arange(n_cols) + 0.5, timepoints)
    ax.set_yticks(np.arange(n_rows) + 0.5, mat.index)
    ax.tick_params(length=0, pad=4)
    ax.set_xlabel("Timepoint")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    for spine in ax.spines.values():
        spine.set(visible=True, color="#BDBDBD", linewidth=0.5)

    for (i, j), v in np.ndenumerate(vals):
        r, g, b, _ = mesh.cmap(norm(v))
        dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.55
        txt_col = "white" if dark else INK
        is_sig = (
            sig_mat is not None
            and pd.notna(sig_mat.iat[i, j])
            and float(sig_mat.iat[i, j]) < fdr_thresh
        )
        if annotate and v != 0:
            label = f"{v:+.2g}{'*' if is_sig else ''}"
            ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=6.5, color=txt_col)
        elif is_sig:
            ax.text(j + 0.5, i + 0.53, "*", ha="center", va="center", fontsize=10, color=txt_col)

    cbar_h = min(1.4, h)
    cax = fig.add_axes(((fw - 0.65) / fw, (bottom + (h - cbar_h) / 2) / fh, 0.10 / fw, cbar_h / fh))
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.outline.set_visible(False)
    cbar.locator = plt.MaxNLocator(4)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.set_label(f"Δ ({treated} − {control})", fontsize=7.5)
    return fig


@pub_style
def pathway_trajectory(
    res: dict,
    pathways: str | list[str] | None = None,
    *,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    cluster: str | None = None,
    role: str = "both",
    mode: str = "groups",
    overlay: bool = False,
    top_n: int = 6,
    ncols: int = 3,
    show_sem: bool = True,
    palette: dict[str, str] | list[str] | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Temporal trajectory of one or more signaling pathways across timepoints.

    Parameters
    ----------
    res
        Output dictionary from :func:`sctruechat.tl.compare_timecourse`.
    pathways
        Pathway name or list of pathway names. Defaults to the ``top_n`` pathways
        with the largest ``|delta_score|`` across timepoints.
    sources, targets
        Optional sender/receiver cluster filter.
    cluster, role
        Optional single-cluster focus (``role="outgoing" | "incoming" | "both"``).
    mode
        - ``"groups"``: plots Control (dashed) and Treated (solid) lines on each
          panel, with optional donor SEM shading when ``donor_key`` was used.
        - ``"delta"``: plots ``Δ = Treated − Control`` relative to a zero baseline.
    overlay
        When ``mode="delta"`` and ``overlay=True``, draws all selected pathways on
        one shared axis to compare early vs. late response timing directly.
    """
    if mode not in {"groups", "delta"}:
        raise ValueError(f"Unknown mode {mode!r}. Choose from 'groups', 'delta'.")
    if role not in {"both", "outgoing", "incoming"}:
        raise ValueError(f"Unknown role {role!r}. Choose from 'both', 'outgoing', 'incoming'.")

    timepoints, control, treated, _ = _check_timecourse(res)
    use_edge_filter = sources is not None or targets is not None or cluster is not None

    if use_edge_filter:
        df = res["pathway"].copy()
        if "composition" in df.columns:
            df = df.loc[df["composition"] == "shared"]
        if cluster is not None:
            if role == "outgoing":
                df = df.loc[df["source"] == cluster]
            elif role == "incoming":
                df = df.loc[df["target"] == cluster]
            else:
                df = df.loc[(df["source"] == cluster) | (df["target"] == cluster)]
        if sources is not None:
            src_set = {sources} if isinstance(sources, str) else set(sources)
            df = df.loc[df["source"].isin(src_set)]
        if targets is not None:
            tgt_set = {targets} if isinstance(targets, str) else set(targets)
            df = df.loc[df["target"].isin(tgt_set)]
        if df.empty:
            raise ValueError("No pathway rows match the specified cluster/source/target filter.")
        pw_df = (
            df.groupby(["timepoint", "pathway_name"], observed=True)[
                ["score_control", "score_treated"]
            ]
            .sum()
            .reset_index()
        )
        pw_df["delta_score"] = pw_df["score_treated"] - pw_df["score_control"]
    else:
        pw_df = res["pathway_summary"].copy()

    if pathways is None:
        ranked = pw_df.groupby("pathway_name", observed=True)["delta_score"].apply(
            lambda s: float(s.abs().max())
        )
        pw_list = ranked.nlargest(top_n).index.tolist()
    elif isinstance(pathways, str):
        pw_list = [pathways]
    else:
        pw_list = list(pathways)

    if not pw_list:
        raise ValueError("No pathways available to plot.")
    missing = [p for p in pw_list if p not in set(pw_df["pathway_name"])]
    if missing:
        raise ValueError(f"Pathway(s) not found: {missing}.")

    x = np.arange(len(timepoints))
    cond_colors = current_style().cond

    scope = ""
    if cluster is not None:
        scope = f" ({cluster}, {role})"
    elif sources is not None or targets is not None:
        s_txt = sources if isinstance(sources, str) else ",".join(sources or ["all"])
        t_txt = targets if isinstance(targets, str) else ",".join(targets or ["all"])
        scope = f" ({s_txt} → {t_txt})"

    if mode == "delta" and overlay:
        fig, ax = plt.subplots(figsize=figsize or (5.4, 3.6))
        colors = get_palette(pw_list, palette)
        ax.axhline(0.0, color=MUTED, lw=0.8, ls="--", zorder=1)
        for pw in pw_list:
            sub = pw_df.loc[pw_df["pathway_name"] == pw].set_index("timepoint").reindex(timepoints)
            y = sub["delta_score"].to_numpy(dtype=float)
            ax.plot(x, y, "-o", lw=1.8, ms=4.5, color=colors[pw], label=pw)
        ax.set_xticks(x, timepoints)
        ax.set_xlabel("Timepoint")
        ax.set_ylabel(f"Δ score ({treated} − {control})")
        ax.set_title(f"Pathway dynamics{scope}")
        ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left")
        fig.tight_layout()
        return fig

    n_panels = len(pw_list)
    n_cols_eff = min(ncols, n_panels)
    n_rows = math.ceil(n_panels / n_cols_eff)
    fig, axes = plt.subplots(
        n_rows,
        n_cols_eff,
        figsize=figsize or (2.9 * n_cols_eff + 0.6, 2.3 * n_rows + 0.5),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    has_sem = show_sem and (not use_edge_filter) and ("sem_control" in pw_df.columns)
    for ax, pw in zip(axes_flat, pw_list):
        sub = pw_df.loc[pw_df["pathway_name"] == pw].set_index("timepoint").reindex(timepoints)
        if mode == "groups":
            yc = sub["score_control"].to_numpy(dtype=float)
            yt = sub["score_treated"].to_numpy(dtype=float)
            ax.plot(x, yc, "--o", lw=1.5, ms=4.0, color=cond_colors[0], label=control)
            ax.plot(x, yt, "-o", lw=1.8, ms=4.5, color=cond_colors[1], label=treated)
            if has_sem:
                sc = sub["sem_control"].fillna(0.0).to_numpy(dtype=float)
                st = sub["sem_treated"].fillna(0.0).to_numpy(dtype=float)
                ax.fill_between(x, np.maximum(yc - sc, 0.0), yc + sc, color=cond_colors[0], alpha=0.16)
                ax.fill_between(x, np.maximum(yt - st, 0.0), yt + st, color=cond_colors[1], alpha=0.18)
            ax.set_ylabel("Pathway score")
        else:
            yd = sub["delta_score"].to_numpy(dtype=float)
            ax.axhline(0.0, color=MUTED, lw=0.8, ls="--", zorder=1)
            ax.plot(x, yd, "-o", lw=1.8, ms=4.5, color=cond_colors[1])
            ax.fill_between(x, 0.0, yd, where=np.isfinite(yd) & (yd >= 0), color=cond_colors[1], alpha=0.15, interpolate=True)
            ax.fill_between(x, 0.0, yd, where=np.isfinite(yd) & (yd < 0), color=cond_colors[0], alpha=0.15, interpolate=True)
            ax.set_ylabel(f"Δ ({treated} − {control})")
        ax.set_xticks(x, timepoints)
        ax.set_title(pw, fontsize=9)

    for ax in axes_flat[n_panels:]:
        ax.axis("off")

    if mode == "groups":
        handles = [
            Line2D([], [], color=cond_colors[0], lw=1.5, ls="--", marker="o", ms=4, label=control),
            Line2D([], [], color=cond_colors[1], lw=1.8, ls="-", marker="o", ms=4.5, label=treated),
        ]
        fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    if scope:
        fig.suptitle(f"Pathway trajectories{scope}", fontsize=10, y=1.06 if mode == "groups" else 1.02)
    fig.tight_layout()
    return fig


@pub_style
def cluster_trajectory(
    res: dict,
    clusters: str | list[str] | None = None,
    *,
    pathway: str | None = None,
    mode: str = "groups",
    ncols: int = 3,
    show_sem: bool = True,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Characteristic outgoing and incoming signaling trajectories per cluster.

    Parameters
    ----------
    res
        Output dictionary from :func:`sctruechat.tl.compare_timecourse`.
    clusters
        Cluster name or list of cluster names. Defaults to all clusters ordered
        by peak absolute change across timepoints.
    pathway
        Optional pathway name to inspect a cluster's outgoing/incoming changes
        within that single pathway.
    mode
        - ``"groups"``: two columns per cluster (Outgoing | Incoming), showing
          Control (dashed) vs. Treated (solid) with optional donor SEM shading.
        - ``"delta"``: one panel per cluster overlaying ``Δ Outgoing`` (solid)
          and ``Δ Incoming`` (dashed) against a zero baseline.
    """
    if mode not in {"groups", "delta"}:
        raise ValueError(f"Unknown mode {mode!r}. Choose from 'groups', 'delta'.")

    timepoints, control, treated, _ = _check_timecourse(res)
    if pathway is not None:
        cp = res["cluster_pathway"]
        cl_df = cp.loc[cp["pathway_name"] == pathway].copy()
        if cl_df.empty:
            raise ValueError(f"Pathway {pathway!r} not found in timecourse results.")
    else:
        cl_df = res["cluster_summary"].copy()

    if cl_df.empty:
        raise ValueError("Cluster summary is empty.")

    if clusters is None:
        ranked = cl_df.groupby("cluster", observed=True)["delta_total"].apply(
            lambda s: float(s.abs().max())
        )
        cl_list = ranked.sort_values(ascending=False).index.tolist()
    elif isinstance(clusters, str):
        cl_list = [clusters]
    else:
        cl_list = list(clusters)

    missing = [c for c in cl_list if c not in set(cl_df["cluster"])]
    if missing:
        raise ValueError(f"Cluster(s) not found: {missing}.")

    x = np.arange(len(timepoints))
    cond_colors = current_style().cond
    mid_colors = current_style().mid
    pw_tag = f" ({pathway})" if pathway is not None else ""

    if mode == "delta":
        n_panels = len(cl_list)
        n_cols_eff = min(ncols, n_panels)
        n_rows = math.ceil(n_panels / n_cols_eff)
        fig, axes = plt.subplots(
            n_rows,
            n_cols_eff,
            figsize=figsize or (2.9 * n_cols_eff + 0.6, 2.3 * n_rows + 0.5),
            squeeze=False,
        )
        axes_flat = axes.ravel()
        for ax, cl in zip(axes_flat, cl_list):
            sub = cl_df.loc[cl_df["cluster"] == cl].set_index("timepoint").reindex(timepoints)
            y_out = sub["delta_outgoing"].fillna(0.0).to_numpy(dtype=float)
            y_in = sub["delta_incoming"].fillna(0.0).to_numpy(dtype=float)
            ax.axhline(0.0, color=MUTED, lw=0.8, ls=":", zorder=1)
            ax.plot(x, y_out, "-o", lw=1.8, ms=4.5, color=mid_colors[0], label="Δ Outgoing")
            ax.plot(x, y_in, "--s", lw=1.6, ms=4.0, color=mid_colors[1], label="Δ Incoming")
            ax.set_xticks(x, timepoints)
            ax.set_ylabel(f"Δ ({treated} − {control})")
            ax.set_title(cl, fontsize=9)
        for ax in axes_flat[n_panels:]:
            ax.axis("off")
        handles = [
            Line2D([], [], color=mid_colors[0], lw=1.8, ls="-", marker="o", ms=4.5, label="Δ Outgoing"),
            Line2D([], [], color=mid_colors[1], lw=1.6, ls="--", marker="s", ms=4.0, label="Δ Incoming"),
        ]
        fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
        if pw_tag:
            fig.suptitle(f"Cluster signaling changes{pw_tag}", fontsize=10, y=1.06)
        fig.tight_layout()
        return fig

    # mode == "groups": 2 columns (Outgoing | Incoming) per cluster
    n_rows = len(cl_list)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=figsize or (6.2, 2.2 * n_rows + 0.6),
        squeeze=False,
    )
    has_sem = show_sem and (pathway is None) and ("sem_outgoing_control" in cl_df.columns)
    for row_i, cl in enumerate(cl_list):
        sub = cl_df.loc[cl_df["cluster"] == cl].set_index("timepoint").reindex(timepoints)
        for col_i, role_name in enumerate(("outgoing", "incoming")):
            ax = axes[row_i, col_i]
            yc = sub[f"{role_name}_control"].fillna(0.0).to_numpy(dtype=float)
            yt = sub[f"{role_name}_treated"].fillna(0.0).to_numpy(dtype=float)
            ax.plot(x, yc, "--o", lw=1.5, ms=4.0, color=cond_colors[0], label=control)
            ax.plot(x, yt, "-o", lw=1.8, ms=4.5, color=cond_colors[1], label=treated)
            if has_sem:
                sc = sub[f"sem_{role_name}_control"].fillna(0.0).to_numpy(dtype=float)
                st = sub[f"sem_{role_name}_treated"].fillna(0.0).to_numpy(dtype=float)
                ax.fill_between(x, np.maximum(yc - sc, 0.0), yc + sc, color=cond_colors[0], alpha=0.16)
                ax.fill_between(x, np.maximum(yt - st, 0.0), yt + st, color=cond_colors[1], alpha=0.18)
            ax.set_xticks(x, timepoints)
            if row_i == 0:
                ax.set_title(f"{role_name.capitalize()}{pw_tag}", fontsize=9.5)
            if col_i == 0:
                ax.set_ylabel(f"{cl}\nScore")
            else:
                ax.set_ylabel("Score")
    handles = [
        Line2D([], [], color=cond_colors[0], lw=1.5, ls="--", marker="o", ms=4, label=control),
        Line2D([], [], color=cond_colors[1], lw=1.8, ls="-", marker="o", ms=4.5, label=treated),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    return fig


@pub_style
def timepoint_diff_network(
    res: dict,
    *,
    pathway: str | None = None,
    cluster: str | None = None,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
    kind: str = "circle",
    top_edges: int | None = 30,
    palette: dict[str, str] | list[str] | None = None,
    cmap: str | Colormap | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Synchronized differential networks across all timepoints (Treated − Control).

    All panels share one cell-type layout and one color/edge-width scale so the
    emergence and propagation of treatment effects can be read directly left to right.
    Pass ``pathway`` to inspect one pathway, or ``cluster`` (or ``sources``/``targets``)
    to focus on edges involving specific clusters.
    """
    if kind not in {"circle", "heatmap"}:
        raise ValueError(f"Unknown kind {kind!r}. Choose from 'circle', 'heatmap'.")

    timepoints, control, treated, cells = _check_timecourse(res)
    df_all = res["pathway"].copy()
    absent_by_tp: dict[str, set[str]] = {tp: set() for tp in timepoints}
    if "composition" in df_all.columns:
        for tp in timepoints:
            sub_sh = df_all.loc[(df_all["timepoint"] == tp) & (df_all["composition"] == "shared")]
            sh_cts = set(sub_sh["source"]).union(sub_sh["target"])
            absent_by_tp[tp] = set(cells) - sh_cts
        df = df_all.loc[df_all["composition"] == "shared"].copy()
    else:
        df = df_all
    if pathway is not None:
        df = df.loc[df["pathway_name"] == pathway]
        if df.empty:
            raise ValueError(f"Pathway {pathway!r} not found in shared timecourse results.")
    if cluster is not None:
        df = df.loc[(df["source"] == cluster) | (df["target"] == cluster)]
    if sources is not None:
        src_set = {sources} if isinstance(sources, str) else set(sources)
        df = df.loc[df["source"].isin(src_set)]
    if targets is not None:
        tgt_set = {targets} if isinstance(targets, str) else set(targets)
        df = df.loc[df["target"].isin(tgt_set)]

    mats = {
        tp: edge_matrix(df.loc[df["timepoint"] == tp], "delta_score", cells) for tp in timepoints
    }
    n_tp = len(timepoints)
    header = f"{pathway or 'Aggregated'} differential network ({treated} − {control})"
    if cluster is not None:
        header = f"{cluster} — {header}"

    if kind == "heatmap":
        vmax = max((float(m.abs().to_numpy().max()) for m in mats.values()), default=0.0) or 1.0
        norm = Normalize(-vmax, vmax)
        cmap_obj = plt.get_cmap(cmap or current_style().diff).copy()
        cmap_obj.set_bad("#EDEDED")
        cell_sz = max(2.2, 0.32 * len(cells) + 0.9)
        fig, axes = plt.subplots(
            1, n_tp, figsize=figsize or (cell_sz * n_tp + 1.0, cell_sz + 0.7), squeeze=False
        )
        axes_row = axes[0]
        mesh = None
        for idx, (ax, tp) in enumerate(zip(axes_row, timepoints)):
            vals = mats[tp].to_numpy(dtype=float).copy()
            abs_cts = absent_by_tp[tp]
            if abs_cts:
                for c_i, c in enumerate(cells):
                    if c in abs_cts:
                        vals[c_i, :] = np.nan
                        vals[:, c_i] = np.nan
            masked = np.ma.masked_where(np.isnan(vals) | (vals == 0.0), vals)
            mesh = ax.pcolormesh(
                masked,
                cmap=cmap_obj,
                norm=norm,
                edgecolors="white",
                linewidth=0.5,
            )
            ax.invert_yaxis()
            ax.set_xticks(np.arange(len(cells)) + 0.5, cells, rotation=90)
            ax.set_yticks(np.arange(len(cells)) + 0.5, cells if idx == 0 else [])
            ax.tick_params(length=0, pad=2)
            ax.set_title(tp, fontsize=9.5)
            ax.set_xlabel("Receiver")
            if idx == 0:
                ax.set_ylabel("Sender")
            for spine in ax.spines.values():
                spine.set(visible=True, color="#BDBDBD", linewidth=0.5)
        fig.suptitle(header, fontsize=10, y=1.02)
        fig.tight_layout(rect=(0.0, 0.0, 0.93, 0.96))
        if mesh is not None:
            cax = fig.add_axes((0.94, 0.22, 0.015, 0.56))
            cbar = fig.colorbar(mesh, cax=cax)
            cbar.outline.set_visible(False)
            cbar.set_label(f"Δ ({treated} − {control})", fontsize=7.5)
        return fig

    # kind == "circle": shared node layout, shared max_w and max_strength
    colors = get_palette(cells, palette)
    cond = current_style().cond
    edges_map: dict[str, pd.DataFrame] = {}
    for tp in timepoints:
        sub_tp = df.loc[df["timepoint"] == tp]
        if sub_tp.empty or float(sub_tp["delta_score"].abs().max()) == 0.0:
            edges_map[tp] = pd.DataFrame(columns=["source", "target", "weight"])
        else:
            edges_map[tp] = edge_table(sub_tp, "delta_score", top_edges)
    strength_map = {
        tp: mats[tp].abs().sum(axis=1) + mats[tp].abs().sum(axis=0) for tp in timepoints
    }
    max_w = max(
        (float(e["weight"].abs().max()) for e in edges_map.values() if not e.empty),
        default=1.0,
    )
    max_strength = max((float(s.max()) for s in strength_map.values()), default=1.0) or 1.0

    fig, axes = plt.subplots(
        1, n_tp, figsize=figsize or (4.1 * n_tp + 1.1, 4.2), squeeze=False
    )
    axes_row = axes[0]
    for idx, (ax, tp) in enumerate(zip(axes_row, timepoints)):
        e = edges_map[tp]
        _draw_circle(
            ax,
            e,
            int((mats[tp] != 0).to_numpy().sum()),
            strength_map[tp],
            colors,
            [cond[int(w > 0)] for w in e["weight"]],
            tp,
            "Change" if idx == n_tp - 1 else None,
            [
                Line2D([], [], color=cond[1], lw=2.5, label=f"Up in {treated}"),
                Line2D([], [], color=cond[0], lw=2.5, label=f"Down in {treated}"),
            ]
            if idx == n_tp - 1
            else None,
            max_w=max_w,
            max_strength=max_strength,
            absent=frozenset(absent_by_tp[tp]),
        )
        if e.empty:
            ax.text(
                0.5, 0.5, "No differential\nsignal", transform=ax.transAxes,
                ha="center", va="center", fontsize=8, color=MUTED,
            )
    fig.suptitle(header, fontsize=10, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 0.92, 0.94))
    return fig

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, ttest_ind, ttest_rel

from ._multi import compare_multi_conditions


def _empty_timecourse_tables() -> dict[str, pd.DataFrame]:
    return {
        "lr": pd.DataFrame(
            columns=[
                "timepoint",
                "source",
                "target",
                "interaction_name",
                "pathway_name",
                "ligand",
                "receptor",
                "score_control",
                "score_treated",
                "delta_score",
                "log2fc_score",
                "detection_control",
                "detection_treated",
            ]
        ),
        "pathway": pd.DataFrame(
            columns=[
                "timepoint",
                "source",
                "target",
                "pathway_name",
                "score_control",
                "score_treated",
                "delta_score",
                "log2fc_score",
            ]
        ),
        "pathway_summary": pd.DataFrame(
            columns=[
                "timepoint",
                "pathway_name",
                "score_control",
                "score_treated",
                "delta_score",
                "log2fc_score",
            ]
        ),
        "cluster_summary": pd.DataFrame(
            columns=[
                "timepoint",
                "cluster",
                "outgoing_control",
                "outgoing_treated",
                "delta_outgoing",
                "incoming_control",
                "incoming_treated",
                "delta_incoming",
                "total_control",
                "total_treated",
                "delta_total",
            ]
        ),
        "cluster_pathway": pd.DataFrame(
            columns=[
                "timepoint",
                "cluster",
                "pathway_name",
                "outgoing_control",
                "outgoing_treated",
                "delta_outgoing",
                "incoming_control",
                "incoming_treated",
                "delta_incoming",
                "total_control",
                "total_treated",
                "delta_total",
            ]
        ),
        "summary": pd.DataFrame(
            columns=["timepoint", "group", "n_interactions", "total_strength", "n_pathways"]
        ),
    }


def _compute_donor_pathway_stats(
    adata: ad.AnnData,
    *,
    groupby: str,
    time_key: str,
    group_key: str,
    donor_key: str,
    timepoints: list[str],
    control: str,
    treated: str,
    pathway_summary: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    common_kwargs: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-donor SEM and Treated-vs-Control p-values/FDR at each timepoint."""
    t_str = adata.obs[time_key].astype(str)
    g_str = adata.obs[group_key].astype(str)
    d_str = adata.obs[donor_key].astype(str)

    sep = "\x1f"
    donor_conds: list[str] = []
    cond_meta: dict[str, tuple[str, str, str]] = {}
    for tp in timepoints:
        for grp in (control, treated):
            m = (t_str == tp) & (g_str == grp)
            for donor in sorted(d_str[m].unique().tolist()):
                if int((m & (d_str == donor)).sum()) >= common_kwargs["min_cells"]:
                    key = f"{tp}{sep}{grp}{sep}{donor}"
                    donor_conds.append(key)
                    cond_meta[key] = (tp, grp, donor)

    if len(donor_conds) < 2:
        return pathway_summary, cluster_summary

    tmp_col = "_sctruechat_tc_donor_cond"
    work = adata.copy()
    work.obs[tmp_col] = t_str + sep + g_str + sep + d_str
    donor_kwargs = dict(common_kwargs)
    donor_kwargs["n_draws"] = 1
    res_d = compare_multi_conditions(
        work,
        groupby=groupby,
        condition_key=tmp_col,
        conditions=donor_conds,
        **donor_kwargs,
    )
    pw_d = res_d["pathway"]
    if pw_d.empty:
        return pathway_summary, cluster_summary

    meta_df = pd.DataFrame(
        [(k, *v) for k, v in cond_meta.items()],
        columns=["condition", "timepoint", "group", "donor"],
    )
    pw_d = pw_d.merge(meta_df, on="condition", how="left")

    # 1) Pathway-level donor stats
    pw_tot = (
        pw_d.groupby(["timepoint", "group", "donor", "pathway_name"], observed=True)["pathway_score"]
        .sum()
        .reset_index()
    )
    pw_stats_rows = []
    for (tp, pw), grp_df in pw_tot.groupby(["timepoint", "pathway_name"], observed=True):
        c_s = grp_df.loc[grp_df["group"] == control].set_index("donor")["pathway_score"]
        t_s = grp_df.loc[grp_df["group"] == treated].set_index("donor")["pathway_score"]
        sem_c = float(c_s.std(ddof=1) / np.sqrt(len(c_s))) if len(c_s) >= 2 else np.nan
        sem_t = float(t_s.std(ddof=1) / np.sqrt(len(t_s))) if len(t_s) >= 2 else np.nan
        shared = sorted(set(c_s.index) & set(t_s.index))
        pval = np.nan
        if len(shared) >= 3:
            a_v = np.log1p(c_s.loc[shared].to_numpy(dtype=float))
            b_v = np.log1p(t_s.loc[shared].to_numpy(dtype=float))
            if not np.isclose(a_v, b_v).all():
                pval = float(ttest_rel(b_v, a_v).pvalue)
            else:
                pval = 1.0
        elif len(c_s) >= 2 and len(t_s) >= 2:
            a_v = np.log1p(c_s.to_numpy(dtype=float))
            b_v = np.log1p(t_s.to_numpy(dtype=float))
            if np.ptp(np.concatenate([a_v, b_v])) > 1e-12:
                pval = float(ttest_ind(b_v, a_v, equal_var=False).pvalue)
            else:
                pval = 1.0
        pw_stats_rows.append(
            {
                "timepoint": tp,
                "pathway_name": pw,
                "sem_control": sem_c,
                "sem_treated": sem_t,
                "pvalue": np.nan_to_num(pval, nan=np.nan),
            }
        )
    if pw_stats_rows:
        st_df = pd.DataFrame(pw_stats_rows)
        tested = st_df["pvalue"].notna()
        st_df["fdr"] = np.nan
        if tested.any():
            st_df.loc[tested, "fdr"] = false_discovery_control(
                np.clip(st_df.loc[tested, "pvalue"].to_numpy(dtype=float), 0.0, 1.0), method="bh"
            )
        pathway_summary = pathway_summary.merge(st_df, on=["timepoint", "pathway_name"], how="left")

    # 2) Cluster-level donor SEM
    out_d = (
        pw_d.groupby(["timepoint", "group", "donor", "source"], observed=True)["pathway_score"]
        .sum()
        .reset_index()
        .rename(columns={"source": "cluster", "pathway_score": "outgoing"})
    )
    in_d = (
        pw_d.groupby(["timepoint", "group", "donor", "target"], observed=True)["pathway_score"]
        .sum()
        .reset_index()
        .rename(columns={"target": "cluster", "pathway_score": "incoming"})
    )
    cl_d = out_d.merge(in_d, on=["timepoint", "group", "donor", "cluster"], how="outer").fillna(0.0)
    cl_d["total"] = cl_d["outgoing"] + cl_d["incoming"]
    cl_sem_rows = []
    for (tp, cl), grp_df in cl_d.groupby(["timepoint", "cluster"], observed=True):
        row = {"timepoint": tp, "cluster": cl}
        for grp_name, suffix in ((control, "control"), (treated, "treated")):
            sub = grp_df.loc[grp_df["group"] == grp_name]
            for col in ("outgoing", "incoming", "total"):
                row[f"sem_{col}_{suffix}"] = (
                    float(sub[col].std(ddof=1) / np.sqrt(len(sub))) if len(sub) >= 2 else np.nan
                )
        cl_sem_rows.append(row)
    if cl_sem_rows:
        cluster_summary = cluster_summary.merge(
            pd.DataFrame(cl_sem_rows), on=["timepoint", "cluster"], how="left"
        )

    return pathway_summary, cluster_summary


def compare_timecourse(
    adata: ad.AnnData,
    groupby: str,
    time_key: str,
    group_key: str,
    control: str,
    treated: str,
    timepoints: list[str] | None = None,
    resource: str | pd.DataFrame = "sctruechat_human",
    *,
    donor_key: str | None = None,
    layer: str | None = None,
    use_raw: bool = False,
    input: str = "auto",
    species: str | None = None,
    annotation: str | list[str] | None = None,
    expr_prop: float = 0.0,
    min_expr_cells: int = 5,
    min_cells: int = 5,
    complex_policy: str = "min",
    use_cofactors: bool = True,
    pathway_method: str = "cellchat_sum",
    n_draws: int = 20,
    seed: int = 1337,
) -> dict[str, pd.DataFrame | dict]:
    """Compare Treated vs. Control communication across multiple timepoints.

    Scores all ``timepoint × group`` combinations against a single shared pooled
    reference with equal-cell-count subsampling (via :func:`compare_multi_conditions`),
    then computes ``delta_score = treated - control`` at every timepoint so baseline
    temporal drift in the control arm is subtracted out on a common scale.

    Parameters
    ----------
    adata
        Annotated single-cell expression matrix.
    groupby
        Cell-type column in ``adata.obs``.
    time_key
        Timepoint column in ``adata.obs`` (e.g., ``"timepoint"`` or ``"day"``).
    group_key
        Experimental arm column in ``adata.obs`` (e.g., ``"treatment"``).
    control, treated
        Labels in ``adata.obs[group_key]`` for the reference (control) and
        experimental (treated) arms.
    timepoints
        Ordered sequence of timepoints to include. Defaults to sorted unique
        values in ``adata.obs[time_key]``.
    donor_key
        Optional biological replicate / donor column in ``adata.obs``. When
        provided, adds donor-level SEM, p-values, and BH-FDR to
        ``pathway_summary`` and SEM columns to ``cluster_summary``.

    Returns
    -------
    dict
        - ``"lr"``: per-timepoint LR comparison (``score_control``, ``score_treated``,
          ``delta_score``, ``log2fc_score``).
        - ``"pathway"``: per-timepoint sender × receiver × pathway comparison.
        - ``"pathway_summary"``: per-timepoint pathway total (plus optional donor SEM/FDR).
        - ``"cluster_summary"``: per-timepoint cluster outgoing/incoming/total changes.
        - ``"cluster_pathway"``: per-timepoint cluster × pathway outgoing/incoming changes.
        - ``"summary"``: global interaction counts and total strength per ``(timepoint, group)``.
        - ``"meta"``: metadata dict (``timepoints``, ``control``, ``treated``, ``cell_types``,
          ``has_donors``).
    """
    for col in (groupby, time_key, group_key):
        if col not in adata.obs.columns:
            raise KeyError(f"Column {col!r} not found in adata.obs.")
    if donor_key is not None and donor_key not in adata.obs.columns:
        raise KeyError(f"Column {donor_key!r} not found in adata.obs.")
    if adata.obs[time_key].isna().any():
        raise ValueError(f"Column {time_key!r} in adata.obs contains missing (NaN) values.")
    if adata.obs[group_key].isna().any():
        raise ValueError(f"Column {group_key!r} in adata.obs contains missing (NaN) values.")
    control, treated = str(control), str(treated)
    if control == treated:
        raise ValueError(f"control and treated must be distinct, both are {control!r}.")

    t_series = adata.obs[time_key].astype(str)
    g_series = adata.obs[group_key].astype(str)

    if timepoints is not None:
        tp_list = [str(t) for t in timepoints]
        if len(set(tp_list)) != len(tp_list):
            raise ValueError(f"Duplicate entries in timepoints: {tp_list}.")
    else:
        tp_list = sorted(t_series.unique().tolist())
    if len(tp_list) < 2:
        raise ValueError(f"Need at least 2 timepoints; found {tp_list}.")

    sep = "\x1f"
    cond_list: list[str] = []
    for tp in tp_list:
        for grp in (control, treated):
            n_cells_cg = int(((t_series == tp) & (g_series == grp)).sum())
            if n_cells_cg == 0:
                raise ValueError(
                    f"Timepoint {tp!r} with group {grp!r} has 0 cells in adata.obs."
                )
            cond_list.append(f"{tp}{sep}{grp}")

    tmp_col = "_sctruechat_tc_cond"
    work = adata.copy()
    work.obs[tmp_col] = t_series + sep + g_series

    common_kwargs = dict(
        resource=resource,
        layer=layer,
        use_raw=use_raw,
        input=input,
        species=species,
        annotation=annotation,
        expr_prop=expr_prop,
        min_expr_cells=min_expr_cells,
        min_cells=min_cells,
        complex_policy=complex_policy,
        use_cofactors=use_cofactors,
        pathway_method=pathway_method,
        n_draws=n_draws,
        seed=seed,
    )
    multi = compare_multi_conditions(
        work,
        groupby=groupby,
        condition_key=tmp_col,
        conditions=cond_list,
        **common_kwargs,
    )

    lr_raw = multi["lr"]
    pw_raw = multi["pathway"]
    sum_raw = multi["summary"]

    if lr_raw.empty or pw_raw.empty:
        out = _empty_timecourse_tables()
        out["meta"] = {
            "timepoints": tp_list,
            "control": control,
            "treated": treated,
            "cell_types": [],
            "has_donors": False,
        }
        return out

    def _split_cond(df: pd.DataFrame) -> pd.DataFrame:
        parts = df["condition"].str.split(sep, n=1, expand=True)
        return df.assign(timepoint=parts[0], group=parts[1])

    lr_s = _split_cond(lr_raw)
    pw_s = _split_cond(pw_raw)
    sum_s = _split_cond(sum_raw).drop(columns=["condition"])
    sum_s = sum_s[["timepoint", "group", "n_interactions", "total_strength", "n_pathways"]]

    # Paired Treated vs Control LR table per timepoint
    lr_keys = [
        "timepoint",
        "source",
        "target",
        "interaction_name",
        "pathway_name",
        "ligand",
        "receptor",
    ]
    lr_ctrl = lr_s.loc[lr_s["group"] == control, [*lr_keys, "natmi_spec", "detection"]].rename(
        columns={"natmi_spec": "score_control", "detection": "detection_control"}
    )
    lr_trt = lr_s.loc[lr_s["group"] == treated, [*lr_keys, "natmi_spec", "detection"]].rename(
        columns={"natmi_spec": "score_treated", "detection": "detection_treated"}
    )
    lr_df = lr_ctrl.merge(lr_trt, on=lr_keys, how="outer")
    for col in ("score_control", "score_treated", "detection_control", "detection_treated"):
        lr_df[col] = lr_df[col].fillna(0.0)
    lr_df["delta_score"] = lr_df["score_treated"] - lr_df["score_control"]
    lr_df["log2fc_score"] = np.log2((lr_df["score_treated"] + 1e-6) / (lr_df["score_control"] + 1e-6))

    # Paired Treated vs Control pathway edge table per timepoint
    pw_keys = ["timepoint", "source", "target", "pathway_name"]
    pw_ctrl = pw_s.loc[pw_s["group"] == control, [*pw_keys, "pathway_score"]].rename(
        columns={"pathway_score": "score_control"}
    )
    pw_trt = pw_s.loc[pw_s["group"] == treated, [*pw_keys, "pathway_score"]].rename(
        columns={"pathway_score": "score_treated"}
    )
    pw_df = pw_ctrl.merge(pw_trt, on=pw_keys, how="outer")
    pw_df["score_control"] = pw_df["score_control"].fillna(0.0)
    pw_df["score_treated"] = pw_df["score_treated"].fillna(0.0)
    pw_df["delta_score"] = pw_df["score_treated"] - pw_df["score_control"]
    pw_df["log2fc_score"] = np.log2((pw_df["score_treated"] + 1e-6) / (pw_df["score_control"] + 1e-6))

    # Pathway summary across all edges per (timepoint, pathway_name)
    pw_sum = (
        pw_df.groupby(["timepoint", "pathway_name"], observed=True)[
            ["score_control", "score_treated"]
        ]
        .sum()
        .reset_index()
    )
    pw_sum["delta_score"] = pw_sum["score_treated"] - pw_sum["score_control"]
    pw_sum["log2fc_score"] = np.log2(
        (pw_sum["score_treated"] + 1e-6) / (pw_sum["score_control"] + 1e-6)
    )

    # Cluster summary (outgoing, incoming, total per timepoint × cluster)
    out_cl = (
        pw_df.groupby(["timepoint", "source"], observed=True)[["score_control", "score_treated"]]
        .sum()
        .reset_index()
        .rename(
            columns={
                "source": "cluster",
                "score_control": "outgoing_control",
                "score_treated": "outgoing_treated",
            }
        )
    )
    in_cl = (
        pw_df.groupby(["timepoint", "target"], observed=True)[["score_control", "score_treated"]]
        .sum()
        .reset_index()
        .rename(
            columns={
                "target": "cluster",
                "score_control": "incoming_control",
                "score_treated": "incoming_treated",
            }
        )
    )
    cl_sum = out_cl.merge(in_cl, on=["timepoint", "cluster"], how="outer").fillna(0.0)
    cl_sum["delta_outgoing"] = cl_sum["outgoing_treated"] - cl_sum["outgoing_control"]
    cl_sum["delta_incoming"] = cl_sum["incoming_treated"] - cl_sum["incoming_control"]
    cl_sum["total_control"] = cl_sum["outgoing_control"] + cl_sum["incoming_control"]
    cl_sum["total_treated"] = cl_sum["outgoing_treated"] + cl_sum["incoming_treated"]
    cl_sum["delta_total"] = cl_sum["total_treated"] - cl_sum["total_control"]

    # Cluster × pathway summary (characteristic pathway changes per cluster)
    out_cp = (
        pw_df.groupby(["timepoint", "source", "pathway_name"], observed=True)[
            ["score_control", "score_treated"]
        ]
        .sum()
        .reset_index()
        .rename(
            columns={
                "source": "cluster",
                "score_control": "outgoing_control",
                "score_treated": "outgoing_treated",
            }
        )
    )
    in_cp = (
        pw_df.groupby(["timepoint", "target", "pathway_name"], observed=True)[
            ["score_control", "score_treated"]
        ]
        .sum()
        .reset_index()
        .rename(
            columns={
                "target": "cluster",
                "score_control": "incoming_control",
                "score_treated": "incoming_treated",
            }
        )
    )
    cl_pw = out_cp.merge(in_cp, on=["timepoint", "cluster", "pathway_name"], how="outer").fillna(0.0)
    cl_pw["delta_outgoing"] = cl_pw["outgoing_treated"] - cl_pw["outgoing_control"]
    cl_pw["delta_incoming"] = cl_pw["incoming_treated"] - cl_pw["incoming_control"]
    cl_pw["total_control"] = cl_pw["outgoing_control"] + cl_pw["incoming_control"]
    cl_pw["total_treated"] = cl_pw["outgoing_treated"] + cl_pw["incoming_treated"]
    cl_pw["delta_total"] = cl_pw["total_treated"] - cl_pw["total_control"]

    # Order timepoints consistently as categorical for clean sorting
    tp_order = {tp: i for i, tp in enumerate(tp_list)}
    for df in (lr_df, pw_df, pw_sum, cl_sum, cl_pw, sum_s):
        df["_tp_ord"] = df["timepoint"].map(tp_order)
        df.sort_values("_tp_ord", kind="mergesort", inplace=True, ignore_index=True)
        df.drop(columns=["_tp_ord"], inplace=True)

    has_donors = False
    if donor_key is not None:
        pw_sum, cl_sum = _compute_donor_pathway_stats(
            adata,
            groupby=groupby,
            time_key=time_key,
            group_key=group_key,
            donor_key=donor_key,
            timepoints=tp_list,
            control=control,
            treated=treated,
            pathway_summary=pw_sum,
            cluster_summary=cl_sum,
            common_kwargs=common_kwargs,
        )
        has_donors = "sem_control" in pw_sum.columns

    cells = sorted(set(pw_df["source"]).union(pw_df["target"]))
    return {
        "lr": lr_df,
        "pathway": pw_df,
        "pathway_summary": pw_sum,
        "cluster_summary": cl_sum,
        "cluster_pathway": cl_pw,
        "summary": sum_s,
        "meta": {
            "timepoints": tp_list,
            "control": control,
            "treated": treated,
            "cell_types": cells,
            "has_donors": has_donors,
        },
    }

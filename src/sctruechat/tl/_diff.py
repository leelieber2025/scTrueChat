from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu, norm, ttest_rel, wilcoxon

from ..db import load_cofactors, load_resource
from ..db._resource import _infer_species
from ._pathway import aggregate_pathways
from ._score import (
    _aggregate_complex,
    _cofactor_factor,
    _compute_group_stats,
    communicate,
)


def _compute_pooled_lr(
    adata_a: ad.AnnData,
    adata_b: ad.AnnData,
    groupby: str,
    resource: str | pd.DataFrame,
    *,
    layer: str | None,
    use_raw: bool,
    annotation: str | list[str] | None,
    expr_prop: float,
    min_cells: int,
    complex_policy: str,
    use_cofactors: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score conditions A and B against a shared pooled (A + B) reference frame.

    Uses cell-count-invariant full-transcriptome standard deviation (``bg_s_pool``)
    and handles cell types present in only one condition without division by zero.
    """
    res_df = load_resource(resource, annotation=annotation)
    species = _infer_species(resource)
    cofactors = load_cofactors(species) if (use_cofactors and species is not None) else {}

    def _get_X_and_vars(a: ad.AnnData):
        if layer is not None:
            return a.layers[layer], a.var_names
        if use_raw and a.raw is not None:
            return a.raw.X, a.raw.var_names
        return a.X, a.var_names

    Xa, vars_a = _get_X_and_vars(adata_a)
    Xb, vars_b = _get_X_and_vars(adata_b)
    if not vars_a.equals(vars_b):
        raise ValueError("Condition A and Condition B must have identical var_names.")

    la = adata_a.obs[groupby].astype(str).to_numpy()
    lb = adata_b.obs[groupby].astype(str).to_numpy()
    ca = pd.Series(la).value_counts()
    cb = pd.Series(lb).value_counts()
    cell_types = sorted(
        set(ca[ca >= min_cells].index.tolist()) | set(cb[cb >= min_cells].index.tolist())
    )
    if len(cell_types) < 2:
        raise ValueError(f"Need at least 2 cell types with >= {min_cells} cells.")

    gene_to_idx = {g: i for i, g in enumerate(vars_a)}
    ma, pa, bg_ma, bg_sa, na = _compute_group_stats(Xa, la, cell_types)
    mb, pb, bg_mb, bg_sb, nb = _compute_group_stats(Xb, lb, cell_types)

    # Pooled background mean & SD per cell type (weighted by cell counts, SD scale)
    n_tot = np.maximum(na + nb, 1)
    bg_m_pool = (na * bg_ma + nb * bg_mb) / n_tot
    bg_var_pool = (
        na * (bg_sa**2 + (bg_ma - bg_m_pool) ** 2)
        + nb * (bg_sb**2 + (bg_mb - bg_m_pool) ** 2)
    ) / n_tot
    bg_s_pool = np.sqrt(np.maximum(bg_var_pool, 1e-12))

    valid_rows = [
        row
        for row in res_df.itertuples(index=False)
        if all(g in gene_to_idx for g in row.ligand_subunits)
        and all(g in gene_to_idx for g in row.receptor_subunits)
    ]
    if not valid_rows:
        raise ValueError("No ligand-receptor pairs from the resource match adata.var_names.")

    n_ct = len(cell_types)
    ct_arr = np.array(cell_types)
    src_idx = np.repeat(np.arange(n_ct), n_ct)
    tgt_idx = np.tile(np.arange(n_ct), n_ct)

    rec_a, rec_b = [], []
    for row in valid_rows:
        l_ids = [gene_to_idx[g] for g in row.ligand_subunits]
        r_ids = [gene_to_idx[g] for g in row.receptor_subunits]

        l_ma = _aggregate_complex(ma[:, l_ids].T, complex_policy)
        r_ma = _aggregate_complex(ma[:, r_ids].T, complex_policy)
        l_mb = _aggregate_complex(mb[:, l_ids].T, complex_policy)
        r_mb = _aggregate_complex(mb[:, r_ids].T, complex_policy)

        if cofactors:
            l_ma = l_ma * _cofactor_factor(ma, gene_to_idx, cofactors, row.agonist, row.antagonist)
            r_ma = r_ma * _cofactor_factor(
                ma, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
            )
            l_mb = l_mb * _cofactor_factor(mb, gene_to_idx, cofactors, row.agonist, row.antagonist)
            r_mb = r_mb * _cofactor_factor(
                mb, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
            )

        l_pa = pa[:, l_ids].min(axis=1)
        r_pa = pa[:, r_ids].min(axis=1)
        l_pb = pb[:, l_ids].min(axis=1)
        r_pb = pb[:, r_ids].min(axis=1)

        # Pooled NATMI denominator
        l_pool_sum = 0.5 * (l_ma.sum() + l_mb.sum())
        r_pool_sum = 0.5 * (r_ma.sum() + r_mb.sum())
        l_sa = (l_ma / l_pool_sum) if l_pool_sum > 0 else np.zeros(n_ct)
        r_sa = (r_ma / r_pool_sum) if r_pool_sum > 0 else np.zeros(n_ct)
        l_sb = (l_mb / l_pool_sum) if l_pool_sum > 0 else np.zeros(n_ct)
        r_sb = (r_mb / r_pool_sum) if r_pool_sum > 0 else np.zeros(n_ct)

        # Pooled background CDF (SD scale, cell-count invariant)
        l_ca = np.where((l_ma > 0) & (na > 0), norm.cdf(l_ma, loc=bg_m_pool, scale=bg_s_pool), 0.0)
        r_ca = np.where((r_ma > 0) & (na > 0), norm.cdf(r_ma, loc=bg_m_pool, scale=bg_s_pool), 0.0)
        l_cb = np.where((l_mb > 0) & (nb > 0), norm.cdf(l_mb, loc=bg_m_pool, scale=bg_s_pool), 0.0)
        r_cb = np.where((r_mb > 0) & (nb > 0), norm.cdf(r_mb, loc=bg_m_pool, scale=bg_s_pool), 0.0)

        for l_m, r_m, l_p, r_p, l_s, r_s, l_c, r_c, n_arr, rec_list in [
            (l_ma, r_ma, l_pa, r_pa, l_sa, r_sa, l_ca, r_ca, na, rec_a),
            (l_mb, r_mb, l_pb, r_pb, l_sb, r_sb, l_cb, r_cb, nb, rec_b),
        ]:
            mask = (
                (n_arr[src_idx] >= min_cells)
                & (n_arr[tgt_idx] >= min_cells)
                & (l_p[src_idx] >= expr_prop)
                & (r_p[tgt_idx] >= expr_prop)
            )
            if expr_prop == 0.0:
                mask &= (l_m[src_idx] > 0) & (r_m[tgt_idx] > 0)
            if not np.any(mask):
                continue

            s_i = src_idx[mask]
            t_i = tgt_idx[mask]
            natmi_spec = l_s[s_i] * r_s[t_i]
            scseq_cdf = np.minimum(l_c[s_i], r_c[t_i])
            lr_means = 0.5 * (l_m[s_i] + r_m[t_i])
            r_natmi = pd.Series(natmi_spec).rank(pct=True).to_numpy()
            r_scseq = pd.Series(scseq_cdf).rank(pct=True).to_numpy()
            ortho_score = r_natmi * r_scseq

            rec_list.append(
                pd.DataFrame(
                    {
                        "source": ct_arr[s_i],
                        "target": ct_arr[t_i],
                        "interaction_name": row.interaction_name,
                        "pathway_name": row.pathway_name,
                        "ligand": row.ligand,
                        "receptor": row.receptor,
                        "ligand_mean": l_m[s_i],
                        "receptor_mean": r_m[t_i],
                        "lr_means": lr_means,
                        "natmi_spec": natmi_spec,
                        "scseq_cdf": scseq_cdf,
                        "ortho_score": ortho_score,
                    }
                )
            )

    empty_cols = [
        "source", "target", "interaction_name", "pathway_name",
        "ligand", "receptor", "ligand_mean", "receptor_mean",
        "lr_means", "natmi_spec", "scseq_cdf", "ortho_score",
    ]
    df_a = pd.concat(rec_a, ignore_index=True) if rec_a else pd.DataFrame(columns=empty_cols)
    df_b = pd.concat(rec_b, ignore_index=True) if rec_b else pd.DataFrame(columns=empty_cols)
    return df_a, df_b


def _donor_pseudobulk_test(
    adata_a: ad.AnnData,
    adata_b: ad.AnnData,
    groupby: str,
    donor_key: str,
    resource: str | pd.DataFrame,
    *,
    layer: str | None,
    use_raw: bool,
    annotation: str | list[str] | None,
    expr_prop: float,
    min_cells: int,
    complex_policy: str,
    use_cofactors: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Donor-level pseudobulk statistical testing on physical ``lr_means`` scale.

    Tests ``log1p(lr_means)`` (LR level) and mean ``log1p(lr_means)`` (pathway
    level) across donor replicates rather than per-donor internal ranks, so
    values are strictly comparable across donors. Uses paired Wilcoxon signed-rank
    when ``n_shared >= 5``, paired t-test when ``3 <= n_shared < 5`` (avoiding
    Wilcoxon's small-sample p-value floor), and Mann-Whitney U when unpaired,
    followed by Benjamini-Hochberg FDR correction.
    """
    kw = dict(
        groupby=groupby,
        resource=resource,
        layer=layer,
        use_raw=use_raw,
        annotation=annotation,
        expr_prop=expr_prop,
        min_cells=min_cells,
        complex_policy=complex_policy,
        use_cofactors=use_cofactors,
        pathway_method=None,
        key_added=None,
    )

    def _collect_donors(sub_ad: ad.AnnData) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
        lr_by_d, pw_by_d = {}, {}
        for donor in sorted(sub_ad.obs[donor_key].astype(str).unique()):
            d_ad = sub_ad[sub_ad.obs[donor_key].astype(str) == donor]
            try:
                lr_d = communicate(d_ad, **kw)
            except ValueError:
                continue
            lr_by_d[donor] = lr_d
            if lr_d.empty:
                pw_by_d[donor] = pd.DataFrame(columns=["source", "target", "pathway_name", "pw_mean"])
            else:
                pw_by_d[donor] = (
                    lr_d.groupby(["source", "target", "pathway_name"], observed=True, as_index=False)[
                        "lr_means"
                    ]
                    .mean()
                    .rename(columns={"lr_means": "pw_mean"})
                )
        return lr_by_d, pw_by_d

    lr_a_d, pw_a_d = _collect_donors(adata_a)
    lr_b_d, pw_b_d = _collect_donors(adata_b)

    def _test_tables(
        dict_a: dict[str, pd.DataFrame],
        dict_b: dict[str, pd.DataFrame],
        key_cols: list[str],
        val_col: str,
    ) -> pd.DataFrame:
        donors_a = sorted(dict_a.keys())
        donors_b = sorted(dict_b.keys())
        shared = sorted(set(donors_a) & set(donors_b))
        use_paired = len(shared) >= 3

        def _pivot(d_map: dict[str, pd.DataFrame], donors: list[str]) -> pd.DataFrame:
            frames = []
            for d in donors:
                df = d_map[d]
                if df.empty:
                    continue
                tmp = df[key_cols + [val_col]].copy()
                tmp["donor"] = d
                frames.append(tmp)
            if not frames:
                return pd.DataFrame()
            cat = pd.concat(frames, ignore_index=True)
            piv = cat.pivot_table(index=key_cols, columns="donor", values=val_col, fill_value=0.0)
            for d in donors:
                if d not in piv.columns:
                    piv[d] = 0.0
            return piv[donors]

        piv_a = _pivot(dict_a, shared if use_paired else donors_a)
        piv_b = _pivot(dict_b, shared if use_paired else donors_b)
        all_idx = piv_a.index.union(piv_b.index)
        if len(all_idx) == 0:
            return pd.DataFrame(columns=key_cols + ["pvalue", "fdr"])

        piv_a = piv_a.reindex(all_idx, fill_value=0.0)
        piv_b = piv_b.reindex(all_idx, fill_value=0.0)
        arr_a = np.log1p(np.maximum(piv_a.to_numpy(dtype=np.float64), 0.0))
        arr_b = np.log1p(np.maximum(piv_b.to_numpy(dtype=np.float64), 0.0))

        pvals = np.ones(len(all_idx), dtype=np.float64)
        for i in range(len(all_idx)):
            va = arr_a[i]
            vb = arr_b[i]
            if use_paired:
                diff = vb - va
                if not np.allclose(diff, 0.0):
                    try:
                        if len(shared) >= 5:
                            pvals[i] = float(wilcoxon(diff, zero_method="wilcox").pvalue)
                        else:
                            pvals[i] = float(ttest_rel(vb, va).pvalue)
                    except ValueError:
                        pvals[i] = 1.0
            else:
                if len(va) >= 2 and len(vb) >= 2 and not (
                    np.allclose(va, va[0]) and np.allclose(vb, vb[0]) and np.isclose(va[0], vb[0])
                ):
                    pvals[i] = float(mannwhitneyu(vb, va, alternative="two-sided").pvalue)

        pvals_arr = np.nan_to_num(pvals, nan=1.0)
        fdr_arr = false_discovery_control(np.clip(pvals_arr, 0.0, 1.0), method="bh")
        res = pd.DataFrame(list(all_idx), columns=key_cols)
        res["pvalue"] = pvals_arr
        res["fdr"] = fdr_arr
        return res

    lr_stats = _test_tables(lr_a_d, lr_b_d, ["source", "target", "interaction_name"], "lr_means")
    pw_stats = _test_tables(pw_a_d, pw_b_d, ["source", "target", "pathway_name"], "pw_mean")
    return lr_stats, pw_stats


def compare_conditions(
    adata: ad.AnnData,
    groupby: str,
    condition_key: str,
    condition_a: str,
    condition_b: str,
    resource: str | pd.DataFrame = "sctruechat_human",
    *,
    donor_key: str | None = None,
    pooled_reference: bool = True,
    layer: str | None = None,
    use_raw: bool = False,
    annotation: str | list[str] | None = None,
    expr_prop: float = 0.0,
    min_cells: int = 5,
    complex_policy: str = "min",
    use_cofactors: bool = True,
    pathway_method: str = "noisy_or",
) -> dict[str, pd.DataFrame]:
    """Compare cell-cell communication between two conditions (B vs A).

    Decomposes condition differences into two orthogonal, interpretable axes:
    - **Magnitude shift** (``delta_cdf``, ``log2fc_mean``, ``log2fc_ligand``):
      change in within-cell-type strength and mean expression.
    - **Specificity rewiring** (``delta_spec``): redistribution of relative
      specificity across cell types between conditions.

    With ``pooled_reference=True`` (default), both conditions are scored against
    a shared pooled (A + B) reference frame using cell-count-invariant SD
    scaling and safe handling of condition-specific cell types. When
    ``donor_key`` is supplied, donor-level pseudobulk testing on ``log1p(lr_means)``
    + Benjamini-Hochberg FDR is added to prevent single-cell pseudoreplication.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary with keys ``"lr"`` (LR-level diff) and ``"pathway"``
        (pathway-level diff).
    """
    if condition_key not in adata.obs.columns:
        raise KeyError(f"Column {condition_key!r} not found in adata.obs.")
    if donor_key is not None and donor_key not in adata.obs.columns:
        raise KeyError(f"Column {donor_key!r} not found in adata.obs.")

    cond_vals = adata.obs[condition_key].astype(str)
    adata_a = adata[cond_vals == str(condition_a)]
    adata_b = adata[cond_vals == str(condition_b)]
    if adata_a.n_obs == 0 or adata_b.n_obs == 0:
        raise ValueError(
            f"Both conditions must have cells: {condition_a!r} ({adata_a.n_obs}), "
            f"{condition_b!r} ({adata_b.n_obs})."
        )

    if pooled_reference:
        lr_a, lr_b = _compute_pooled_lr(
            adata_a,
            adata_b,
            groupby=groupby,
            resource=resource,
            layer=layer,
            use_raw=use_raw,
            annotation=annotation,
            expr_prop=expr_prop,
            min_cells=min_cells,
            complex_policy=complex_policy,
            use_cofactors=use_cofactors,
        )
    else:
        kw = dict(
            groupby=groupby,
            resource=resource,
            layer=layer,
            use_raw=use_raw,
            annotation=annotation,
            expr_prop=expr_prop,
            min_cells=min_cells,
            complex_policy=complex_policy,
            use_cofactors=use_cofactors,
            pathway_method=None,
            key_added=None,
        )
        lr_a = communicate(adata_a, **kw)
        lr_b = communicate(adata_b, **kw)

    key_cols = ["source", "target", "interaction_name", "pathway_name", "ligand", "receptor"]
    val_cols = ["ligand_mean", "receptor_mean", "lr_means", "natmi_spec", "scseq_cdf", "ortho_score"]

    merged_lr = pd.merge(
        lr_a[key_cols + val_cols],
        lr_b[key_cols + val_cols],
        on=key_cols,
        how="outer",
        suffixes=("_a", "_b"),
    )
    for col in val_cols:
        merged_lr[f"{col}_a"] = merged_lr[f"{col}_a"].fillna(0.0)
        merged_lr[f"{col}_b"] = merged_lr[f"{col}_b"].fillna(0.0)

    eps = 1e-4
    merged_lr["log2fc_mean"] = np.log2(
        (merged_lr["lr_means_b"] + eps) / (merged_lr["lr_means_a"] + eps)
    )
    merged_lr["log2fc_ligand"] = np.log2(
        (merged_lr["ligand_mean_b"] + eps) / (merged_lr["ligand_mean_a"] + eps)
    )
    merged_lr["delta_cdf"] = merged_lr["scseq_cdf_b"] - merged_lr["scseq_cdf_a"]
    merged_lr["delta_spec"] = merged_lr["natmi_spec_b"] - merged_lr["natmi_spec_a"]
    merged_lr["delta_ortho"] = merged_lr["ortho_score_b"] - merged_lr["ortho_score_a"]

    pw_a = aggregate_pathways(lr_a, method=pathway_method)
    pw_b = aggregate_pathways(lr_b, method=pathway_method)
    pw_keys = ["source", "target", "pathway_name"]
    pw_vals = ["pathway_score", "natmi_spec", "scseq_cdf"]

    merged_pw = pd.merge(
        pw_a[pw_keys + pw_vals],
        pw_b[pw_keys + pw_vals],
        on=pw_keys,
        how="outer",
        suffixes=("_a", "_b"),
    )
    for col in pw_vals:
        merged_pw[f"{col}_a"] = merged_pw[f"{col}_a"].fillna(0.0)
        merged_pw[f"{col}_b"] = merged_pw[f"{col}_b"].fillna(0.0)

    merged_pw["delta_pathway"] = merged_pw["pathway_score_b"] - merged_pw["pathway_score_a"]
    merged_pw["delta_cdf"] = merged_pw["scseq_cdf_b"] - merged_pw["scseq_cdf_a"]
    merged_pw["delta_spec"] = merged_pw["natmi_spec_b"] - merged_pw["natmi_spec_a"]

    if donor_key is not None:
        lr_stats, pw_stats = _donor_pseudobulk_test(
            adata_a,
            adata_b,
            groupby=groupby,
            donor_key=donor_key,
            resource=resource,
            layer=layer,
            use_raw=use_raw,
            annotation=annotation,
            expr_prop=expr_prop,
            min_cells=min_cells,
            complex_policy=complex_policy,
            use_cofactors=use_cofactors,
        )
        merged_lr = merged_lr.merge(
            lr_stats, on=["source", "target", "interaction_name"], how="left"
        )
        merged_lr["pvalue"] = merged_lr["pvalue"].fillna(1.0)
        merged_lr["fdr"] = merged_lr["fdr"].fillna(1.0)

        merged_pw = merged_pw.merge(
            pw_stats, on=["source", "target", "pathway_name"], how="left"
        )
        merged_pw["pvalue"] = merged_pw["pvalue"].fillna(1.0)
        merged_pw["fdr"] = merged_pw["fdr"].fillna(1.0)

    merged_lr = merged_lr.sort_values("delta_ortho", key=np.abs, ascending=False).reset_index(
        drop=True
    )
    merged_pw = merged_pw.sort_values("delta_pathway", key=np.abs, ascending=False).reset_index(
        drop=True
    )
    return {"lr": merged_lr, "pathway": merged_pw}

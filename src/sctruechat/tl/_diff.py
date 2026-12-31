from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import false_discovery_control, norm, ttest_ind, ttest_rel

from ..db import load_cofactors, load_resource
from ..db._resource import _infer_species
from ._downstream import compute_differential_downstream
from ._expression import (
    adaptive_min_cells,
    assign_pseudo_replicates,
    cofactor_factor,
    complex_coexpr_ok,
    global_subunit_expr_ok,
    lr_expression,
    resolve_expression_matrix,
    round_significant,
    v3b_side_ref,
    v3b_side_score,
    warn_missing_cofactor_species,
)
from ._pathway import aggregate_pathways
from ._score import _compute_group_stats


def _subsampled_means(
    X: sp.csr_matrix, n_cells: int, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Gene means of ``n_draws`` random subsets of ``n_cells`` rows, ``(n_draws, n_genes)``."""
    n = X.shape[0]
    if n == 0 or n == n_cells:
        mean = np.asarray(X.mean(axis=0)).ravel() if n else np.zeros(X.shape[1])
        return np.tile(mean, (n_draws, 1))
    cols = np.concatenate([rng.choice(n, n_cells, replace=False) for _ in range(n_draws)])
    rows = np.repeat(np.arange(n_draws), n_cells)
    pick = sp.csr_matrix((np.full(len(rows), 1.0 / n_cells), (rows, cols)), shape=(n_draws, n))
    return (pick @ X).toarray()


def _percentile_in(reference: np.ndarray, *values: np.ndarray) -> list[np.ndarray]:
    """Percentile ranks within ``reference``, interpolated so that 0 maps to 0 continuously."""
    knots, counts = np.unique(round_significant(reference), return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2) / len(reference)
    return [np.interp(round_significant(v), np.r_[0.0, knots], np.r_[0.0, ranks]) for v in values]


def _donor_test(a: np.ndarray, b: np.ndarray, paired: bool) -> np.ndarray:
    """Row-wise p-values across donors using paired or Welch t-test on log1p scores."""
    pvals = np.ones(len(a), dtype=np.float64)
    changed = ~np.isclose(a, b).all(axis=1) if paired else np.ptp(np.hstack([a, b]), axis=1) > 1e-12
    if not changed.any():
        return pvals
    if paired:
        pvals[changed] = ttest_rel(b[changed], a[changed], axis=1).pvalue
    else:
        pvals[changed] = ttest_ind(b[changed], a[changed], axis=1, equal_var=False).pvalue
    return np.nan_to_num(pvals, nan=1.0)


def _add_donor_stats(
    table: pd.DataFrame,
    values: np.ndarray,
    donors_a: list[str],
    donors_b: list[str],
) -> pd.DataFrame:
    """Add ``pvalue`` and ``fdr``. ``values`` is ``(n_rows, n_a + n_b)``, NaN = not measured."""
    values = np.log1p(values)
    shared = sorted(set(donors_a) & set(donors_b))
    paired = len(shared) >= 3
    if not paired and min(len(donors_a), len(donors_b)) < 4:
        warnings.warn(
            f"Only {len(donors_a)} vs {len(donors_b)} unpaired donors; statistical power after "
            "multiple-testing correction is limited.",
            UserWarning,
            stacklevel=3,
        )
    cols_a = [donors_a.index(d) for d in shared] if paired else list(range(len(donors_a)))
    cols_b = [donors_b.index(d) for d in shared] if paired else list(range(len(donors_b)))
    a, b = values[:, cols_a], values[:, [len(donors_a) + i for i in cols_b]]

    pvals = np.full(len(table), np.nan)
    # Which donors are measured depends only on the cell-type pair
    for idx in table.groupby(["source", "target"], observed=True).indices.values():
        ok_a, ok_b = ~np.isnan(a[idx[0]]), ~np.isnan(b[idx[0]])
        if paired:
            ok_a = ok_b = ok_a & ok_b
        if min(ok_a.sum(), ok_b.sum()) >= (3 if paired else 2):
            pvals[idx] = _donor_test(a[idx][:, ok_a], b[idx][:, ok_b], paired)
    tested = ~np.isnan(pvals)
    fdr = np.full(len(table), np.nan)
    if tested.any():
        fdr[tested] = false_discovery_control(np.clip(pvals[tested], 0.0, 1.0), method="bh")
    return table.assign(pvalue=pvals, fdr=fdr)


def compare_conditions(
    adata: ad.AnnData,
    groupby: str,
    condition_key: str,
    condition_a: str,
    condition_b: str,
    resource: str | pd.DataFrame = "sctruechat_human",
    *,
    donor_key: str | None = None,
    pseudo_replicates: int | None = None,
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
    pathway_method: str | None = "cellchat_sum",
    downstream: str | pd.DataFrame | None = None,
    downstream_tmin: int = 5,
    n_draws: int = 20,
    seed: int = 1337,
) -> dict[str, pd.DataFrame]:
    """Compare cell-cell communication between two conditions (B vs A).

    Decomposes condition differences into two orthogonal, interpretable axes:

    - **Magnitude shift** (``delta_cdf``, ``log2fc_mean``, ``log2fc_ligand``):
      change in within-cell-type strength and mean expression.
    - **Specificity rewiring** (``delta_spec``): redistribution of relative
      specificity across cell types between conditions.

    Sparse receptors are kept without letting sequencing more cells look like more signaling:

    - **All pairs detected in either condition are scored in both**, using the measured
      expression. Scores go to zero continuously as expression does.
    - **One shared scale**: ``ortho_score`` is the percentile within the pooled (A + B)
      reference of each interaction, so a global up-regulation is not ranked away.
    - **Equal cell numbers**: scores are averaged over ``n_draws`` random subsets in which
      each cell type has the same number of cells in both conditions.

    Parameters
    ----------
    donor_key
        Optional donor column. Adds donor-level pseudobulk tests on ``log1p(lr_means)`` with
        BH FDR: paired ``ttest_rel`` with at least 3 shared donors, else Welch ``ttest_ind``.
        Donors with fewer than ``min_cells`` cells of a cell type are left out for its pairs;
        pairs with too few donors get ``NaN``.
    pseudo_replicates
        Optional integer (e.g. ``3``) for pooled or single-sample datasets without biological
        replicates. Randomly partitions each condition × cell type into ``pseudo_replicates``
        balanced splits to compute within-sample pseudobulk p-values/FDR (with a warning).
    expr_prop
        Minimum fraction of expressing cells, to be met in at least one condition.
    min_cells
        Minimum cells per cell type and condition. A cell type below it in one condition
        counts as absent there.
    n_draws, seed
        Number of cell subsets and random seed.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``"lr"`` and, unless ``pathway_method`` is ``None``, ``"pathway"``. ``*_mean_a/b`` and
        ``lr_means_a/b`` use all cells; scores use equal cell numbers. ``detection_a/b`` is the
        fraction of subsets in which the pair is detected. ``composition`` is ``"shared"`` if
        both cell types are present in both conditions, else ``"a_only"`` or ``"b_only"``: such
        differences reflect which cell types are present, not regulation. Here ``scseq_cdf`` is rescaled so
        that no expression gives 0.
    """
    if groupby not in adata.obs.columns:
        raise KeyError(f"Column {groupby!r} not found in adata.obs.")
    if condition_key not in adata.obs.columns:
        raise KeyError(f"Column {condition_key!r} not found in adata.obs.")
    if adata.obs[condition_key].isna().any():
        raise ValueError(f"Column {condition_key!r} in adata.obs contains missing (NaN) values.")
    if str(condition_a) == str(condition_b):
        raise ValueError(f"condition_a and condition_b must differ, got {condition_a!r}.")
    if donor_key is not None and donor_key not in adata.obs.columns:
        raise KeyError(f"Column {donor_key!r} not found in adata.obs.")
    if n_draws < 1:
        raise ValueError(f"n_draws must be at least 1, got {n_draws}.")

    X, var_names, _ = resolve_expression_matrix(
        adata, layer=layer, use_raw=use_raw, input=input
    )
    X = sp.csr_matrix(X)

    cond = adata.obs[condition_key].astype(str).to_numpy()
    gb_s = adata.obs[groupby]
    valid_gb = gb_s.notna().to_numpy()
    if not valid_gb.all():
        warnings.warn(
            f"Ignoring {int((~valid_gb).sum())} cells with missing (NaN) labels in adata.obs[{groupby!r}].",
            UserWarning,
            stacklevel=2,
        )
    labels = np.where(valid_gb, gb_s.astype(str).to_numpy(), "")
    in_cond = [(cond == str(condition_a)) & valid_gb, (cond == str(condition_b)) & valid_gb]
    if not in_cond[0].any() or not in_cond[1].any():
        raise ValueError(
            f"Both conditions must have cells: {condition_a!r} ({in_cond[0].sum()}), "
            f"{condition_b!r} ({in_cond[1].sum()})."
        )

    # Cell types, and their usable cells per condition
    n_raw = pd.DataFrame([pd.Series(labels[m]).value_counts() for m in in_cond]).fillna(0)
    n_raw = n_raw.loc[:, (n_raw >= min_cells).any()].sort_index(axis=1).astype(int)
    cell_types = [str(c) for c in n_raw.columns]
    n_ct = len(cell_types)
    if n_ct < 2:
        raise ValueError(f"Need at least 2 cell types with >= {min_cells} cells.")
    n = n_raw.to_numpy()
    few = [f"{c} ({i} vs. {j})" for c, i, j in zip(cell_types, *n) if 0 < min(i, j) < min_cells]
    if few:
        warnings.warn(
            f"Fewer than {min_cells} cells in one condition, treated as absent there: "
            f"{', '.join(few)}.",
            stacklevel=2,
        )
    cells = [
        [np.flatnonzero(m & (labels == c)) if k >= min_cells else np.empty(0, int)
         for c, k in zip(cell_types, counts)]
        for m, counts in zip(in_cond, n)
    ]  # fmt: skip

    res_df = load_resource(resource, annotation=annotation)
    eff_species = species or _infer_species(resource) or res_df.attrs.get("species")
    warn_missing_cofactor_species(resource, eff_species, use_cofactors)
    cofactors = load_cofactors(eff_species) if (use_cofactors and eff_species is not None) else {}
    known = set(var_names)
    rows = [
        r for r in res_df.itertuples(index=False)
        if known.issuperset(r.ligand_subunits) and known.issuperset(r.receptor_subunits)
    ]  # fmt: skip
    if not rows:
        raise ValueError("No ligand-receptor pairs from the resource match adata.var_names.")

    # Pooled transcriptome background per cell type
    used = np.concatenate([i for c in cells for i in c])
    _, _, bg_mean, bg_std, _ = _compute_group_stats(X[used], labels[used], cell_types)
    floor = norm.cdf(0.0, bg_mean, bg_std)

    # Means of L-R genes: index 0 uses all cells, 1..n_draws the equal-size subsets
    genes = {g for r in rows for g in (*r.ligand_subunits, *r.receptor_subunits)}
    genes |= {g for group in cofactors.values() for g in group if g in known}
    var_idx = {g: i for i, g in enumerate(var_names)}
    genes = sorted(genes)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    X = X[:, [var_idx[g] for g in genes]].astype(np.float64)
    sizes = [[len(i) for i in c] for c in cells]
    n_equal = np.array([min(i, j) or max(i, j) for i, j in zip(*sizes)])
    rng = np.random.default_rng(seed)
    means = np.zeros((2, 1 + n_draws, n_ct, len(genes)))
    props = np.zeros((2, n_ct, len(genes)))
    for k in range(2):
        for c, idx in enumerate(cells[k]):
            if len(idx):
                sub = X[idx]
                means[k, 0, c] = np.asarray(sub.mean(axis=0)).ravel()
                means[k, 1:, c] = _subsampled_means(sub, int(n_equal[c]), n_draws, rng)
                props[k, c] = np.asarray((sub > 0).mean(axis=0)).ravel()
    means_pool = means[:, 0].mean(axis=0)
    flat_means = means.reshape(-1, len(genes))
    lig, rec = lr_expression(means, rows, gene_to_idx, cofactors, complex_policy)
    lig_pool, rec_pool = lr_expression(means_pool, rows, gene_to_idx, cofactors, complex_policy)

    def strength(expr: np.ndarray) -> np.ndarray:
        return (norm.cdf(expr, bg_mean, bg_std) - floor) / (1.0 - floor)

    names = np.array(cell_types, dtype=object)
    all_s, all_t = np.repeat(np.arange(n_ct), n_ct), np.tile(np.arange(n_ct), n_ct)
    eps = 1.0 / n_equal  # detection limit
    n_mat = np.asarray(sizes, dtype=np.float64)
    n_expr_ct_gene = np.rint((props * n_mat[:, :, None]).sum(axis=0))
    glob_n_by_gene = n_expr_ct_gene.sum(axis=0)
    ct_min_expr = adaptive_min_cells(n_mat.sum(axis=0), min_expr_cells)

    records, row_ids = [], []
    for i, row in enumerate(rows):
        l_ids = [gene_to_idx[g] for g in row.ligand_subunits]
        r_ids = [gene_to_idx[g] for g in row.receptor_subunits]
        if not global_subunit_expr_ok(glob_n_by_gene, l_ids, r_ids, min_expr_cells):
            continue
        if not complex_coexpr_ok(n_expr_ct_gene, l_ids, ct_min_expr) or not complex_coexpr_ok(
            n_expr_ct_gene, r_ids, ct_min_expr
        ):
            continue
        if cofactors:
            cf_l_pool = cofactor_factor(
                means_pool, gene_to_idx, cofactors, row.agonist, row.antagonist
            )
            cf_r_pool = cofactor_factor(
                means_pool, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
            )
            cf_l = cofactor_factor(
                flat_means, gene_to_idx, cofactors, row.agonist, row.antagonist
            ).reshape(means.shape[:-1])
            cf_r = cofactor_factor(
                flat_means, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
            ).reshape(means.shape[:-1])
        else:
            cf_l_pool = cf_r_pool = cf_l = cf_r = 1.0

        l_col, l_row, l_ref = v3b_side_ref(means_pool, l_ids, cf_l_pool)
        r_col, r_row, r_ref = v3b_side_ref(means_pool, r_ids, cf_r_pool)
        l_spec = v3b_side_score(means, l_ids, cf_l, ref=(l_col, l_row))
        r_spec = v3b_side_score(means, r_ids, cf_r, ref=(r_col, r_row))

        lp = props[:, :, l_ids].min(axis=2)[:, all_s]
        rp = props[:, :, r_ids].min(axis=2)[:, all_t]
        l_n_pool = np.rint(props[:, :, l_ids].max(axis=2) * n_mat).sum(axis=0)[all_s]
        r_n_pool = np.rint(props[:, :, r_ids].max(axis=2) * n_mat).sum(axis=0)[all_t]
        seen = (l_spec[:, 0][:, all_s] > 0) & (r_spec[:, 0][:, all_t] > 0)
        keep = (
            (seen & (lp >= expr_prop) & (rp >= expr_prop)).any(axis=0)
            & (l_n_pool >= ct_min_expr[all_s])
            & (r_n_pool >= ct_min_expr[all_t])
        )
        if not keep.any():
            continue
        s, t = all_s[keep], all_t[keep]
        ref_spec = l_ref[s] * r_ref[t]
        ref_cdf = np.minimum(strength(lig_pool[i])[s], strength(rec_pool[i])[t])

        l_draw, r_draw = lig[i, :, 1:], rec[i, :, 1:]  # (condition, draw, cell type)
        spec = l_spec[:, 1:][..., s] * r_spec[:, 1:][..., t]
        cdf = np.minimum(strength(l_draw)[..., s], strength(r_draw)[..., t])
        ortho = _percentile_in(ref_spec, spec)[0] * _percentile_in(ref_cdf, cdf)[0]
        lfc_lig = np.diff(np.log2(l_draw + eps).mean(axis=1), axis=0)[0][s]
        pair_mean = 0.5 * (l_draw[..., s] + eps[s] + r_draw[..., t] + eps[t])
        data = {
            "source": names[s],
            "target": names[t],
            "interaction_name": row.interaction_name,
            "pathway_name": row.pathway_name,
            "ligand": row.ligand,
            "receptor": row.receptor,
        }
        for k, suffix in enumerate("ab"):
            data[f"ligand_mean_{suffix}"] = lig[i, k, 0][s]
            data[f"receptor_mean_{suffix}"] = rec[i, k, 0][t]
            data[f"lr_means_{suffix}"] = 0.5 * (lig[i, k, 0][s] + rec[i, k, 0][t])
            data[f"natmi_spec_{suffix}"] = spec[k].mean(axis=0)
            data[f"scseq_cdf_{suffix}"] = cdf[k].mean(axis=0)
            data[f"ortho_score_{suffix}"] = ortho[k].mean(axis=0)
            data[f"detection_{suffix}"] = (spec[k] > 0).mean(axis=0)
        data["log2fc_mean"] = np.diff(np.log2(pair_mean).mean(axis=1), axis=0)[0]
        data["log2fc_ligand"] = lfc_lig
        records.append(pd.DataFrame(data))
        row_ids.append(np.full(len(s), i))
    if not records:
        raise ValueError("No ligand-receptor pair passes the expression filters.")
    lr = pd.concat(records, ignore_index=True)
    lr["delta_cdf"] = lr["scseq_cdf_b"] - lr["scseq_cdf_a"]
    lr["delta_spec"] = lr["natmi_spec_b"] - lr["natmi_spec_a"]
    lr["delta_ortho"] = lr["ortho_score_b"] - lr["ortho_score_a"]

    # Whether both cell types of a pair are present in both conditions
    absent = [{c for c, k in zip(cell_types, size) if k == 0} for size in sizes]
    not_a, not_b = (lr["source"].isin(x) | lr["target"].isin(x) for x in absent)
    lr["composition"] = np.select([not_a, not_b], ["b_only", "a_only"], "shared")

    pathway = None
    pw_keys = ["source", "target", "pathway_name"]
    if pathway_method is not None:
        score_cols = ["natmi_spec", "scseq_cdf", "ortho_score"]
        per_condition = [
            aggregate_pathways(
                lr[pw_keys].join(lr[[f"{c}_{x}" for c in score_cols]].set_axis(score_cols, axis=1)),
                method=pathway_method,
            )
            .set_index(pw_keys)
            .drop(columns="n_interactions")
            .add_suffix(f"_{x}")
            for x in "ab"
        ]
        pathway = per_condition[0].join(per_condition[1]).reset_index()
        by_pair = lr.drop_duplicates(["source", "target"])[["source", "target", "composition"]]
        pathway = pathway.merge(by_pair, on=["source", "target"])
        pathway["delta_pathway"] = pathway["pathway_score_b"] - pathway["pathway_score_a"]
        pathway["delta_cdf"] = pathway["scseq_cdf_b"] - pathway["scseq_cdf_a"]
        pathway["delta_spec"] = pathway["natmi_spec_b"] - pathway["natmi_spec_a"]

    if donor_key is not None or pseudo_replicates is not None:
        if donor_key is not None:
            donor = adata.obs[donor_key].astype(str).to_numpy()
            valid_d = adata.obs[donor_key].notna().to_numpy()
            donors = [sorted(set(donor[m & valid_d])) for m in in_cond]
        else:
            warnings.warn(
                f"Using {pseudo_replicates} random pseudo-replicates per condition × cell type; "
                "p-values reflect within-sample variability rather than biological replicates.",
                UserWarning,
                stacklevel=2,
            )
            gk = np.where(in_cond[0], "a|", np.where(in_cond[1], "b|", "o|")) + labels
            donor = assign_pseudo_replicates(gk, int(pseudo_replicates), seed=seed)
            donors = [sorted(set(donor[m])) for m in in_cond]
        donor_means = np.full((len(donors[0]) + len(donors[1]), n_ct, len(genes)), np.nan)
        eff_min = min_cells if donor_key is not None else max(2, min_cells // int(pseudo_replicates))
        for d, (k, name) in enumerate((k, x) for k in range(2) for x in donors[k]):
            for c, idx in enumerate(cells[k]):
                idx = idx[donor[idx] == name]
                if len(idx) >= eff_min:
                    donor_means[d, c] = np.asarray(X[idx].mean(axis=0)).ravel()
        d_lig, d_rec = lr_expression(donor_means, rows, gene_to_idx, cofactors, complex_policy)
        ids = np.concatenate(row_ids)
        code = {c: j for j, c in enumerate(cell_types)}
        src, tgt = lr["source"].map(code).to_numpy(int), lr["target"].map(code).to_numpy(int)
        values = 0.5 * (d_lig[ids, :, src] + d_rec[ids, :, tgt])
        lr = _add_donor_stats(lr, values, *donors)
        if pathway is not None:
            per_pw = lr[pw_keys].join(pd.DataFrame(values)).groupby(pw_keys, observed=True).mean()
            per_pw = per_pw.reindex(pd.MultiIndex.from_frame(pathway[pw_keys]))
            pathway = _add_donor_stats(pathway, per_pw.to_numpy(), *donors)

    result = {"lr": lr.sort_values("delta_spec", key=np.abs, ascending=False, ignore_index=True)}
    if pathway is not None:
        result["pathway"] = pathway.sort_values(
            "delta_pathway", key=np.abs, ascending=False, ignore_index=True
        )

    if downstream is not None:
        species_str = eff_species or "human"
        ds_df = compute_differential_downstream(
            adata,
            groupby=groupby,
            condition_key=condition_key,
            condition_a=condition_a,
            condition_b=condition_b,
            downstream=downstream,
            donor_key=donor_key,
            layer=layer,
            use_raw=use_raw,
            input=input,
            min_cells=min_cells,
            species=species_str,
            tmin=downstream_tmin,
        )
        result["downstream"] = ds_df
        ds_cols = [
            "target", "pathway_name", "downstream_score", "downstream_pvalue", "downstream_fdr",
        ]
        if not ds_df.empty:
            donor_tested = bool(ds_df.attrs.get("donor_tested", False))
            ligand_level = bool(ds_df.attrs.get("ligand_level", False))
            if not donor_tested:
                warnings.warn(
                    "Downstream activity was estimated without donor-level replicates; "
                    "capping evidence_tier at 'suggestive' (pass donor_key for 'supported').",
                    UserWarning,
                    stacklevel=2,
                )
            pos_tier = "supported" if donor_tested else "suggestive"
            ds_pw = (
                ds_df.sort_values("downstream_score", key=np.abs, ascending=False)
                .drop_duplicates(subset=["target", "pathway_name"])[ds_cols]
            )
            for tbl_key, delta_col in (("lr", "delta_spec"), ("pathway", "delta_pathway")):
                if tbl_key not in result:
                    continue
                if tbl_key == "lr" and ligand_level:
                    ds_lig = (
                        ds_df.drop_duplicates(subset=["target", "regulator"])[
                            ["target", "regulator", "downstream_score", "downstream_pvalue", "downstream_fdr"]
                        ]
                        .rename(columns={"regulator": "ligand"})
                    )
                    tbl = result[tbl_key].merge(ds_lig, on=["target", "ligand"], how="left")
                    # Fill unmatched multi-subunit ligands from pathway-level match
                    miss = tbl["downstream_score"].isna()
                    if miss.any():
                        fb = tbl.loc[miss, ["target", "pathway_name"]].merge(
                            ds_pw, on=["target", "pathway_name"], how="left"
                        )
                        for col in ("downstream_score", "downstream_pvalue", "downstream_fdr"):
                            tbl.loc[miss, col] = fb[col].to_numpy()
                else:
                    tbl = result[tbl_key].merge(ds_pw, on=["target", "pathway_name"], how="left")
                has_ds = tbl["downstream_score"].notna()
                sig_ds = has_ds & (tbl["downstream_fdr"] < 0.05)
                same_dir = (tbl[delta_col] * tbl["downstream_score"]) > 0
                has_up = tbl[delta_col].abs() > 0
                tbl["evidence_tier"] = np.select(
                    [~has_ds, sig_ds & same_dir, sig_ds & (~same_dir | ~has_up), has_up],
                    ["unmapped", pos_tier, "downstream_only", "receptor_only"],
                    default="none",
                )
                result[tbl_key] = tbl

    return result

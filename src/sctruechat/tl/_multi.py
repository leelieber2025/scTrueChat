from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import norm

from ..db import load_cofactors, load_resource
from ..db._resource import _infer_species
from ._expression import aggregate_complex as _aggregate_complex
from ._expression import cofactor_factor as _cofactor_factor
from ._expression import rank_pct, round_significant, v3b_side_ref, v3b_side_score
from ._pathway import aggregate_pathways
from ._protein import predict_protein_zscores, protein_factor
from ._score import _compute_group_stats


def compare_multi_conditions(
    adata: ad.AnnData,
    groupby: str,
    condition_key: str,
    conditions: list[str] | None = None,
    resource: str | pd.DataFrame = "sctruechat_human",
    *,
    layer: str | None = None,
    use_raw: bool = False,
    annotation: str | list[str] | None = None,
    expr_prop: float = 0.0,
    min_cells: int = 5,
    complex_policy: str = "min",
    use_cofactors: bool = True,
    use_protein: bool = True,
    pathway_method: str = "noisy_or",
) -> dict[str, pd.DataFrame]:
    """Compare cell-cell communication across >= 2 conditions (e.g. Healthy / Mild / Severe).

    Scores all conditions against a single shared pooled reference frame (pooled
    NATMI row-sum denominator and pooled cell-type full-transcriptome SD) so scores
    are strictly comparable across all conditions on the same scale.

    Returns
    -------
    dict[str, pd.DataFrame]
        - ``"lr"``: long-format LR table with a ``condition`` column.
        - ``"pathway"``: long-format pathway table with a ``condition`` column.
        - ``"summary"``: per-condition ``n_interactions`` and ``total_strength``.
    """
    if groupby not in adata.obs.columns:
        raise KeyError(f"Column {groupby!r} not found in adata.obs.")
    if condition_key not in adata.obs.columns:
        raise KeyError(f"Column {condition_key!r} not found in adata.obs.")

    if adata.obs[condition_key].isna().any():
        raise ValueError(f"Column {condition_key!r} in adata.obs contains missing (NaN) values.")
    cond_series = adata.obs[condition_key].astype(str)
    cond_list = (
        [str(c) for c in conditions]
        if conditions is not None
        else sorted(cond_series.unique().tolist())
    )
    if len(cond_list) < 2:
        raise ValueError(f"Need at least 2 conditions; found {cond_list}.")

    res_df = load_resource(resource, annotation=annotation)
    species = _infer_species(resource)
    cofactors = load_cofactors(species) if (use_cofactors and species is not None) else {}

    if layer is not None:
        X_all, var_names = adata.layers[layer], adata.var_names
    elif use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True requested, but adata.raw is None.")
        X_all, var_names = adata.raw.X, adata.raw.var_names
    else:
        X_all, var_names = adata.X, adata.var_names

    # Determine union of cell types meeting min_cells in at least one condition
    ct_set: set[str] = set()
    cond_masks = {}
    for c in cond_list:
        m = (cond_series == c).to_numpy()
        if not np.any(m):
            raise ValueError(f"Condition {c!r} has 0 cells.")
        cond_masks[c] = m
        vc = pd.Series(adata.obs[groupby].astype(str).to_numpy()[m]).value_counts()
        ct_set.update(vc[vc >= min_cells].index.tolist())

    cell_types = sorted(ct_set)
    if len(cell_types) < 2:
        raise ValueError(f"Need at least 2 cell types with >= {min_cells} cells.")

    gene_to_idx = {g: i for i, g in enumerate(var_names)}
    valid_rows = [
        row
        for row in res_df.itertuples(index=False)
        if all(g in gene_to_idx for g in row.ligand_subunits)
        and all(g in gene_to_idx for g in row.receptor_subunits)
    ]
    if not valid_rows:
        raise ValueError("No ligand-receptor pairs from the resource match adata.var_names.")

    # Compute per-condition group stats, excluding groups below min_cells before pooling
    labels_all = adata.obs[groupby].astype(str).to_numpy()
    stats = {}
    for c in cond_list:
        m = cond_masks[c]
        gm, gp, bg_m, bg_s, n_c = _compute_group_stats(X_all[m], labels_all[m], cell_types)
        below = n_c < min_cells
        if np.any(below):
            gm[below] = 0.0
            gp[below] = 0.0
            bg_m[below] = 0.0
            bg_s[below] = 1.0
            n_c[below] = 0
        stats[c] = (gm, gp, bg_m, bg_s, n_c)

    # Pooled background mean & SD per cell type across all conditions
    n_ct = len(cell_types)
    n_tot = np.zeros(n_ct, dtype=np.float64)
    bg_m_pool = np.zeros(n_ct, dtype=np.float64)
    for c in cond_list:
        _, _, bg_m, _, n_c = stats[c]
        n_tot += n_c
        bg_m_pool += n_c * bg_m
    n_tot_safe = np.maximum(n_tot, 1.0)
    bg_m_pool /= n_tot_safe

    bg_var_pool = np.zeros(n_ct, dtype=np.float64)
    for c in cond_list:
        _, _, bg_m, bg_s, n_c = stats[c]
        bg_var_pool += n_c * (bg_s**2 + (bg_m - bg_m_pool) ** 2)
    bg_s_pool = np.sqrt(np.maximum(bg_var_pool / n_tot_safe, 1e-12))

    ct_arr = np.array(cell_types)
    src_idx = np.repeat(np.arange(n_ct), n_ct)
    tgt_idx = np.tile(np.arange(n_ct), n_ct)

    lr_frames = []
    pw_frames = []
    summary_rows = []

    # Pooled gene means across conditions for shared V3b reference
    gm_pool = np.mean([stats[c][0] for c in cond_list], axis=0)
    prot_z_pool, prot_ref = (
        predict_protein_zscores(gm_pool, var_names, species)
        if use_protein
        else ({}, None)
    )
    prot_z_cond = {}
    if prot_z_pool and prot_ref is not None:
        for c in cond_list:
            prot_z_cond[c], _ = predict_protein_zscores(
                stats[c][0], var_names, species, ref_stats=prot_ref
            )

    # Precompute per-condition complex means & pooled V3b specificity
    per_cond_records: dict[str, list[pd.DataFrame]] = {c: [] for c in cond_list}
    for row in valid_rows:
        l_ids = [gene_to_idx[g] for g in row.ligand_subunits]
        r_ids = [gene_to_idx[g] for g in row.receptor_subunits]

        if cofactors:
            l_cf_pool = _cofactor_factor(
                gm_pool, gene_to_idx, cofactors, row.agonist, row.antagonist
            )
            r_cf_pool = _cofactor_factor(
                gm_pool, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
            )
        else:
            l_cf_pool = r_cf_pool = 1.0
        if prot_z_pool:
            l_cf_pool = l_cf_pool * protein_factor(row.ligand_subunits, prot_z_pool)
            r_cf_pool = r_cf_pool * protein_factor(row.receptor_subunits, prot_z_pool)
        l_col, l_row, _ = v3b_side_ref(gm_pool, l_ids, l_cf_pool)
        r_col, r_row, _ = v3b_side_ref(gm_pool, r_ids, r_cf_pool)

        # Collect per-condition slices first so ortho_score ranks against the pooled reference
        row_slices = []
        for c in cond_list:
            gm, gp, _, _, n_c = stats[c]
            lm = _aggregate_complex(gm[:, l_ids].T, complex_policy)
            rm = _aggregate_complex(gm[:, r_ids].T, complex_policy)
            if cofactors:
                l_cf = _cofactor_factor(gm, gene_to_idx, cofactors, row.agonist, row.antagonist)
                r_cf = _cofactor_factor(
                    gm, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
                )
                lm = lm * l_cf
                rm = rm * r_cf
            else:
                l_cf = r_cf = 1.0
            if prot_z_pool:
                l_cf = l_cf * protein_factor(row.ligand_subunits, prot_z_cond[c])
                r_cf = r_cf * protein_factor(row.receptor_subunits, prot_z_cond[c])
            lm = round_significant(lm)
            rm = round_significant(rm)
            lp = gp[:, l_ids].min(axis=1)
            rp = gp[:, r_ids].min(axis=1)

            ls = v3b_side_score(gm, l_ids, l_cf, ref=(l_col, l_row))
            rs = v3b_side_score(gm, r_ids, r_cf, ref=(r_col, r_row))
            lc = np.where((lm > 0) & (n_c > 0), norm.cdf(lm, loc=bg_m_pool, scale=bg_s_pool), 0.0)
            rc = np.where((rm > 0) & (n_c > 0), norm.cdf(rm, loc=bg_m_pool, scale=bg_s_pool), 0.0)

            mask = (
                (n_c[src_idx] >= min_cells)
                & (n_c[tgt_idx] >= min_cells)
                & (lp[src_idx] >= expr_prop)
                & (rp[tgt_idx] >= expr_prop)
            )
            if expr_prop == 0.0:
                mask &= (ls[src_idx] > 0) & (rs[tgt_idx] > 0)
            if not np.any(mask):
                continue

            s_i = src_idx[mask]
            t_i = tgt_idx[mask]
            row_slices.append((c, s_i, t_i, lm[s_i], rm[t_i], ls[s_i] * rs[t_i], np.minimum(lc[s_i], rc[t_i])))

        if not row_slices:
            continue

        pooled_spec = np.concatenate([sl[5] for sl in row_slices])
        pooled_cdf = np.concatenate([sl[6] for sl in row_slices])
        pooled_ortho = rank_pct(pooled_spec) * rank_pct(pooled_cdf)

        offset = 0
        for c, s_i, t_i, lm_s, rm_t, natmi_spec, scseq_cdf in row_slices:
            k_len = len(s_i)
            ortho = pooled_ortho[offset : offset + k_len]
            offset += k_len
            lr_means = 0.5 * (lm_s + rm_t)
            per_cond_records[c].append(
                pd.DataFrame(
                    {
                        "condition": c,
                        "source": ct_arr[s_i],
                        "target": ct_arr[t_i],
                        "interaction_name": row.interaction_name,
                        "pathway_name": row.pathway_name,
                        "ligand": row.ligand,
                        "receptor": row.receptor,
                        "ligand_mean": lm_s,
                        "receptor_mean": rm_t,
                        "lr_means": lr_means,
                        "natmi_spec": natmi_spec,
                        "scseq_cdf": scseq_cdf,
                        "ortho_score": ortho,
                    }
                )
            )

    for c in cond_list:
        recs = per_cond_records[c]
        if recs:
            lr_c = pd.concat(recs, ignore_index=True).sort_values(
                "natmi_spec", ascending=False, ignore_index=True
            )
            pw_c = aggregate_pathways(lr_c, method=pathway_method)
            pw_c.insert(0, "condition", c)
            lr_frames.append(lr_c)
            pw_frames.append(pw_c)
            summary_rows.append(
                {
                    "condition": c,
                    "n_interactions": int(len(lr_c)),
                    "total_strength": float(lr_c["natmi_spec"].sum()),
                    "n_pathways": int(pw_c["pathway_name"].nunique()),
                }
            )
        else:
            summary_rows.append(
                {"condition": c, "n_interactions": 0, "total_strength": 0.0, "n_pathways": 0}
            )

    lr_out = pd.concat(lr_frames, ignore_index=True) if lr_frames else pd.DataFrame()
    pw_out = pd.concat(pw_frames, ignore_index=True) if pw_frames else pd.DataFrame()
    sum_out = pd.DataFrame(summary_rows)
    return {"lr": lr_out, "pathway": pw_out, "summary": sum_out}

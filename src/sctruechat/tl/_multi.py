from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm

from ..db import load_cofactors, load_resource
from ..db._resource import _infer_species, resolve_resource_name
from ._expression import (
    adaptive_min_cells,
    complex_coexpr_ok,
    global_subunit_expr_ok,
    lr_expression,
    rank_pct,
    resolve_expression_matrix,
    round_significant,
    v3b_side_ref,
    v3b_side_score,
    warn_missing_cofactor_species,
)
from ._expression import (
    cofactor_factor as _cofactor_factor,
)
from ._pathway import aggregate_pathways, lr_score
from ._score import _compute_group_stats
from ._spatial import is_contact
from ._units import (
    check_spatial_args,
    equal_size_means,
    group_mean,
    make_sections,
    pooled_reference,
)


def compare_multi_conditions(
    adata: ad.AnnData,
    groupby: str,
    condition_key: str,
    conditions: list[str] | None = None,
    resource: str | pd.DataFrame | None = None,
    *,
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
    spatial_key: str | None = None,
    spatial_range: str | float | tuple[float, float] = "auto",
    sample_key: str | None = None,
    min_cells_section: int = 20,
    include_self: bool = False,
    n_draws: int = 20,
    seed: int = 1337,
) -> dict[str, pd.DataFrame]:
    """Compare cell-cell communication across >= 2 conditions (e.g. Healthy / Mild / Severe).

    Scores all conditions against a single shared pooled reference frame at equal
    cell numbers per cell type (averaged over ``n_draws`` random subsamples) so
    conditions with different cell counts remain directly comparable.

    With ``spatial_key`` and ``sample_key``, tissue sections are scored separately and averaged
    with equal weight, as in :func:`compare_conditions`: the table gains ``spatial_weight``,
    ``spatial_score`` and ``n_sections``, and pathways and strengths use ``spatial_score``.

    Returns
    -------
    dict[str, pd.DataFrame]
        - ``"lr"``: long-format LR table with a ``condition`` column and ``detection``.
        - ``"pathway"``: long-format pathway table with a ``condition`` column.
        - ``"summary"``: per-condition ``n_interactions`` (expected at equal cell counts),
          ``total_strength``, and ``n_pathways``.
    """
    if groupby not in adata.obs.columns:
        raise KeyError(f"Column {groupby!r} not found in adata.obs.")
    if condition_key not in adata.obs.columns:
        raise KeyError(f"Column {condition_key!r} not found in adata.obs.")
    if adata.obs[condition_key].isna().any():
        raise ValueError(f"Column {condition_key!r} in adata.obs contains missing (NaN) values.")
    check_spatial_args(adata, spatial_key, sample_key)
    if n_draws < 1:
        raise ValueError(f"n_draws must be at least 1, got {n_draws}.")

    cond_series = adata.obs[condition_key].astype(str)
    if conditions is not None:
        cond_list = [str(c) for c in conditions]
        if len(set(cond_list)) != len(cond_list):
            raise ValueError(f"Duplicate entries in conditions: {cond_list}.")
    else:
        cond_list = sorted(cond_series.unique().tolist())
    if len(cond_list) < 2:
        raise ValueError(f"Need at least 2 conditions; found {cond_list}.")

    gb_s = adata.obs[groupby]
    valid_gb = gb_s.notna().to_numpy()
    if not valid_gb.all():
        warnings.warn(
            f"Ignoring {int((~valid_gb).sum())} cells with missing (NaN) labels in adata.obs[{groupby!r}].",
            UserWarning,
            stacklevel=2,
        )
    labels_all = np.where(valid_gb, gb_s.astype(str).to_numpy(), "")

    eff_resource = resolve_resource_name(resource, species)
    res_df = load_resource(eff_resource, annotation=annotation)
    eff_species = species or _infer_species(eff_resource) or res_df.attrs.get("species")
    warn_missing_cofactor_species(eff_resource, eff_species, use_cofactors)
    cofactors = load_cofactors(eff_species) if (use_cofactors and eff_species is not None) else {}

    X_all, var_names, _ = resolve_expression_matrix(
        adata, layer=layer, use_raw=use_raw, input=input
    )
    X_all = sp.csr_matrix(X_all)

    # Determine union of cell types meeting min_cells in at least one condition
    ct_set: set[str] = set()
    cond_masks = {}
    for c in cond_list:
        m = (cond_series == c).to_numpy() & valid_gb
        if not np.any(m):
            raise ValueError(f"Condition {c!r} has 0 cells.")
        cond_masks[c] = m
        vc = pd.Series(labels_all[m]).value_counts()
        ct_set.update(vc[vc >= min_cells].index.tolist())

    cell_types = sorted(ct_set)
    n_ct = len(cell_types)
    if n_ct < 2:
        raise ValueError(f"Need at least 2 cell types with >= {min_cells} cells.")

    known = set(var_names)
    valid_rows = [
        row
        for row in res_df.itertuples(index=False)
        if known.issuperset(row.ligand_subunits) and known.issuperset(row.receptor_subunits)
    ]
    if not valid_rows:
        raise ValueError("No ligand-receptor pairs from the resource match adata.var_names.")

    # Per-condition cell indices (empty if < min_cells) & pooled transcriptome background
    cells = [
        [
            (
                idx
                if len(idx := np.flatnonzero(cond_masks[c] & (labels_all == ct))) >= min_cells
                else np.empty(0, int)
            )
            for ct in cell_types
        ]
        for c in cond_list
    ]
    used = np.concatenate([idx for grp in cells for idx in grp if len(idx)])
    _, _, bg_m_pool, bg_s_pool, _ = _compute_group_stats(X_all[used], labels_all[used], cell_types)
    floor = norm.cdf(0.0, bg_m_pool, bg_s_pool)

    # Slice to LR + cofactor genes for fast equal-cell subsampling across all conditions
    genes = {g for r in valid_rows for g in (*r.ligand_subunits, *r.receptor_subunits)}
    genes |= {g for grp in cofactors.values() for g in grp if g in known}
    var_idx = {g: i for i, g in enumerate(var_names)}
    genes_sorted = sorted(genes)
    gene_to_idx = {g: i for i, g in enumerate(genes_sorted)}
    X_sub = X_all[:, [var_idx[g] for g in genes_sorted]].astype(np.float64)

    n_cond = len(cond_list)
    sizes = np.array([[len(idx) for idx in grp] for grp in cells], dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws, _ = equal_size_means(X_sub, cells, n_draws, rng)
    full = np.zeros((n_cond, n_ct, len(genes_sorted)), dtype=np.float64)
    props = np.zeros((n_cond, n_ct, len(genes_sorted)), dtype=np.float64)
    for k in range(n_cond):
        for ct_i, idx in enumerate(cells[k]):
            if len(idx):
                sub = X_sub[idx]
                full[k, ct_i] = np.asarray(sub.mean(axis=0)).ravel()
                props[k, ct_i] = np.asarray((sub > 0).mean(axis=0)).ravel()
    means = np.concatenate([full[:, None], draws], axis=1)
    means_pool = pooled_reference(full, sizes > 0)

    sections = None
    measured = (sizes[:, :, None] > 0) & (sizes[:, None, :] > 0)  # (n_cond, n_ct, n_ct)
    if spatial_key is not None:
        group = np.full(adata.n_obs, -1)
        for k, c in enumerate(cond_list):
            group[cond_masks[c]] = k
        sections = make_sections(
            adata, X_sub, labels_all, cell_types, group,
            spatial_key=spatial_key, sample_key=sample_key, spatial_range=spatial_range,
            include_self=include_self, min_cells_section=min_cells_section,
            n_draws=n_draws, rng=rng,
        )  # fmt: skip
        n_sections = np.stack(
            [sections.pair_present[sections.group == k].sum(axis=0) for k in range(n_cond)]
        )
        measured = n_sections > 0

    flat_means = means.reshape(-1, len(genes_sorted))
    lig, rec = lr_expression(means, valid_rows, gene_to_idx, cofactors, complex_policy)

    def _strength(expr: np.ndarray) -> np.ndarray:
        return (norm.cdf(expr, bg_m_pool, bg_s_pool) - floor) / (1.0 - floor)

    ct_arr = np.array(cell_types)
    src_idx = np.repeat(np.arange(n_ct), n_ct)
    tgt_idx = np.tile(np.arange(n_ct), n_ct)

    n_expr_ct_gene = np.rint((props * sizes[:, :, None]).sum(axis=0))
    glob_n_by_gene = n_expr_ct_gene.sum(axis=0)
    ct_min_expr = adaptive_min_cells(sizes.sum(axis=0), min_expr_cells)

    per_cond_records: dict[str, list[pd.DataFrame]] = {c: [] for c in cond_list}
    for i, row in enumerate(valid_rows):
        l_ids = [gene_to_idx[g] for g in row.ligand_subunits]
        r_ids = [gene_to_idx[g] for g in row.receptor_subunits]
        if not global_subunit_expr_ok(glob_n_by_gene, l_ids, r_ids, min_expr_cells):
            continue
        if not complex_coexpr_ok(n_expr_ct_gene, l_ids, ct_min_expr) or not complex_coexpr_ok(
            n_expr_ct_gene, r_ids, ct_min_expr
        ):
            continue
        if cofactors:
            cf_l_pool = _cofactor_factor(
                means_pool, gene_to_idx, cofactors, row.agonist, row.antagonist
            )
            cf_r_pool = _cofactor_factor(
                means_pool, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
            )
            cf_l = _cofactor_factor(
                flat_means, gene_to_idx, cofactors, row.agonist, row.antagonist
            ).reshape(means.shape[:-1])
            cf_r = _cofactor_factor(
                flat_means, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
            ).reshape(means.shape[:-1])
        else:
            cf_l_pool = cf_r_pool = cf_l = cf_r = 1.0

        l_col, l_row, _ = v3b_side_ref(means_pool, l_ids, cf_l_pool)
        r_col, r_row, _ = v3b_side_ref(means_pool, r_ids, cf_r_pool)
        l_spec = v3b_side_score(means, l_ids, cf_l, ref=(l_col, l_row))
        r_spec = v3b_side_score(means, r_ids, cf_r, ref=(r_col, r_row))

        lp = props[:, :, l_ids].min(axis=2)[:, src_idx]
        rp = props[:, :, r_ids].min(axis=2)[:, tgt_idx]
        l_n_pool = np.rint(props[:, :, l_ids].max(axis=2) * sizes).sum(axis=0)[src_idx]
        r_n_pool = np.rint(props[:, :, r_ids].max(axis=2) * sizes).sum(axis=0)[tgt_idx]
        present = measured[:, src_idx, tgt_idx]
        seen = (l_spec[:, 0][:, src_idx] > 0) & (r_spec[:, 0][:, tgt_idx] > 0)
        keep_any = (
            (present & seen & (lp >= expr_prop) & (rp >= expr_prop)).any(axis=0)
            & (l_n_pool >= ct_min_expr[src_idx])
            & (r_n_pool >= ct_min_expr[tgt_idx])
        )
        if not keep_any.any():
            continue

        s_i = src_idx[keep_any]
        t_i = tgt_idx[keep_any]

        spec_draws = l_spec[:, 1:][..., s_i] * r_spec[:, 1:][..., t_i]  # (n_cond, n_draws, n_pairs)
        cdf_draws = np.minimum(
            _strength(lig[i, :, 1:])[..., s_i], _strength(rec[i, :, 1:])[..., t_i]
        )

        row_slices = []
        for k, c in enumerate(cond_list):
            ok_k = measured[k, s_i, t_i]
            if not ok_k.any():
                continue
            sk, tk = s_i[ok_k], t_i[ok_k]
            lm_s = round_significant(lig[i, k, 0][sk])
            rm_t = round_significant(rec[i, k, 0][tk])
            sp_k = spec_draws[k, :, ok_k].mean(axis=1)
            cd_k = cdf_draws[k, :, ok_k].mean(axis=1)
            det_k = (spec_draws[k, :, ok_k] > 0).mean(axis=1)
            row_slices.append((c, sk, tk, lm_s, rm_t, sp_k, cd_k, det_k))

        if not row_slices:
            continue

        pooled_spec = np.concatenate([sl[5] for sl in row_slices])
        pooled_cdf = np.concatenate([sl[6] for sl in row_slices])
        pooled_ortho = rank_pct(pooled_spec) * rank_pct(pooled_cdf)
        # Percentile ranks assign positive values to zeros; absent signal stays zero.
        pooled_ortho[(pooled_spec <= 0) | (pooled_cdf <= 0)] = 0.0

        if sections is not None:
            by_section = sections.scores(row, (l_col, l_row), (r_col, r_row), gene_to_idx, cofactors)
            weight = np.where(
                sections.pair_present, sections.weights[is_contact(row.annotation)], np.nan
            )
            spatial = {
                "spatial_weight": group_mean(weight, sections.group, n_cond),
                "spatial_score": group_mean(by_section, sections.group, n_cond),
                "n_sections": n_sections,
            }

        offset = 0
        for c, sk, tk, lm_s, rm_t, natmi_spec, scseq_cdf, det_k in row_slices:
            k_len = len(sk)
            ortho = pooled_ortho[offset : offset + k_len]
            offset += k_len
            per_cond_records[c].append(
                pd.DataFrame(
                    {
                        "condition": c,
                        "source": ct_arr[sk],
                        "target": ct_arr[tk],
                        "interaction_name": row.interaction_name,
                        "pathway_name": row.pathway_name,
                        "ligand": row.ligand,
                        "receptor": row.receptor,
                        "ligand_mean": lm_s,
                        "receptor_mean": rm_t,
                        "lr_means": 0.5 * (lm_s + rm_t),
                        "natmi_spec": natmi_spec,
                        "scseq_cdf": scseq_cdf,
                        "ortho_score": ortho,
                        "detection": det_k,
                        **(
                            {col: v[cond_list.index(c), sk, tk] for col, v in spatial.items()}
                            if sections is not None
                            else {}
                        ),
                    }
                )
            )

    lr_frames, pw_frames, summary_rows = [], [], []
    for c in cond_list:
        recs = per_cond_records[c]
        if recs:
            lr_c = pd.concat(recs, ignore_index=True)
            score = lr_score(lr_c)
            lr_c = lr_c.sort_values(score, ascending=False, ignore_index=True)
            pw_c = aggregate_pathways(lr_c, method=pathway_method)
            pw_c.insert(0, "condition", c)
            lr_frames.append(lr_c)
            pw_frames.append(pw_c)
            summary_rows.append(
                {
                    "condition": c,
                    "n_interactions": float(lr_c["detection"].sum()),
                    "total_strength": float(lr_c[score].sum()),
                    "n_pathways": int((pw_c.groupby("pathway_name")["pathway_score"].sum() > 0).sum()),
                }
            )
        else:
            summary_rows.append(
                {"condition": c, "n_interactions": 0.0, "total_strength": 0.0, "n_pathways": 0}
            )

    lr_out = pd.concat(lr_frames, ignore_index=True) if lr_frames else pd.DataFrame()
    pw_out = pd.concat(pw_frames, ignore_index=True) if pw_frames else pd.DataFrame()
    sum_out = pd.DataFrame(summary_rows)
    return {"lr": lr_out, "pathway": pw_out, "summary": sum_out}

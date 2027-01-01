from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import false_discovery_control, norm, ttest_ind, ttest_rel

from ..db import load_cofactors, load_resource
from ..db._resource import _infer_species, resolve_resource_name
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
from ._pathway import aggregate_donor_values, aggregate_pathways
from ._score import _compute_group_stats
from ._spatial import is_contact
from ._units import (
    check_spatial_args,
    equal_size_means,
    group_mean,
    make_sections,
    make_units,
    pooled_reference,
    section_donors,
)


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
    values: dict[bool, np.ndarray],
    donors_a: list[str],
    donors_b: list[str],
    *,
    paired: bool | str = "auto",
) -> pd.DataFrame:
    """Add per-edge donor-level ``pvalue``, ``fdr``, and replicate diagnostics.

    Evaluates donor availability and pairing on each ``(source, target)`` edge independently
    so partial missingness on one edge does not distort other edges. ``values`` holds the donor
    scores for paired (``True``) and unpaired (``False``) tests, equalized within and across
    donors; both miss the same donors.
    """
    n_a_tot = len(donors_a)
    logged = {k: np.log1p(np.maximum(v, 0.0)) for k, v in values.items()}
    split = {k: (v[:, :n_a_tot], v[:, n_a_tot:]) for k, v in logged.items()}
    va_all, vb_all = next(iter(split.values()))

    b_index = {d: i for i, d in enumerate(donors_b)}
    a_index = {d: i for i, d in enumerate(donors_a)}
    shared_all = sorted(set(donors_a) & set(donors_b))

    if paired is False and min(len(donors_a), len(donors_b)) < 4:
        warnings.warn(
            f"Only {len(donors_a)} vs {len(donors_b)} unpaired donors; statistical power after "
            "multiple-testing correction is limited.",
            UserWarning,
            stacklevel=3,
        )
    elif paired == "auto" and len(shared_all) < 3 and min(len(donors_a), len(donors_b)) < 4:
        warnings.warn(
            f"Only {len(donors_a)} vs {len(donors_b)} unpaired donors; statistical power after "
            "multiple-testing correction is limited.",
            UserWarning,
            stacklevel=3,
        )

    n_rows = len(table)
    pvals = np.full(n_rows, np.nan)
    n_da = np.zeros(n_rows, dtype=np.int64)
    n_db = np.zeros(n_rows, dtype=np.int64)
    n_pr = np.zeros(n_rows, dtype=np.int64)
    methods = np.full(n_rows, "not_tested", dtype=object)
    warned_partial = False

    for idx in table.groupby(["source", "target"], observed=True).indices.values():
        ok_a = ~np.isnan(va_all[idx[0]])
        ok_b = ~np.isnan(vb_all[idx[0]])
        avail_a = [donors_a[i] for i in np.flatnonzero(ok_a)]
        avail_b = [donors_b[i] for i in np.flatnonzero(ok_b)]
        edge_shared = sorted(set(avail_a) & set(avail_b))

        n_da[idx] = len(avail_a)
        n_db[idx] = len(avail_b)
        n_pr[idx] = len(edge_shared)

        use_paired = (paired is True) or (paired == "auto" and len(edge_shared) >= 3)
        if use_paired:
            if len(edge_shared) >= 3:
                ca = [a_index[d] for d in edge_shared]
                cb = [b_index[d] for d in edge_shared]
                va, vb = split[True]
                pvals[idx] = _donor_test(va[idx][:, ca], vb[idx][:, cb], paired=True)
                methods[idx] = "paired_t"
        else:
            # Unpaired Welch t-test: avoid treating partially overlapping donors as independent
            if paired == "auto" and 0 < len(edge_shared) < 3:
                if not warned_partial:
                    warnings.warn(
                        "Some cell-type pairs have partial donor overlap (< 3 paired donors); "
                        "testing only non-overlapping donors with Welch t-test (pass paired=True "
                        "or paired=False to override).",
                        UserWarning,
                        stacklevel=3,
                    )
                    warned_partial = True
                ind_a = [a_index[d] for d in avail_a if d not in edge_shared]
                ind_b = [b_index[d] for d in avail_b if d not in edge_shared]
            else:
                ind_a = [a_index[d] for d in avail_a]
                ind_b = [b_index[d] for d in avail_b]
            if len(ind_a) >= 2 and len(ind_b) >= 2:
                va, vb = split[False]
                pvals[idx] = _donor_test(va[idx][:, ind_a], vb[idx][:, ind_b], paired=False)
                methods[idx] = "welch_t"

    tested = ~np.isnan(pvals)
    fdr = np.full(n_rows, np.nan)
    if tested.any():
        fdr[tested] = false_discovery_control(np.clip(pvals[tested], 0.0, 1.0), method="bh")
    return table.assign(
        pvalue=pvals,
        fdr=fdr,
        n_donors_a=n_da,
        n_donors_b=n_db,
        n_paired=n_pr,
        test_method=methods,
    )


def compare_conditions(
    adata: ad.AnnData,
    groupby: str,
    condition_key: str,
    condition_a: str,
    condition_b: str,
    resource: str | pd.DataFrame | None = None,
    *,
    donor_key: str | None = None,
    paired: bool | str = "auto",
    test_metric: str = "natmi_spec",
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
    spatial_key: str | None = None,
    spatial_range: str | float | tuple[float, float] = "auto",
    sample_key: str | None = None,
    min_cells_section: int = 20,
    include_self: bool = False,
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
      each cell type has the same number of cells in both conditions. For donor tests, cell
      numbers are equalized within each donor if the test is paired, else across all donors.
    - **Reference over present cell types**: a cell type missing in one condition enters the
      shared reference with its expression in the other one, not as zero.
    - **Tissue sections**: with ``spatial_key`` and ``sample_key``, every section is scored
      separately, weighted by the proximity of the two cell types in it, and sections are
      averaged with equal weight.

    Parameters
    ----------
    donor_key
        Optional donor column. Adds per-edge donor-level pseudobulk tests on
        ``log1p(test_metric)`` with BH FDR, plus ``n_donors_a``, ``n_donors_b``,
        ``n_paired``, and ``test_method``. Donors with fewer than ``min_cells``
        cells of a cell type are left out for its pairs; pairs with too few donors
        get ``NaN``.
    paired
        ``"auto"`` (default: paired ``ttest_rel`` when an edge has >= 3 shared
        donors, else Welch ``ttest_ind`` excluding partially overlapping donors),
        ``True`` (require paired ``ttest_rel``), or ``False`` (always Welch
        ``ttest_ind``). Also forwarded to ``compute_differential_downstream``.
    test_metric
        ``"natmi_spec"`` (default: tests pooled-reference donor ``natmi_spec``
        and aggregates pathways with ``pathway_method``) or ``"lr_mean"`` (tests
        donor arithmetic mean expression). With ``spatial_key``, the donor mean of
        ``spatial_score`` over its sections is tested.
    pseudo_replicates
        Optional integer (e.g. ``3``) for pooled or single-sample datasets without biological
        replicates. Randomly partitions each condition × cell type into ``pseudo_replicates``
        arm-prefixed unpaired splits to compute within-sample pseudobulk p-values/FDR (with a warning).
    expr_prop
        Minimum fraction of expressing cells, to be met in at least one condition.
    min_cells
        Minimum cells per cell type and condition. A cell type below it in one condition
        counts as absent there.
    spatial_key, spatial_range, sample_key, include_self
        Coordinates in ``adata.obsm``, neighbor range, tissue section and self-neighbors, as in
        :func:`communicate`. ``sample_key`` is required with ``spatial_key``. ``"auto"`` uses
        the median range of all sections, so coordinates must share one unit.
    min_cells_section
        A section counts for a cell-type pair if it holds at least this many cells of both types.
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
        that no expression gives 0. Spatial comparisons add ``spatial_weight_a/b``,
        ``spatial_score_a/b``, ``delta_spatial`` and ``n_sections_a/b``, and pathways
        aggregate ``spatial_score``. Pairs that no section of a condition can measure are
        ``"a_only"`` or ``"b_only"``, and pairs without any such section are left out.
    """
    if groupby not in adata.obs.columns:
        raise KeyError(f"Column {groupby!r} not found in adata.obs.")
    if condition_key not in adata.obs.columns:
        raise KeyError(f"Column {condition_key!r} not found in adata.obs.")
    if adata.obs[condition_key].isna().any():
        raise ValueError(f"Column {condition_key!r} in adata.obs contains missing (NaN) values.")
    if str(condition_a) == str(condition_b):
        raise ValueError(f"condition_a and condition_b must differ, got {condition_a!r}.")
    if test_metric not in {"natmi_spec", "lr_mean"}:
        raise ValueError(f"Unknown test_metric {test_metric!r}. Choose from 'natmi_spec', 'lr_mean'.")
    if paired not in ("auto", True, False):
        raise ValueError(f"paired must be 'auto', True, or False; got {paired!r}.")
    if donor_key is not None and donor_key not in adata.obs.columns:
        raise KeyError(f"Column {donor_key!r} not found in adata.obs.")
    check_spatial_args(adata, spatial_key, sample_key)
    if spatial_key is not None and pseudo_replicates is not None:
        raise ValueError("pseudo_replicates cannot split tissue sections; use donor_key.")
    if spatial_key is not None and test_metric != "natmi_spec":
        raise ValueError("Spatial comparisons test spatial_score; test_metric has no effect.")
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

    eff_resource = resolve_resource_name(resource, species)
    res_df = load_resource(eff_resource, annotation=annotation)
    eff_species = species or _infer_species(eff_resource) or res_df.attrs.get("species")
    warn_missing_cofactor_species(eff_resource, eff_species, use_cofactors)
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
    rng = np.random.default_rng(seed)
    draws, n_equal = equal_size_means(X, cells, n_draws, rng)
    n_equal = n_equal.max(axis=0)  # the same in both conditions, 0 if absent
    full = np.zeros((2, n_ct, len(genes)))
    props = np.zeros((2, n_ct, len(genes)))
    for k in range(2):
        for c, idx in enumerate(cells[k]):
            if len(idx):
                sub = X[idx]
                full[k, c] = np.asarray(sub.mean(axis=0)).ravel()
                props[k, c] = np.asarray((sub > 0).mean(axis=0)).ravel()
    means = np.concatenate([full[:, None], draws], axis=1)
    means_pool = pooled_reference(full, np.array(sizes) > 0)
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

    group = np.select(in_cond, [0, 1], -1)
    sections = None
    if spatial_key is not None:
        sections = make_sections(
            adata, X, labels, cell_types, group,
            spatial_key=spatial_key, sample_key=sample_key, spatial_range=spatial_range,
            include_self=include_self, min_cells_section=min_cells_section,
            n_draws=n_draws, rng=rng,
        )  # fmt: skip
        n_sections = np.stack([sections.pair_present[sections.group == k].sum(axis=0) for k in (0, 1)])
        if not n_sections.any():
            raise ValueError(
                f"No tissue section holds >= {min_cells_section} cells of two cell types; "
                "lower min_cells_section."
            )

    records, row_ids, row_refs = [], [], {}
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
        row_refs[i] = ((l_col, l_row), (r_col, r_row))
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
        if sections is not None:
            keep &= n_sections.any(axis=0)[all_s, all_t]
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
        if sections is not None:
            by_section = sections.scores(row, *row_refs[i], gene_to_idx, cofactors)
            weight = np.where(
                sections.pair_present, sections.weights[is_contact(row.annotation)], np.nan
            )
            for name, unit_values in (("spatial_weight", weight), ("spatial_score", by_section)):
                per_condition = np.nan_to_num(group_mean(unit_values, sections.group, 2))
                for k, suffix in enumerate("ab"):
                    data[f"{name}_{suffix}"] = per_condition[k, s, t]
            for k, suffix in enumerate("ab"):
                data[f"n_sections_{suffix}"] = n_sections[k, s, t]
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

    main, delta = "natmi_spec", "delta_spec"
    if sections is not None:
        main, delta = "spatial_score", "delta_spatial"
        lr[delta] = lr["spatial_score_b"] - lr["spatial_score_a"]

    # Whether a pair can be measured in both conditions
    if sections is not None:
        not_a, not_b = lr["n_sections_a"] == 0, lr["n_sections_b"] == 0
    else:
        absent = [{c for c, k in zip(cell_types, size) if k == 0} for size in sizes]
        not_a, not_b = (lr["source"].isin(x) | lr["target"].isin(x) for x in absent)
    lr["composition"] = np.select([not_a, not_b], ["b_only", "a_only"], "shared")

    pathway = None
    pw_keys = ["source", "target", "pathway_name"]
    if pathway_method is not None:
        score_cols = list(dict.fromkeys([main, "natmi_spec", "scseq_cdf", "ortho_score"]))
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
        # Cells are split into units (donors or sections); each unit belongs to one donor
        eff_paired, unit_min = paired, min_cells
        if donor_key is not None:
            donor = adata.obs[donor_key].astype(str).to_numpy()
            unit_group = np.where(adata.obs[donor_key].notna(), group, -1)
        else:
            warnings.warn(
                f"Using {pseudo_replicates} random pseudo-replicates per condition × cell type; "
                "p-values reflect within-sample variability rather than biological replicates.",
                UserWarning,
                stacklevel=2,
            )
            arm_pref = np.array(["a", "b", "o"], dtype=object)[group]
            donor = assign_pseudo_replicates(
                arm_pref + "|" + labels.astype(object),
                int(pseudo_replicates), seed=seed, arm_prefixes=arm_pref,
            )  # fmt: skip
            unit_group = group
            unit_min = max(2, min_cells // int(pseudo_replicates))
            eff_paired = False
        unit_names = donor
        if sections is not None:
            unit_names, unit_group = adata.obs[sample_key].astype(str).to_numpy(), group
            unit_min = min_cells_section

        def split_units(block):
            return make_units(
                X, labels, cell_types, unit_group, unit_names, unit_min, n_draws, rng, block
            )

        # Unpaired tests need equal cell numbers in all donors, paired tests within each donor
        units = {}
        if eff_paired is not True:
            units[False] = sections if sections is not None else split_units(None)
        shared = set(donor[unit_group == 0]) & set(donor[unit_group == 1])
        if eff_paired is True or (eff_paired == "auto" and len(shared) >= 3):
            units[True] = split_units(donor)
            if sections is not None:
                units[True].weights = sections.weights
        first = next(iter(units.values()))
        unit_donor = first.name
        if sections is not None:
            unit_donor = section_donors(sections, adata, sample_key, donor_key)
        # Average the units of each donor; donors are independent within a condition
        keys = sorted({(int(k), d) for k, d in zip(first.group, unit_donor) if d is not None})
        donors = [[d for k, d in keys if k == side] for side in (0, 1)]
        code = np.array(
            [keys.index((int(k), d)) if d is not None else -1 for k, d in zip(first.group, unit_donor)]
        )
        ids = np.concatenate(row_ids)
        ct_code = {c: j for j, c in enumerate(cell_types)}
        src = lr["source"].map(ct_code).to_numpy(int)
        tgt = lr["target"].map(ct_code).to_numpy(int)
        values = {k: np.empty((len(lr), len(keys))) for k in units}
        for i in np.unique(ids):
            at = np.flatnonzero(ids == i)
            for k, u in units.items():
                if test_metric == "lr_mean":
                    by_unit = u.lr_means(rows[i], gene_to_idx, cofactors, complex_policy)
                else:
                    by_unit = u.scores(rows[i], *row_refs[i], gene_to_idx, cofactors)
                values[k][at] = group_mean(by_unit, code, len(keys))[:, src[at], tgt[at]].T
        lr = _add_donor_stats(lr, values, *donors, paired=eff_paired)
        if pathway is not None:
            pw_agg_method = pathway_method if test_metric == "natmi_spec" else "mean"
            pw_idx_map = lr.groupby(pw_keys, observed=True).indices
            pw_vals = {k: np.full((len(pathway), len(keys)), np.nan) for k in values}
            for p_i, key_tup in enumerate(zip(pathway["source"], pathway["target"], pathway["pathway_name"])):
                row_pos = pw_idx_map.get(key_tup)
                if row_pos is not None and len(row_pos) > 0:
                    for k, v in values.items():
                        pw_vals[k][p_i] = aggregate_donor_values(v[row_pos], pw_agg_method)
            pathway = _add_donor_stats(pathway, pw_vals, *donors, paired=eff_paired)

    result = {"lr": lr.sort_values(delta, key=np.abs, ascending=False, ignore_index=True)}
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
            paired=paired,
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
            for tbl_key, delta_col in (("lr", delta), ("pathway", "delta_pathway")):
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

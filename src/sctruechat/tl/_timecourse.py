from __future__ import annotations

import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import f as f_dist
from scipy.stats import false_discovery_control, ttest_ind, ttest_rel

from ..db import load_cofactors, load_resource
from ..db._resource import _infer_species, resolve_resource_name
from ._expression import (
    adaptive_min_cells,
    assign_pseudo_replicates,
    cofactor_factor,
    complex_coexpr_ok,
    global_subunit_expr_ok,
    resolve_expression_matrix,
    v3b_side_ref,
)
from ._multi import compare_multi_conditions
from ._pathway import lr_score
from ._units import (
    check_spatial_args,
    group_mean,
    make_sections,
    make_units,
    pooled_reference,
    section_donors,
)

_LOG2FC_EPS = 1e-2


def _natural_key(s: str) -> list:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(s))]


def _order_timepoints(series: pd.Series, timepoints: list[str] | None) -> list[str]:
    if timepoints is not None:
        tp_list = [str(t) for t in timepoints]
        if len(set(tp_list)) != len(tp_list):
            raise ValueError(f"Duplicate entries in timepoints: {tp_list}.")
        return tp_list
    observed = set(series.astype(str).unique().tolist())
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [str(c) for c in series.cat.categories if str(c) in observed]
    return sorted(observed, key=_natural_key)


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
                "composition",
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
                "composition",
            ]
        ),
        "pathway_summary": pd.DataFrame(
            columns=[
                "timepoint",
                "pathway_name",
                "score_control",
                "score_treated",
                "n_edges",
                "delta_score",
                "mean_edge_control",
                "mean_edge_treated",
                "delta_mean_edge",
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


def _n_paired(df: pd.DataFrame, control: str, treated: str) -> int:
    """Number of donors with a score in both groups."""
    donors = [set(df.loc[df["group"] == g, "donor"]) for g in (control, treated)]
    return len(donors[0] & donors[1])


def _repeated_donors(df: pd.DataFrame) -> bool:
    """Whether any donor is measured at several timepoints."""
    return bool((df.groupby("donor", observed=True)["timepoint"].nunique() >= 2).any())


def _interaction_f_pvalue(df: pd.DataFrame, timepoints: list[str], treated: str) -> float:
    """Two-way OLS F-test for time × treatment interaction on log1p(pathway_score).

    When the same donors are measured across multiple timepoints, includes donor
    fixed-effect dummies (within-donor repeated-measures ANOVA, equivalent to
    paired difference-in-differences for 2 timepoints) so donor baseline variance
    does not mask interaction effects.
    """
    sub = df.dropna(subset=["pathway_score"])
    tps_present = [tp for tp in timepoints if tp in set(sub["timepoint"])]
    if len(tps_present) < 2 or sub["group"].nunique() < 2:
        return float("nan")
    y = np.log1p(sub["pathway_score"].to_numpy(dtype=np.float64))
    if np.ptp(y) <= 1e-12:
        return 1.0
    n = len(y)
    g = (sub["group"].to_numpy() == treated).astype(np.float64)
    t_dummies = np.column_stack(
        [(sub["timepoint"].to_numpy() == tp).astype(np.float64) for tp in tps_present[1:]]
    )
    cols = [np.ones(n), g, t_dummies]
    if "donor" in sub.columns and _repeated_donors(sub):
        donors_u = sorted(sub["donor"].unique().tolist())
        if len(donors_u) >= 2:
            d_dummies = np.column_stack(
                [(sub["donor"].to_numpy() == d).astype(np.float64) for d in donors_u[1:]]
            )
            cols.append(d_dummies)
    X_red = np.column_stack(cols)
    X_full = np.column_stack([X_red, t_dummies * g[:, None]])
    rank_red = int(np.linalg.matrix_rank(X_red))
    rank_full = int(np.linalg.matrix_rank(X_full))
    df_num = rank_full - rank_red
    df_den = n - rank_full
    if df_num <= 0 or df_den <= 0:
        return float("nan")
    b_red, *_ = np.linalg.lstsq(X_red, y, rcond=None)
    b_full, *_ = np.linalg.lstsq(X_full, y, rcond=None)
    rss_red = float(np.sum((y - X_red @ b_red) ** 2))
    rss_full = float(np.sum((y - X_full @ b_full) ** 2))
    if rss_full <= 1e-15:
        return 0.0 if rss_red > 1e-12 else 1.0
    f_stat = max(0.0, ((rss_red - rss_full) / df_num) / (rss_full / df_den))
    return float(f_dist.sf(f_stat, df_num, df_den))


def _compute_donor_stats_fast(
    adata: ad.AnnData,
    *,
    groupby: str,
    time_key: str,
    group_key: str,
    donor_key: str | None,
    donor_labels: np.ndarray,
    donor_valid: np.ndarray,
    timepoints: list[str],
    control: str,
    treated: str,
    cell_types: list[str],
    shared_cts_by_tp: dict[str, set[str]],
    lr_df: pd.DataFrame,
    pathway_summary: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    resource: str | pd.DataFrame,
    layer: str | None,
    use_raw: bool,
    input: str,
    species: str | None,
    annotation: str | list[str] | None,
    use_cofactors: bool,
    min_cells: int,
    min_cells_donor: int,
    min_expr_cells: int,
    pathway_method: str,
    n_draws: int,
    seed: int,
    spatial: dict,
    edge_scope: str = "within_timepoint",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute donor pathway scores on the shared pooled reference.

    Donors (or, with ``spatial``, tissue sections, then averaged per donor) are scored at equal
    cell numbers: within each donor for paired and repeated-measures tests, else across all
    donors. Donors that cannot measure a required cell-type pair receive NaN rather than 0.
    Also adds per-pathway ``interaction_pvalue`` and ``interaction_fdr`` (time × treatment).
    """
    X_all, var_names, _ = resolve_expression_matrix(
        adata, layer=layer, use_raw=use_raw, input=input
    )
    X_all = sp.csr_matrix(X_all)

    eff_resource = resolve_resource_name(resource, species)
    res_df = load_resource(eff_resource, annotation=annotation)
    eff_species = species or _infer_species(eff_resource) or res_df.attrs.get("species")
    cofactors = load_cofactors(eff_species) if (use_cofactors and eff_species is not None) else {}

    known = set(var_names)
    kept_inter = set(lr_df.loc[lr_df["composition"] == "shared", "interaction_name"].unique())
    valid_rows = [
        row
        for row in res_df.itertuples(index=False)
        if row.interaction_name in kept_inter
        and known.issuperset(row.ligand_subunits)
        and known.issuperset(row.receptor_subunits)
    ]
    if not valid_rows:
        return pathway_summary, cluster_summary

    genes = {g for r in valid_rows for g in (*r.ligand_subunits, *r.receptor_subunits)}
    genes |= {g for grp in cofactors.values() for g in grp if g in known}
    var_idx = {g: i for i, g in enumerate(var_names)}
    genes_sorted = sorted(genes)
    gene_to_idx = {g: i for i, g in enumerate(genes_sorted)}
    X_sub = X_all[:, [var_idx[g] for g in genes_sorted]].astype(np.float64)

    t_arr = adata.obs[time_key].astype(str).to_numpy()
    g_arr = adata.obs[group_key].astype(str).to_numpy()
    gb_s = adata.obs[groupby]
    valid_gb = gb_s.notna().to_numpy()
    ct_arr = np.where(valid_gb, gb_s.astype(str).to_numpy(), "")
    n_ct = len(cell_types)
    ct_to_i = {ct: i for i, ct in enumerate(cell_types)}

    # Pooled condition-level means (exact same reference frame as compare_multi_conditions)
    cond_means = np.zeros((len(timepoints) * 2, n_ct, len(genes_sorted)), dtype=np.float64)
    cond_props = np.zeros((len(timepoints) * 2, n_ct, len(genes_sorted)), dtype=np.float64)
    cond_sizes = np.zeros((len(timepoints) * 2, n_ct), dtype=np.int64)
    c_i = 0
    for tp in timepoints:
        for grp in (control, treated):
            m_cg = (t_arr == tp) & (g_arr == grp) & valid_gb
            for ct_i, ct in enumerate(cell_types):
                idx = np.flatnonzero(m_cg & (ct_arr == ct))
                if len(idx) >= min_cells:
                    sub = X_sub[idx]
                    cond_means[c_i, ct_i] = np.asarray(sub.mean(axis=0)).ravel()
                    cond_props[c_i, ct_i] = np.asarray((sub > 0).mean(axis=0)).ravel()
                    cond_sizes[c_i, ct_i] = len(idx)
            c_i += 1
    means_pool = pooled_reference(cond_means, cond_sizes > 0)
    n_expr_ct_gene = np.rint((cond_props * cond_sizes[:, :, None]).sum(axis=0))
    glob_n_by_gene = n_expr_ct_gene.sum(axis=0)
    ct_min_expr = adaptive_min_cells(cond_sizes.sum(axis=0), min_expr_cells)

    # One unit per (timepoint, group, donor), or per tissue section
    arms = [(tp, grp) for tp in timepoints for grp in (control, treated)]
    arm = np.full(adata.n_obs, -1)
    for k, (tp, grp) in enumerate(arms):
        arm[(t_arr == tp) & (g_arr == grp) & valid_gb & donor_valid] = k
    rng = np.random.default_rng(seed)
    unit_names, unit_min = donor_labels, min_cells_donor
    if spatial:
        units = make_sections(
            adata, X_sub, ct_arr, cell_types, arm, n_draws=n_draws, rng=rng, **spatial
        )
        unit_donor = section_donors(units, adata, spatial["sample_key"], donor_key)
        unit_names = adata.obs[spatial["sample_key"]].astype(str).to_numpy()
        unit_min = spatial["min_cells_section"]
    else:
        units = make_units(X_sub, ct_arr, cell_types, arm, unit_names, unit_min, n_draws, rng)
        unit_donor = units.name
    unit_keys = [(int(k), d) for k, d in zip(units.group, unit_donor)]
    code_keys = sorted(set(unit_keys))
    unit_code = np.array([code_keys.index(k) for k in unit_keys], dtype=np.int64)
    n_d = len(code_keys)
    pair_pres = np.zeros((n_d, n_ct, n_ct), dtype=bool)  # measured by the donor
    np.logical_or.at(pair_pres, unit_code, units.pair_present)
    donor_keys = [(*arms[k], d) for k, d in code_keys]
    if n_d < 2:
        return pathway_summary, cluster_summary
    # Tests within donors need equal cell numbers only within each donor
    schemes = {False: units}
    if len({d for _, d in code_keys}) < n_d:
        schemes[True] = make_units(
            X_sub, ct_arr, cell_types, arm, unit_names, unit_min, n_draws, rng, donor_labels
        )
        schemes[True].weights = units.weights

    # Cell-type pairs measured by >= 2 donors per arm at each timepoint, so that one rare
    # cell type never removes the tests and cluster SEMs of all others.
    donor_arm = np.array([k for k, _ in code_keys])
    testable: dict[str, np.ndarray] = {}
    for tp in timepoints:
        in_shared = np.isin(cell_types, sorted(shared_cts_by_tp.get(tp, set())))
        ok = in_shared[:, None] & in_shared[None, :]
        for grp in (control, treated):
            ok = ok & (pair_pres[donor_arm == arms.index((tp, grp))].sum(axis=0) >= 2)
        dropped_cts = [cell_types[i] for i in np.flatnonzero(in_shared & ~ok.any(axis=1))]
        if dropped_cts:
            warnings.warn(
                f"Timepoint {tp!r}: excluding rare cell type(s) {dropped_cts} from donor-level "
                "pathway tests and cluster SEMs (fewer than 2 donors per arm with enough cells).",
                UserWarning,
                stacklevel=3,
            )
        testable[tp] = ok
    if edge_scope == "global_shared":
        everywhere = np.logical_and.reduce(list(testable.values()))
        testable = dict.fromkeys(timepoints, everywhere)

    # Edges kept in the main pass, so donor scores never bring back filtered interactions
    def _edge_masks(key: str) -> dict[tuple[str, str], np.ndarray]:
        masks = {}
        for (tp, name), grp_df in shared_lr.groupby(["timepoint", key], observed=True):
            mask = np.zeros((n_ct, n_ct), dtype=bool)
            mask[grp_df["source"].map(ct_to_i), grp_df["target"].map(ct_to_i)] = True
            mask &= testable[tp]
            if mask.any():
                masks[(tp, name)] = mask
        return masks

    shared_lr = lr_df.loc[lr_df["composition"] == "shared"]
    valid_lr_mask = _edge_masks("interaction_name")
    pw_mask = _edge_masks("pathway_name")

    # Group interactions by pathway so we only allocate ONE (n_d, n_ct, n_ct) array at a time
    # (avoids O(n_d * n_pw * n_ct^2) memory) and support sum / cellchat_sum / mean / max / noisy_or.
    rows_by_pw: dict[str, list] = {}
    for row in valid_rows:
        rows_by_pw.setdefault(row.pathway_name, []).append(row)

    donor_tps = [tp for tp, _, _ in donor_keys]

    def donor_tables(units) -> tuple[pd.DataFrame, pd.DataFrame]:
        pw_d_rows = []
        cl_tot_mat = np.zeros((n_d, n_ct, n_ct), dtype=np.float64)

        for pw, pw_rows in sorted(rows_by_pw.items()):
            if pathway_method == "noisy_or":
                acc = np.ones((n_d, n_ct, n_ct), dtype=np.float64)
            elif pathway_method == "max":
                acc = np.zeros((n_d, n_ct, n_ct), dtype=np.float64)
            else:
                acc = np.zeros((n_d, n_ct, n_ct), dtype=np.float64)
            cnt = np.zeros((n_d, n_ct, n_ct), dtype=np.int32)

            for row in pw_rows:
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
                else:
                    cf_l_pool = cf_r_pool = 1.0

                l_col, l_row, _ = v3b_side_ref(means_pool, l_ids, cf_l_pool)
                r_col, r_row, _ = v3b_side_ref(means_pool, r_ids, cf_r_pool)
                if l_row <= 0 or r_row <= 0:
                    continue
                by_unit = units.scores(row, (l_col, l_row), (r_col, r_row), gene_to_idx, cofactors)
                pair_s = np.nan_to_num(group_mean(by_unit, unit_code, n_d))  # (n_d, n_ct, n_ct)

                for d_i, tp in enumerate(donor_tps):
                    m_edge = valid_lr_mask.get((tp, row.interaction_name))
                    if m_edge is None:
                        continue
                    vals_d = np.where(m_edge, pair_s[d_i], 0.0)
                    if pathway_method == "noisy_or":
                        acc[d_i] *= 1.0 - np.where(m_edge, np.clip(pair_s[d_i], 0.0, 1.0), 0.0)
                    elif pathway_method == "max":
                        acc[d_i] = np.maximum(acc[d_i], vals_d)
                    else:
                        acc[d_i] += vals_d
                    cnt[d_i] += m_edge.astype(np.int32)

            if pathway_method == "noisy_or":
                pw_mat = np.where(cnt > 0, 1.0 - acc, 0.0)
            elif pathway_method == "mean":
                pw_mat = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
            else:
                pw_mat = acc

            cl_tot_mat += pw_mat

            for d_i, (tp, grp, donor) in enumerate(donor_keys):
                mask = pw_mask.get((tp, pw))
                if mask is None:
                    continue
                val = float(pw_mat[d_i][mask].sum()) if pair_pres[d_i][mask].all() else np.nan
                pw_d_rows.append(
                    {
                        "timepoint": tp,
                        "group": grp,
                        "donor": donor,
                        "pathway_name": pw,
                        "pathway_score": val,
                    }
                )

        cl_d_rows = []
        for d_i, (tp, grp, donor) in enumerate(donor_keys):
            ok = testable[tp]
            if ok.any() and pair_pres[d_i][ok].all():
                tot_mat = np.where(ok, cl_tot_mat[d_i], 0.0)
                out_v = tot_mat.sum(axis=1)
                in_v = tot_mat.sum(axis=0)
                for k_c in np.flatnonzero(ok.any(axis=1) | ok.any(axis=0)):
                    cl_d_rows.append(
                        {
                            "timepoint": tp,
                            "group": grp,
                            "donor": donor,
                            "cluster": cell_types[k_c],
                            "outgoing": float(out_v[k_c]),
                            "incoming": float(in_v[k_c]),
                            "total": float(out_v[k_c] + in_v[k_c]),
                        }
                    )
        return pd.DataFrame(pw_d_rows), pd.DataFrame(cl_d_rows)

    tables = {within: donor_tables(u) for within, u in schemes.items()}
    pw_tot, cl_d = tables[False]
    # Same rows, scored at equal cell numbers within each donor
    pw_within, cl_within = tables.get(True, tables[False])
    if not pw_tot.empty:
        pw_stats_rows = []
        for (tp, pw), grp_df in pw_tot.groupby(["timepoint", "pathway_name"], observed=True):
            if _n_paired(grp_df.dropna(subset=["pathway_score"]), control, treated) >= 3:
                grp_df = pw_within.loc[grp_df.index]
            c_s = grp_df.loc[grp_df["group"] == control].set_index("donor")["pathway_score"].dropna()
            t_s = grp_df.loc[grp_df["group"] == treated].set_index("donor")["pathway_score"].dropna()
            sem_c = float(c_s.std(ddof=1) / np.sqrt(len(c_s))) if len(c_s) >= 2 else np.nan
            sem_t = float(t_s.std(ddof=1) / np.sqrt(len(t_s))) if len(t_s) >= 2 else np.nan
            shared = sorted(set(c_s.index) & set(t_s.index))
            pval = np.nan
            if len(shared) >= 3:
                a_v = np.log1p(c_s.loc[shared].to_numpy(dtype=float))
                b_v = np.log1p(t_s.loc[shared].to_numpy(dtype=float))
                pval = 1.0 if np.isclose(a_v, b_v).all() else float(ttest_rel(b_v, a_v).pvalue)
            else:
                if 0 < len(shared) < 3:
                    c_ind = c_s.drop(index=shared)
                    t_ind = t_s.drop(index=shared)
                else:
                    c_ind, t_ind = c_s, t_s
                if len(c_ind) >= 2 and len(t_ind) >= 2:
                    a_v = np.log1p(c_ind.to_numpy(dtype=float))
                    b_v = np.log1p(t_ind.to_numpy(dtype=float))
                    pval = (
                        1.0
                        if np.ptp(np.concatenate([a_v, b_v])) <= 1e-12
                        else float(ttest_ind(b_v, a_v, equal_var=False).pvalue)
                    )
            pw_stats_rows.append(
                {
                    "timepoint": tp,
                    "pathway_name": pw,
                    "sem_control": sem_c,
                    "sem_treated": sem_t,
                    "pvalue": float(pval) if pd.notna(pval) else np.nan,
                }
            )
        if pw_stats_rows:
            st_df = pd.DataFrame(pw_stats_rows)
            tested = st_df["pvalue"].notna()
            st_df["fdr"] = np.nan
            if tested.any():
                st_df.loc[tested, "fdr"] = false_discovery_control(
                    np.clip(st_df.loc[tested, "pvalue"].to_numpy(dtype=float), 0.0, 1.0),
                    method="bh",
                )
            pathway_summary = pathway_summary.merge(
                st_df, on=["timepoint", "pathway_name"], how="left"
            )

        # Time × Treatment interaction test per pathway across all timepoints
        inter_rows = []
        for pw, grp_df in pw_tot.groupby("pathway_name", observed=True):
            if _repeated_donors(grp_df.dropna(subset=["pathway_score"])):
                grp_df = pw_within.loc[grp_df.index]
            inter_rows.append(
                {
                    "pathway_name": pw,
                    "interaction_pvalue": _interaction_f_pvalue(grp_df, timepoints, treated),
                }
            )
        if inter_rows:
            inter_df = pd.DataFrame(inter_rows)
            tested_i = inter_df["interaction_pvalue"].notna()
            inter_df["interaction_fdr"] = np.nan
            if tested_i.any():
                inter_df.loc[tested_i, "interaction_fdr"] = false_discovery_control(
                    np.clip(
                        inter_df.loc[tested_i, "interaction_pvalue"].to_numpy(dtype=float), 0.0, 1.0
                    ),
                    method="bh",
                )
            pathway_summary = pathway_summary.merge(inter_df, on="pathway_name", how="left")

    if not cl_d.empty:
        cl_sem_rows = []
        for (tp, cl), grp_df in cl_d.groupby(["timepoint", "cluster"], observed=True):
            if _n_paired(grp_df, control, treated) >= 3:
                grp_df = cl_within.loc[grp_df.index]
            row: dict[str, object] = {"timepoint": tp, "cluster": cl}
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
    resource: str | pd.DataFrame | None = None,
    *,
    donor_key: str | None = None,
    pseudo_replicates: int | None = None,
    edge_scope: str = "within_timepoint",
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
) -> dict[str, pd.DataFrame | dict]:
    """Compare Treated vs. Control communication across multiple timepoints.

    Scores all ``timepoint × group`` combinations against a single shared pooled
    reference with equal-cell-count subsampling (via :func:`compare_multi_conditions`),
    then computes ``delta_score = treated - control`` at every timepoint so baseline
    temporal drift in the control arm is subtracted out on a common scale.

    Cell types absent in one arm at a given timepoint are tagged in ``composition``
    (``"shared"``, ``"control_only"``, ``"treated_only"``) and excluded from
    ``pathway_summary``, ``cluster_summary``, ``cluster_pathway``, and donor-level
    tests so compositional dropouts are never mistaken for pathway regulation.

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
        Ordered sequence of timepoints to include. Defaults to Categorical order
        (if ``adata.obs[time_key]`` is categorical) or natural sort order
        (e.g., ``D1, D2, D10``).
    donor_key
        Optional biological replicate / donor column in ``adata.obs``. When
        provided, computes donor pathway scores on the shared pooled reference at
        equal cell numbers (within each donor for paired and repeated-measures tests,
        else across donors; missing cell types are ``NaN``),
        adding per-timepoint SEM, p-values, BH-FDR, and a two-way
        ``time × treatment`` interaction test (``interaction_pvalue``,
        ``interaction_fdr``) to ``pathway_summary``.
    pseudo_replicates
        Optional integer (e.g., ``3``) for pooled or single-sample cohorts without
        ``donor_key``. Randomly splits each ``timepoint × group × cell_type`` into
        ``pseudo_replicates`` balanced pseudo-replicates (emitting a warning that
        p-values reflect within-sample variability, not biological replicates).
    spatial_key, spatial_range, sample_key, min_cells_section, include_self
        Score tissue sections separately and average them with equal weight, as in
        :func:`compare_conditions`. All scores are then ``spatial_score``.
    """
    if edge_scope not in {"within_timepoint", "global_shared"}:
        raise ValueError(
            f"Unknown edge_scope {edge_scope!r}. Choose from 'within_timepoint', 'global_shared'."
        )
    for col in (groupby, time_key, group_key):
        if col not in adata.obs.columns:
            raise KeyError(f"Column {col!r} not found in adata.obs.")
    if donor_key is not None and donor_key not in adata.obs.columns:
        raise KeyError(f"Column {donor_key!r} not found in adata.obs.")
    if adata.obs[time_key].isna().any():
        raise ValueError(f"Column {time_key!r} in adata.obs contains missing (NaN) values.")
    if adata.obs[group_key].isna().any():
        raise ValueError(f"Column {group_key!r} in adata.obs contains missing (NaN) values.")
    check_spatial_args(adata, spatial_key, sample_key)
    if spatial_key is not None and pseudo_replicates is not None:
        raise ValueError("pseudo_replicates cannot split tissue sections; use donor_key.")
    spatial = {}
    if spatial_key is not None:
        spatial = dict(
            spatial_key=spatial_key,
            spatial_range=spatial_range,
            sample_key=sample_key,
            min_cells_section=min_cells_section,
            include_self=include_self,
        )
    control, treated = str(control), str(treated)
    if control == treated:
        raise ValueError(f"control and treated must be distinct, both are {control!r}.")

    t_series = adata.obs[time_key].astype(str)
    g_series = adata.obs[group_key].astype(str)
    tp_list = _order_timepoints(adata.obs[time_key], timepoints)
    if len(tp_list) < 2:
        raise ValueError(f"Need at least 2 timepoints; found {tp_list}.")

    sep = "\x1f"
    cond_list: list[str] = []
    gb_s = adata.obs[groupby]
    valid_gb = gb_s.notna().to_numpy()
    labels_all = np.where(valid_gb, gb_s.astype(str).to_numpy(), "")
    present_cts: dict[tuple[str, str], set[str]] = {}
    for tp in tp_list:
        for grp in (control, treated):
            m = ((t_series == tp) & (g_series == grp)).to_numpy() & valid_gb
            if not np.any(m):
                raise ValueError(
                    f"Timepoint {tp!r} with group {grp!r} has 0 cells in adata.obs."
                )
            vc = pd.Series(labels_all[m]).value_counts()
            present_cts[(tp, grp)] = set(vc[vc >= min_cells].index.tolist())
            cond_list.append(f"{tp}{sep}{grp}")

    shared_cts_by_tp: dict[str, set[str]] = {}
    for tp in tp_list:
        c_set, t_set = present_cts[(tp, control)], present_cts[(tp, treated)]
        shared_cts_by_tp[tp] = c_set & t_set
        only_c = sorted(c_set - t_set)
        only_t = sorted(t_set - c_set)
        if only_c or only_t:
            warnings.warn(
                f"Timepoint {tp!r} has asymmetric cell-type composition "
                f"(control_only={only_c}, treated_only={only_t}); only shared cell-type pairs "
                "are included in pathway/cluster summaries and donor tests.",
                UserWarning,
                stacklevel=2,
            )
    if edge_scope == "global_shared":
        global_sh = set.intersection(*shared_cts_by_tp.values()) if shared_cts_by_tp else set()
        shared_cts_by_tp = {tp: set(global_sh) for tp in tp_list}

    tmp_col = "_sctruechat_tc_cond"
    work = adata.copy()
    work.obs[tmp_col] = t_series + sep + g_series

    multi = compare_multi_conditions(
        work,
        groupby=groupby,
        condition_key=tmp_col,
        conditions=cond_list,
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
        **spatial,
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
            "replicate_type": (
                "donor" if donor_key is not None else ("pseudo" if pseudo_replicates is not None else "none")
            ),
            "edge_scope": edge_scope,
        }
        return out

    def _split_cond(df: pd.DataFrame) -> pd.DataFrame:
        parts = df["condition"].str.split(sep, n=1, expand=True)
        return df.assign(timepoint=parts[0], group=parts[1])

    composition = {"both": "shared", "left_only": "control_only", "right_only": "treated_only"}

    score = lr_score(lr_raw)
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
    lr_ctrl = lr_s.loc[lr_s["group"] == control, [*lr_keys, score, "detection"]].rename(
        columns={score: "score_control", "detection": "detection_control"}
    )
    lr_trt = lr_s.loc[lr_s["group"] == treated, [*lr_keys, score, "detection"]].rename(
        columns={score: "score_treated", "detection": "detection_treated"}
    )
    lr_df = lr_ctrl.merge(lr_trt, on=lr_keys, how="outer", indicator="composition")
    for col in ("score_control", "score_treated", "detection_control", "detection_treated"):
        lr_df[col] = lr_df[col].fillna(0.0)
    lr_df["delta_score"] = lr_df["score_treated"] - lr_df["score_control"]
    lr_df["log2fc_score"] = np.log2(
        (lr_df["score_treated"] + _LOG2FC_EPS) / (lr_df["score_control"] + _LOG2FC_EPS)
    )
    lr_df["composition"] = lr_df.pop("composition").astype(object).map(composition)

    # Paired Treated vs Control pathway edge table per timepoint
    pw_keys = ["timepoint", "source", "target", "pathway_name"]
    pw_ctrl = pw_s.loc[pw_s["group"] == control, [*pw_keys, "pathway_score"]].rename(
        columns={"pathway_score": "score_control"}
    )
    pw_trt = pw_s.loc[pw_s["group"] == treated, [*pw_keys, "pathway_score"]].rename(
        columns={"pathway_score": "score_treated"}
    )
    pw_df = pw_ctrl.merge(pw_trt, on=pw_keys, how="outer", indicator="composition")
    pw_df["score_control"] = pw_df["score_control"].fillna(0.0)
    pw_df["score_treated"] = pw_df["score_treated"].fillna(0.0)
    pw_df["delta_score"] = pw_df["score_treated"] - pw_df["score_control"]
    pw_df["log2fc_score"] = np.log2(
        (pw_df["score_treated"] + _LOG2FC_EPS) / (pw_df["score_control"] + _LOG2FC_EPS)
    )
    pw_df["composition"] = pw_df.pop("composition").astype(object).map(composition)

    # Summarize strictly over shared cell-type pairs (within-timepoint or global_shared)
    pw_shared = pw_df.loc[pw_df["composition"] == "shared"]
    if edge_scope == "global_shared":
        n_tp = pw_shared.groupby(["source", "target"], observed=True)["timepoint"].transform("nunique")
        pw_shared = pw_shared.loc[n_tp == len(tp_list)]

    pw_sum = (
        pw_shared.groupby(["timepoint", "pathway_name"], observed=True)
        .agg(
            score_control=("score_control", "sum"),
            score_treated=("score_treated", "sum"),
            n_edges=("delta_score", "size"),
        )
        .reset_index()
    )
    pw_sum["delta_score"] = pw_sum["score_treated"] - pw_sum["score_control"]
    n_e = np.maximum(pw_sum["n_edges"], 1)
    pw_sum["mean_edge_control"] = pw_sum["score_control"] / n_e
    pw_sum["mean_edge_treated"] = pw_sum["score_treated"] / n_e
    pw_sum["delta_mean_edge"] = pw_sum["mean_edge_treated"] - pw_sum["mean_edge_control"]
    pw_sum["log2fc_score"] = np.log2(
        (pw_sum["score_treated"] + _LOG2FC_EPS) / (pw_sum["score_control"] + _LOG2FC_EPS)
    )

    out_cl = (
        pw_shared.groupby(["timepoint", "source"], observed=True)[["score_control", "score_treated"]]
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
        pw_shared.groupby(["timepoint", "target"], observed=True)[["score_control", "score_treated"]]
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

    out_cp = (
        pw_shared.groupby(["timepoint", "source", "pathway_name"], observed=True)[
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
        pw_shared.groupby(["timepoint", "target", "pathway_name"], observed=True)[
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

    tp_order = {tp: i for i, tp in enumerate(tp_list)}
    for df in (lr_df, pw_df, pw_sum, cl_sum, cl_pw, sum_s):
        df["_tp_ord"] = df["timepoint"].map(tp_order)
        df.sort_values("_tp_ord", kind="mergesort", inplace=True, ignore_index=True)
        df.drop(columns=["_tp_ord"], inplace=True)

    # Use the full min_cells-passing cell-type universe (never crashes if a cell type has 0 LR edges)
    cells = sorted(set().union(*present_cts.values()))
    has_donors = False
    if donor_key is not None or pseudo_replicates is not None:
        if donor_key is not None:
            d_labels = adata.obs[donor_key].astype(str).to_numpy()
            d_valid = adata.obs[donor_key].notna().to_numpy()
            min_c_d = min_cells
        else:
            warnings.warn(
                f"Using {pseudo_replicates} random pseudo-replicates per timepoint × group × cell_type; "
                "p-values reflect within-sample variability rather than biological replicates.",
                UserWarning,
                stacklevel=2,
            )
            arm_pref = t_series.to_numpy(dtype=object) + "_" + g_series.to_numpy(dtype=object)
            gk = arm_pref + "|" + labels_all.astype(object)
            d_labels = assign_pseudo_replicates(
                gk, int(pseudo_replicates), seed=seed, arm_prefixes=arm_pref
            )
            d_valid = valid_gb
            min_c_d = max(2, min_cells // int(pseudo_replicates))

        pw_sum, cl_sum = _compute_donor_stats_fast(
            adata,
            groupby=groupby,
            time_key=time_key,
            group_key=group_key,
            donor_key=donor_key,
            donor_labels=d_labels,
            donor_valid=d_valid,
            timepoints=tp_list,
            control=control,
            treated=treated,
            cell_types=cells,
            shared_cts_by_tp=shared_cts_by_tp,
            lr_df=lr_df,
            pathway_summary=pw_sum,
            cluster_summary=cl_sum,
            resource=resource,
            layer=layer,
            use_raw=use_raw,
            input=input,
            species=species,
            annotation=annotation,
            use_cofactors=use_cofactors,
            min_cells=min_cells,
            min_cells_donor=min_c_d,
            min_expr_cells=min_expr_cells,
            pathway_method=pathway_method,
            n_draws=n_draws,
            seed=seed,
            spatial=spatial,
            edge_scope=edge_scope,
        )
        has_donors = "sem_control" in pw_sum.columns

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
            "replicate_type": (
                "donor" if donor_key is not None else ("pseudo" if pseudo_replicates is not None else "none")
            ),
            "edge_scope": edge_scope,
        },
    }

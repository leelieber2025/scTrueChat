from __future__ import annotations

import logging
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import false_discovery_control, norm

from ..db import load_cofactors, load_resource
from ..db._resource import _infer_species, resolve_resource_name
from ._denoise import denoise_lr_means
from ._expression import (
    adaptive_min_cells,
    aggregate_complex,
    cofactor_factor,
    complex_coexpr_ok,
    global_subunit_expr_ok,
    lr_expression,
    rank_pct,
    resolve_expression_matrix,
    v3b_side_ref,
    v3b_side_score,
    warn_missing_cofactor_species,
)
from ._pathway import aggregate_pathways, signaling_roles
from ._spatial import (
    auto_spatial_ranges,
    auto_spatial_ranges_per_section,
    is_contact,
    mean_composition,
    sample_labels,
    section_ranges,
    spatial_proximity_matrix,
    warn_single_section,
)

logger = logging.getLogger(__name__)


def _compute_group_stats(
    X: sp.spmatrix | np.ndarray,
    labels: np.ndarray,
    cell_types: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-cell-type gene means, expr_prop, and exact sparse transcriptome background.

    Handles empty groups (``n_c == 0``) safely without division by zero, and
    counts strictly positive entries (``sub > 0``) so explicit stored zeros in
    sparse matrices are never counted as expressed.
    """
    n_ct = len(cell_types)
    n_genes = X.shape[1]
    is_sparse = sp.issparse(X)
    if is_sparse and not sp.isspmatrix_csr(X):
        X = X.tocsr()

    gene_means = np.zeros((n_ct, n_genes), dtype=np.float64)
    gene_props = np.zeros((n_ct, n_genes), dtype=np.float64)
    ct_bg_mean = np.zeros(n_ct, dtype=np.float64)
    ct_bg_std = np.ones(n_ct, dtype=np.float64)
    ct_n_cells = np.zeros(n_ct, dtype=np.int64)

    for i, ct in enumerate(cell_types):
        idx = np.flatnonzero(labels == ct)
        n_c = len(idx)
        ct_n_cells[i] = n_c
        if n_c == 0:
            continue
        sub = X[idx].astype(np.float64)  # float32 sums would differ with the number of cells
        if is_sparse:
            mean_vec = np.asarray(sub.mean(axis=0)).ravel()
            # Use (sub > 0) rather than getnnz() so explicit stored zeros are excluded
            prop_vec = np.asarray((sub > 0).sum(axis=0)).ravel() / float(n_c)
            total_entries = float(n_c * n_genes)
            sum_x = float(sub.data.sum())
            sum_x2 = float(np.dot(sub.data, sub.data))
            mu = sum_x / total_entries
            var = max(sum_x2 / total_entries - mu * mu, 1e-12)
        else:
            arr = np.asarray(sub, dtype=np.float64)
            mean_vec = arr.mean(axis=0)
            prop_vec = (arr > 0).mean(axis=0)
            mu = float(arr.mean())
            var = max(float(arr.var()), 1e-12)

        gene_means[i] = mean_vec
        gene_props[i] = prop_vec
        ct_bg_mean[i] = mu
        ct_bg_std[i] = np.sqrt(var)

    return gene_means, gene_props, ct_bg_mean, ct_bg_std, ct_n_cells


def _pearson_residuals_matrix(gene_means: np.ndarray) -> np.ndarray:
    """Contingency-table Pearson standardized residuals (cell_types x genes)."""
    mat = np.maximum(gene_means, 0.0)
    total = float(mat.sum())
    if total <= 0:
        return np.zeros_like(mat)
    row_sum = mat.sum(axis=1, keepdims=True)
    col_sum = mat.sum(axis=0, keepdims=True)
    expected = (row_sum @ col_sum) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(expected > 0, (mat - expected) / np.sqrt(expected), 0.0)
    return resid


def _permutation_pvalues(
    X: sp.csr_matrix,
    labels: np.ndarray,
    cell_types: list[str],
    rows: list,
    gene_to_idx: dict[str, int],
    cofactors: dict[str, tuple[str, ...]],
    complex_policy: str,
    observed: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_perms: int,
    seed: int,
    batch_size: int = 50,
) -> list[np.ndarray]:
    """Cell-label permutation p-values of the cofactor-modulated ``lr_means``."""
    rng = np.random.default_rng(seed)
    n_ct = len(cell_types)
    codes = pd.Categorical(labels, categories=cell_types).codes
    X, codes = X[codes >= 0], codes[codes >= 0]
    n = len(codes)
    counts = np.bincount(codes, minlength=n_ct)
    exceed = [np.zeros(len(s)) for s, _, _ in observed]
    for start in range(0, n_perms, batch_size):
        size = min(batch_size, n_perms - start)
        perms = np.stack([rng.permutation(codes) for _ in range(size)]).astype(np.int64)
        groups = (perms + n_ct * np.arange(size)[:, None]).ravel()
        average = sp.csr_matrix(
            (1.0 / counts[perms.ravel()], (groups, np.tile(np.arange(n), size))),
            shape=(size * n_ct, n),
        )
        means = (average @ X).toarray().reshape(size, n_ct, -1)
        lig, rec = lr_expression(means, rows, gene_to_idx, cofactors, complex_policy)
        for k, (s, t, value) in enumerate(observed):
            permuted = 0.5 * (lig[k][:, s] + rec[k][:, t])
            exceed[k] += (permuted >= value * (1 - 1e-10)).sum(axis=0)
    return [(e + 1.0) / (n_perms + 1.0) for e in exceed]


def communicate(
    adata: ad.AnnData,
    groupby: str,
    resource: str | pd.DataFrame | None = None,
    *,
    layer: str | None = None,
    use_raw: bool = False,
    input: str = "auto",
    species: str | None = None,
    annotation: str | list[str] | None = None,
    groupby_pairs: pd.DataFrame | None = None,
    expr_prop: float = 0.0,
    min_expr_cells: int = 5,
    min_cells: int = 5,
    complex_policy: str = "min",
    use_cofactors: bool = True,
    denoise: bool = False,
    bg_mode: str = "auto",
    rank_scope: str = "interaction",
    spatial_key: str | None = None,
    spatial_range: str | float | tuple[float, float] = "auto",
    sample_key: str | None = None,
    spatial_aggregation: str = "per_sample",
    min_cells_section: int = 20,
    include_self: bool = False,
    n_perms: int = 0,
    seed: int = 1337,
    pathway_method: str | None = "noisy_or",
    key_added: str | None = "sctruechat",
) -> pd.DataFrame:
    """Infer cell-cell communication. The primary score is ``natmi_spec``.

    ``natmi_spec`` is a square-root-stabilized, soft-complex NATMI specificity:

    - Each subunit is ``sqrt(mean)``, divided by its sum across cell types.
    - Heteromeric subunits combine by a soft geometric mean
      (``eps = 0.01 / n_ct``). The complex is strictly 0 when every subunit
      is unexpressed, and a single detected subunit is not zeroed out.
    - CellChatDB v2 cofactors rescale the score, which is then row-normalized
      across cell types.

    The table also reports two diagnostics. They are not the default score:

    - ``scseq_cdf``: normal CDF of the gene mean against the cell type's
      full-transcriptome standard deviation, not the standard error, so the
      value does not grow with the number of cells. ``bg_mode="pearson"``,
      and ``bg_mode="auto"`` when ``n_vars < 500``, use Pearson standardized
      residuals (``pearson_resid``) instead.
    - ``ortho_score``: product of the percentile ranks of ``natmi_spec`` and
      the column strength. Ranks are taken within each interaction
      (``rank_scope="interaction"``) or across all pairs
      (``rank_scope="global"``).

    Parameters
    ----------
    adata
        Log-normalized AnnData object.
    groupby
        Column in ``adata.obs`` specifying cell-type labels.
    resource
        Built-in resource name (``"sctruechat_human"`` default,
        ``"sctruechat_mouse"``, ``"cellchat_human"``, ``"cellchat_mouse"``,
        ``"liana:<name>"``) or custom DataFrame with ``ligand`` and ``receptor``.
    layer
        Optional layer in ``adata.layers``; overrides ``use_raw`` and ``adata.X``.
    use_raw
        If ``True`` and ``layer is None``, use ``adata.raw.X`` and ``adata.raw.var_names``.
    annotation
        Optional CellChatDB annotation filter (e.g. ``"Secreted Signaling"``).
    groupby_pairs
        Optional DataFrame with ``source`` and ``target`` columns restricting
        which cell-type pairs are evaluated.
    expr_prop
        Minimum fraction of expressing cells per subunit. Defaults to ``0.0``
        (no upper-tail truncation or dropout cutoff).
    min_cells
        Minimum number of cells required for a cell type to be included.
    complex_policy
        How to aggregate multi-subunit complexes: ``"min"`` (default),
        ``"gmean"``, or ``"mean"``.
    use_cofactors
        If ``True`` (default), modulates ligand/receptor means with CellChatDB v2
        agonist/antagonist/co-receptor factors when available.
    denoise
        If ``True``, applies self-supervised whole-transcriptome Empirical-Bayes
        shrinkage (EB-Tx) on metacell shards to denoise sparse ligand/receptor
        ``sqrt(mean)`` profiles before V3b specificity scoring (default ``False``).
    bg_mode
        Column background estimator: ``"auto"`` (uses ``"full"`` when
        ``n_vars >= 500`` else ``"pearson"``), ``"full"``, or ``"pearson"``.
    rank_scope
        Scope for ``ortho_score`` percentile ranks: ``"interaction"`` (default,
        ranks cell-type pairs within each LR interaction) or ``"global"``
        (ranks across all detected LR × cell-type pairs; useful when comparing
        sparse interactions present in only a few cell pairs).
    spatial_key
        Optional key of coordinates in ``adata.obsm``. Weights every cell-type pair by its
        proximity (``spatial_weight``, ``spatial_score``).
    spatial_range
        ``"auto"``, one range, or a (contact, secreted) tuple, in coordinate units.
    sample_key
        Column in ``adata.obs`` with the tissue section of each cell. Needed when the data hold
        several sections: their coordinates may overlap, and only cells of the same section
        are neighbors.
    min_cells_section
        With ``sample_key``, a section counts for a cell-type pair if it holds at least this many
        cells of both types. Counted sections have equal weight.
    include_self
        Count a cell or spot as its own neighbor.
    n_perms
        Number of cell-label permutations for empirical p-values + BH FDR on
        cofactor-modulated ``lr_means`` (``0`` disables permutation testing by
        default).
    seed
        Random seed for permutation testing.
    pathway_method
        If not ``None``, automatically aggregates LR results into pathways
        (``"noisy_or"``, ``"cellchat_sum"``, ``"max"``, ``"mean"``) and computes
        ``signaling_roles`` in ``adata.uns[key_added]``.
    key_added
        If not ``None``, stores ``lr_res`` (and pathway/centrality tables) in
        ``adata.uns[key_added]``.

    Returns
    -------
    pd.DataFrame
        Directed ``(source, target, interaction_name)`` communication table.
    """
    if groupby not in adata.obs.columns:
        raise KeyError(f"Column {groupby!r} not found in adata.obs.")
    if bg_mode not in {"auto", "full", "pearson"}:
        raise ValueError(f"Unknown bg_mode {bg_mode!r}. Choose from 'auto', 'full', 'pearson'.")
    if rank_scope not in {"interaction", "global"}:
        raise ValueError(f"Unknown rank_scope {rank_scope!r}. Choose from 'interaction', 'global'.")
    if spatial_aggregation not in {"per_sample", "pooled"}:
        raise ValueError(
            f"Unknown spatial_aggregation {spatial_aggregation!r}. Choose from 'per_sample', 'pooled'."
        )

    eff_resource = resolve_resource_name(resource, species)
    res_df = load_resource(eff_resource, annotation=annotation)
    eff_species = species or _infer_species(eff_resource) or res_df.attrs.get("species")
    warn_missing_cofactor_species(eff_resource, eff_species, use_cofactors)
    cofactors = load_cofactors(eff_species) if (use_cofactors and eff_species is not None) else {}

    X, var_names, input_norm = resolve_expression_matrix(
        adata, layer=layer, use_raw=use_raw, input=input
    )

    gb_series = adata.obs[groupby]
    valid_obs = gb_series.notna().to_numpy()
    if not valid_obs.all():
        n_na = int((~valid_obs).sum())
        warnings.warn(
            f"Ignoring {n_na} cells with missing (NaN) labels in adata.obs[{groupby!r}].",
            UserWarning,
            stacklevel=2,
        )
    labels = np.where(valid_obs, gb_series.astype(str).to_numpy(), "")
    counts = pd.Series(labels[valid_obs]).value_counts()
    cell_types = sorted(counts[counts >= min_cells].index.tolist())
    if len(cell_types) < 2:
        raise ValueError(
            f"Need at least 2 cell types with >= {min_cells} cells; found {len(cell_types)}."
        )

    dropped = counts[counts < min_cells]
    if len(dropped):
        logger.warning(
            "Ignoring cell types with fewer than %d cells: %s", min_cells, ", ".join(dropped.index)
        )

    effective_bg = bg_mode
    if bg_mode == "auto":
        effective_bg = "full" if len(var_names) >= 500 else "pearson"

    # Optional spatial proximity weighting (O(N log N) via cKDTree)
    w_contact: np.ndarray | None = None
    w_secreted: np.ndarray | None = None
    spatial_ranges_used: dict | None = None
    sec_means: np.ndarray | None = None
    sec_present: np.ndarray | None = None
    sec_w_contact: list[np.ndarray] | None = None
    sec_w_secreted: list[np.ndarray] | None = None
    if spatial_key is not None:
        if spatial_key not in adata.obsm:
            raise KeyError(f"Spatial key {spatial_key!r} not found in adata.obsm.")
        coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
        samples = sample_labels(adata, sample_key)
        uniq_secs = np.unique(samples)
        if sample_key is None:
            warn_single_section()
        if isinstance(spatial_range, str) and spatial_range == "auto":
            if sample_key is not None and len(uniq_secs) > 1:
                per_sec_r = auto_spatial_ranges_per_section(coords, samples)
                c_range: float | dict[int, float] = {k: v[0] for k, v in per_sec_r.items()}
                s_range: float | dict[int, float] = {k: v[1] for k, v in per_sec_r.items()}
                sec_names = pd.factorize(adata.obs[sample_key])[1]
                spatial_ranges_used = {
                    str(sec_names[k]): {"contact_range": v[0], "secreted_range": v[1]}
                    for k, v in per_sec_r.items()
                }
            else:
                c_range, s_range = auto_spatial_ranges(coords, samples)
                spatial_ranges_used = {"contact_range": c_range, "secreted_range": s_range}
        else:
            c_range, s_range = section_ranges(coords, spatial_range)
            spatial_ranges_used = {"contact_range": c_range, "secreted_range": s_range}
        w_contact = spatial_proximity_matrix(
            coords, labels, cell_types, radius=c_range, samples=samples, include_self=include_self
        )
        w_secreted = spatial_proximity_matrix(
            coords, labels, cell_types, radius=s_range, samples=samples, include_self=include_self
        )
        # Per-sample spatial scoring prevents cross-section expression leakage
        if sample_key is not None and spatial_aggregation == "per_sample" and len(uniq_secs) > 1:
            n_sec = len(uniq_secs)
            sec_means = np.zeros((n_sec, len(cell_types), X.shape[1]), dtype=np.float64)
            sec_present = np.zeros((n_sec, len(cell_types)), dtype=bool)
            sec_w_contact, sec_w_secreted = [], []
            composition = mean_composition(labels, cell_types, samples)
            for s_k, sec_code in enumerate(uniq_secs):
                m_s = samples == sec_code
                c_r = float(c_range[int(sec_code)]) if isinstance(c_range, dict) else float(c_range)
                s_r = float(s_range[int(sec_code)]) if isinstance(s_range, dict) else float(s_range)
                sec_w_contact.append(
                    spatial_proximity_matrix(
                        coords[m_s], labels[m_s], cell_types, radius=c_r,
                        include_self=include_self, composition=composition,
                    )
                )
                sec_w_secreted.append(
                    spatial_proximity_matrix(
                        coords[m_s], labels[m_s], cell_types, radius=s_r,
                        include_self=include_self, composition=composition,
                    )
                )
                for ct_i, ct in enumerate(cell_types):
                    idx_sc = np.flatnonzero(m_s & (labels == ct))
                    if len(idx_sc) >= min_cells_section:
                        sec_means[s_k, ct_i] = np.asarray(X[idx_sc].mean(axis=0)).ravel()
                        sec_present[s_k, ct_i] = True

    gene_to_idx = {g: i for i, g in enumerate(var_names)}
    gene_means, gene_props, ct_bg_mean, ct_bg_std, ct_n_cells = _compute_group_stats(
        X, labels, cell_types
    )
    pearson_mat = _pearson_residuals_matrix(gene_means) if effective_bg == "pearson" else None

    valid_rows = [
        row
        for row in res_df.itertuples(index=False)
        if all(g in gene_to_idx for g in row.ligand_subunits)
        and all(g in gene_to_idx for g in row.receptor_subunits)
    ]
    if not valid_rows:
        raise ValueError("No ligand-receptor pairs from the resource match adata.var_names.")

    if denoise:
        lr_gene_idx = sorted(
            {
                gene_to_idx[g]
                for r in valid_rows
                for g in (*r.ligand_subunits, *r.receptor_subunits)
            }
        )
        spec_means = denoise_lr_means(
            X, labels, cell_types, gene_means, lr_gene_idx, seed=seed
        )
    else:
        spec_means = gene_means

    logger.info(
        "%d cell types, %d of %d interactions measured, %s background",
        len(cell_types), len(valid_rows), len(res_df), effective_bg,
    )  # fmt: skip

    n_ct = len(cell_types)
    ct_arr = np.array(cell_types)
    ct_to_idx = {ct: i for i, ct in enumerate(cell_types)}

    if groupby_pairs is not None:
        if not {"source", "target"}.issubset(groupby_pairs.columns):
            raise ValueError("groupby_pairs must contain 'source' and 'target' columns.")
        pair_df = groupby_pairs.copy()
        pair_df["source"] = pair_df["source"].astype(str)
        pair_df["target"] = pair_df["target"].astype(str)
        pair_df = pair_df[
            pair_df["source"].isin(ct_to_idx) & pair_df["target"].isin(ct_to_idx)
        ].drop_duplicates(subset=["source", "target"])
        src_idx = pair_df["source"].map(ct_to_idx).to_numpy(dtype=np.int64)
        tgt_idx = pair_df["target"].map(ct_to_idx).to_numpy(dtype=np.int64)
    else:
        src_idx = np.repeat(np.arange(n_ct), n_ct)
        tgt_idx = np.tile(np.arange(n_ct), n_ct)

    records = []
    obs_for_perms: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    kept_rows = []

    n_expr_ct_gene = np.rint(gene_props * ct_n_cells[:, None])
    glob_n_by_gene = n_expr_ct_gene.sum(axis=0)
    ct_min_expr = adaptive_min_cells(ct_n_cells, min_expr_cells)

    for row in valid_rows:
        l_ids = [gene_to_idx[g] for g in row.ligand_subunits]
        r_ids = [gene_to_idx[g] for g in row.receptor_subunits]

        l_mean = aggregate_complex(gene_means[:, l_ids].T, complex_policy)
        r_mean = aggregate_complex(gene_means[:, r_ids].T, complex_policy)
        if cofactors:
            l_cf = cofactor_factor(gene_means, gene_to_idx, cofactors, row.agonist, row.antagonist)
            r_cf = cofactor_factor(
                gene_means, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
            )
            l_mean = l_mean * l_cf
            r_mean = r_mean * r_cf
        else:
            l_cf = 1.0
            r_cf = 1.0
        l_prop = gene_props[:, l_ids].min(axis=1)
        r_prop = gene_props[:, r_ids].min(axis=1)
        if not global_subunit_expr_ok(glob_n_by_gene, l_ids, r_ids, min_expr_cells):
            continue
        if not complex_coexpr_ok(n_expr_ct_gene, l_ids, ct_min_expr) or not complex_coexpr_ok(
            n_expr_ct_gene, r_ids, ct_min_expr
        ):
            continue
        l_n_expr = np.rint(gene_props[:, l_ids].max(axis=1) * ct_n_cells)
        r_n_expr = np.rint(gene_props[:, r_ids].max(axis=1) * ct_n_cells)

        # V3b row specificity: per-subunit sqrt-NATMI -> soft gmean -> cofactor -> row-norm
        l_col, l_row, l_spec = v3b_side_ref(spec_means, l_ids, l_cf)
        r_col, r_row, r_spec = v3b_side_ref(spec_means, r_ids, r_cf)

        # Column transcriptome-wide normal CDF scaled by SD (cell-count invariant)
        l_cdf = np.where(l_mean > 0, norm.cdf(l_mean, loc=ct_bg_mean, scale=ct_bg_std), 0.0)
        r_cdf = np.where(r_mean > 0, norm.cdf(r_mean, loc=ct_bg_mean, scale=ct_bg_std), 0.0)

        pass_mask = (
            (l_prop[src_idx] >= expr_prop)
            & (r_prop[tgt_idx] >= expr_prop)
            & (l_n_expr[src_idx] >= ct_min_expr[src_idx])
            & (r_n_expr[tgt_idx] >= ct_min_expr[tgt_idx])
        )
        if expr_prop == 0.0:
            pass_mask &= (l_spec[src_idx] > 0) & (r_spec[tgt_idx] > 0)
        if not np.any(pass_mask):
            continue

        s_i = src_idx[pass_mask]
        t_i = tgt_idx[pass_mask]

        natmi_spec = l_spec[s_i] * r_spec[t_i]
        scseq_cdf = np.minimum(l_cdf[s_i], r_cdf[t_i])
        lr_means = 0.5 * (l_mean[s_i] + r_mean[t_i])

        if effective_bg == "pearson" and pearson_mat is not None:
            l_res = aggregate_complex(pearson_mat[:, l_ids].T, complex_policy)
            r_res = aggregate_complex(pearson_mat[:, r_ids].T, complex_policy)
            pearson_score = np.minimum(l_res[s_i], r_res[t_i])
            col_vec = pearson_score
        else:
            pearson_score = None
            col_vec = scseq_cdf

        if rank_scope == "interaction":
            r_natmi = rank_pct(natmi_spec)
            col_rank = rank_pct(col_vec)
            ortho_score = r_natmi * col_rank
        else:
            ortho_score = np.zeros(len(s_i), dtype=np.float64)

        data = {
            "source": ct_arr[s_i],
            "target": ct_arr[t_i],
            "interaction_name": row.interaction_name,
            "pathway_name": row.pathway_name,
            "ligand": row.ligand,
            "receptor": row.receptor,
            "annotation": row.annotation,
            "ligand_mean": l_mean[s_i],
            "receptor_mean": r_mean[t_i],
            "ligand_prop": l_prop[s_i],
            "receptor_prop": r_prop[t_i],
            "ligand_spec": l_spec[s_i],
            "receptor_spec": r_spec[t_i],
            "ligand_cdf": l_cdf[s_i],
            "receptor_cdf": r_cdf[t_i],
            "lr_means": lr_means,
            "natmi_spec": natmi_spec,
            "scseq_cdf": scseq_cdf,
            "ortho_score": ortho_score,
        }
        if pearson_score is not None:
            data["pearson_resid"] = pearson_score
        if w_contact is not None and w_secreted is not None:
            contact = is_contact(row.annotation)
            if sec_means is not None and sec_present is not None and sec_w_contact is not None and sec_w_secreted is not None:
                n_sec = sec_means.shape[0]
                if cofactors:
                    flat_s = sec_means.reshape(-1, sec_means.shape[-1])
                    cf_l_s = cofactor_factor(
                        flat_s, gene_to_idx, cofactors, row.agonist, row.antagonist
                    ).reshape(n_sec, n_ct)
                    cf_r_s = cofactor_factor(
                        flat_s, gene_to_idx, cofactors, row.co_A_receptor, row.co_I_receptor
                    ).reshape(n_sec, n_ct)
                else:
                    cf_l_s = cf_r_s = 1.0
                ls_k = v3b_side_score(sec_means, l_ids, cf_l_s, ref=(l_col, l_row))
                rs_k = v3b_side_score(sec_means, r_ids, cf_r_s, ref=(r_col, r_row))
                w_list = sec_w_contact if contact else sec_w_secreted
                w_stack = np.stack([wm[s_i, t_i] for wm in w_list], axis=0)  # (n_sec, n_pairs)
                pres_k = sec_present[:, s_i] & sec_present[:, t_i]
                sp_k = ls_k[:, s_i] * rs_k[:, t_i] * w_stack
                n_pres = pres_k.sum(axis=0)
                n_det = ((sp_k > 0) & pres_k).sum(axis=0)
                sw = np.where(n_pres > 0, (w_stack * pres_k).sum(axis=0) / np.maximum(n_pres, 1), 0.0)
                sp_score = np.where(n_pres > 0, (sp_k * pres_k).sum(axis=0) / np.maximum(n_pres, 1), 0.0)
                data["spatial_weight"] = sw
                data["spatial_score"] = sp_score
                data["n_samples_present"] = n_pres
                data["n_samples_detected"] = n_det
                data["spatial_status"] = np.select(
                    [n_pres == 0, n_det == 0],
                    ["insufficient_samples", "not_detected"],
                    default="detected",
                )
            else:
                w_mat = w_contact if contact else w_secreted
                sw = w_mat[s_i, t_i]
                sp_score = natmi_spec * sw
                data["spatial_weight"] = sw
                data["spatial_score"] = sp_score
                if sample_key is not None and spatial_aggregation == "per_sample":
                    n_pres = np.ones(len(sw), dtype=np.int64)
                    n_det = (sp_score > 0).astype(np.int64)
                    data["n_samples_present"] = n_pres
                    data["n_samples_detected"] = n_det
                    data["spatial_status"] = np.where(n_det > 0, "detected", "not_detected")

        records.append(pd.DataFrame(data))
        if n_perms > 0:
            kept_rows.append(row)
            obs_for_perms.append((s_i, t_i, lr_means))

    if n_perms > 0 and kept_rows:
        used_genes = set()
        for row in kept_rows:
            used_genes.update(row.ligand_subunits)
            used_genes.update(row.receptor_subunits)
            if cofactors:
                for grp_name in (row.agonist, row.antagonist, row.co_A_receptor, row.co_I_receptor):
                    if grp_name and grp_name in cofactors:
                        used_genes.update(g for g in cofactors[grp_name] if g in gene_to_idx)
        used_genes_list = sorted(used_genes)
        used_idx = [gene_to_idx[g] for g in used_genes_list]
        sub_gene_to_idx = {g: i for i, g in enumerate(used_genes_list)}
        X_sub = sp.csr_matrix(X[:, used_idx], dtype=np.float64)
        pvals = _permutation_pvalues(
            X_sub, labels, cell_types, kept_rows, sub_gene_to_idx,
            cofactors, complex_policy, obs_for_perms, n_perms, seed,
        )
        for rec, pv in zip(records, pvals):
            rec["pvalue"] = pv

    if not records:
        cols = [
            "source", "target", "interaction_name", "pathway_name",
            "ligand", "receptor", "annotation", "ligand_mean", "receptor_mean",
            "ligand_prop", "receptor_prop", "ligand_spec", "receptor_spec",
            "ligand_cdf", "receptor_cdf", "lr_means", "natmi_spec",
            "scseq_cdf", "ortho_score",
        ]
        if effective_bg == "pearson":
            cols.append("pearson_resid")
        if spatial_key is not None:
            cols.extend(["spatial_weight", "spatial_score"])
            if sample_key is not None and spatial_aggregation == "per_sample":
                cols.extend(["n_samples_present", "n_samples_detected", "spatial_status"])
        if n_perms > 0:
            cols.extend(["pvalue", "fdr"])
        out = pd.DataFrame(columns=cols)
    else:
        out = pd.concat(records, ignore_index=True)
        if rank_scope == "global":
            col_key = "pearson_resid" if effective_bg == "pearson" else "scseq_cdf"
            out["ortho_score"] = rank_pct(out["natmi_spec"]) * rank_pct(out[col_key])
        if n_perms > 0:
            out["fdr"] = false_discovery_control(
                np.clip(out["pvalue"].to_numpy(dtype=np.float64), 0.0, 1.0), method="bh"
            )
        sort_col = "spatial_score" if spatial_key is not None else "natmi_spec"
        out = out.sort_values(sort_col, ascending=False).reset_index(drop=True)

    if key_added is not None:
        store: dict = {
            "lr_res": out,
            "params": {
                "groupby": groupby,
                "species": eff_species,
                "expr_prop": expr_prop,
                "min_expr_cells": min_expr_cells,
                "complex_policy": complex_policy,
                "use_cofactors": use_cofactors,
                "denoise": denoise,
                "input_norm": input_norm,
                "bg_mode": effective_bg,
                "rank_scope": rank_scope,
                "spatial_key": spatial_key,
                "sample_key": sample_key,
                "spatial_aggregation": spatial_aggregation if (spatial_key and sample_key) else None,
                "spatial_ranges": spatial_ranges_used,
                "include_self": include_self if spatial_key is not None else None,
                "n_perms": n_perms,
                "pathway_method": pathway_method,
            },
        }
        if pathway_method is not None:
            pw_res = aggregate_pathways(out, method=pathway_method)
            store["pathway_res"] = pw_res
            store["signaling_roles"] = signaling_roles(pw_res)
        # Replace atomically after all computations succeed, invalidating stale derived results
        adata.uns[key_added] = store

    return out

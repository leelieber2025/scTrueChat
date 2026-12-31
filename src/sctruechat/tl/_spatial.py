from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from ..db import load_resource


def auto_spatial_ranges(coords: np.ndarray) -> tuple[float, float]:
    """Infer coordinate-scale-invariant contact and secreted ranges from 1-NN spacing.

    Uses the median distance to each cell/spot's nearest neighbor ``d_nn`` as
    one unit of tissue spacing:
    - ``contact_range = 1.8 * d_nn`` (immediate touching neighbors)
    - ``secreted_range = 6.0 * d_nn`` (paracrine diffusion zone)
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        raise ValueError("Spatial coordinates must be a 2D array with at least 2 observations.")
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=2)
    nn1 = dists[:, 1]
    pos_nn = nn1[nn1 > 0]
    d_nn = float(np.median(pos_nn)) if len(pos_nn) > 0 else 1.0
    return 1.8 * d_nn, 6.0 * d_nn


def build_spatial_kernel(
    coords: np.ndarray,
    radius: float,
    *,
    sigma: float | None = None,
    include_self: bool = False,
) -> sp.csr_matrix:
    """Build a truncated Gaussian spatial kernel matrix in ``O(N log N)`` via ``cKDTree``."""
    pts = np.asarray(coords, dtype=np.float64)
    n = pts.shape[0]
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}.")
    sig = (radius / 2.0) if sigma is None else float(sigma)

    tree = cKDTree(pts)
    dist_coo = tree.sparse_distance_matrix(tree, max_distance=radius, output_type="coo_matrix")
    rows = dist_coo.row
    cols = dist_coo.col
    d = dist_coo.data

    if not include_self:
        keep = rows != cols
        rows, cols, d = rows[keep], cols[keep], d[keep]

    weights = np.exp(-0.5 * (d / max(sig, 1e-12)) ** 2)
    K = sp.csr_matrix((weights, (rows, cols)), shape=(n, n), dtype=np.float64)
    if include_self:
        K.setdiag(1.0)
        K.eliminate_zeros()
    return K


def spatial_proximity_matrix(
    coords: np.ndarray,
    labels: np.ndarray,
    cell_types: list[str],
    radius: float,
    *,
    include_self: bool = False,
) -> np.ndarray:
    """Compute an abundance-invariant ``(n_ct x n_ct)`` spatial proximity weight matrix in ``[0, 1]``.

    For each source cell ``i`` in cell type ``s``, computes the kernel-weighted
    neighborhood composition ``P(t | s, d <= radius)``, divides by the baseline
    tissue fraction ``pi_t = n_t / N`` to obtain the spatial contact enrichment
    ratio ``E_{s,t}``, and maps smoothly to ``[0, 1]`` via ``E / (1 + E)``:

    - ``0.0`` when cell types ``s`` and ``t`` have zero neighbors within ``radius``
    - ``~0.5`` under random spatial mixing (invariant to cell-type abundance)
    - ``(0.5, 1.0)`` when ``s`` and ``t`` are spatially co-localized.
    """
    n_ct = len(cell_types)
    ct_to_idx = {ct: i for i, ct in enumerate(cell_types)}
    valid_mask = np.isin(labels, cell_types)
    pts_v = np.asarray(coords, dtype=np.float64)[valid_mask]
    codes = np.array([ct_to_idx[c] for c in labels[valid_mask]], dtype=np.int64)
    n_v = len(codes)

    if n_v < 2:
        return np.zeros((n_ct, n_ct), dtype=np.float64)

    K = build_spatial_kernel(pts_v, radius=radius, include_self=include_self)

    # Row-normalize K so each cell with >=1 neighbor contributes total weight 1
    row_sum = np.asarray(K.sum(axis=1)).ravel()
    inv_row = np.where(row_sum > 0, 1.0 / np.maximum(row_sum, 1e-12), 0.0)
    K_norm = sp.diags(inv_row) @ K

    # One-hot cell-type membership matrix M (n_v x n_ct)
    M = sp.csr_matrix(
        (np.ones(n_v, dtype=np.float64), (np.arange(n_v), codes)),
        shape=(n_v, n_ct),
    )
    # cell_type_contact[s, t] = mean over cells i in s of P(t | i, d <= radius)
    ct_counts = np.bincount(codes, minlength=n_ct).astype(np.float64)
    raw_sum = (M.T @ (K_norm @ M)).toarray()
    cond_prob = raw_sum / np.maximum(ct_counts[:, None], 1.0)

    pi_t = ct_counts / float(n_v)
    enrichment = np.where(pi_t[None, :] > 0, cond_prob / np.maximum(pi_t[None, :], 1e-12), 0.0)
    return enrichment / (1.0 + enrichment)


def spatial_local_scores(
    adata: ad.AnnData,
    interaction: str,
    *,
    spatial_key: str = "spatial",
    resource: str | pd.DataFrame = "sctruechat_human",
    layer: str | None = None,
    use_raw: bool = False,
    radius: float | None = None,
    include_self: bool = False,
    complex_policy: str = "min",
) -> pd.DataFrame:
    """Compute per-cell/spot local spatial LR coupling scores for a single interaction.

    For each cell/spot ``i``, computes:
    - ``ligand_expr``: local ligand (or complex) expression :math:`L_i`
    - ``receptor_expr``: local receptor (or complex) expression :math:`R_i`
    - ``sending_score``: :math:`L_i \\cdot (W_{\\text{norm}} R)_i` (ligand cells adjacent to receptors)
    - ``receiving_score``: :math:`R_i \\cdot (W_{\\text{norm}} L)_i` (receptor cells adjacent to ligands)
    - ``local_score``: ``0.5 * (sending_score + receiving_score)``
    """
    if spatial_key not in adata.obsm:
        raise KeyError(f"Key {spatial_key!r} not found in adata.obsm.")

    res_df = load_resource(resource)
    match = res_df[res_df["interaction_name"] == interaction]
    if match.empty:
        raise ValueError(f"Interaction {interaction!r} not found in resource {resource!r}.")
    row = match.iloc[0]

    if layer is not None:
        X = adata.layers[layer]
        var_names = adata.var_names
    elif use_raw and adata.raw is not None:
        X = adata.raw.X
        var_names = adata.raw.var_names
    else:
        X = adata.X
        var_names = adata.var_names

    gene_to_idx = {g: i for i, g in enumerate(var_names)}
    for g in (*row["ligand_subunits"], *row["receptor_subunits"]):
        if g not in gene_to_idx:
            raise KeyError(f"Subunit gene {g!r} for {interaction!r} not found in adata.var_names.")

    def _extract_complex(subunits: tuple[str, ...]) -> np.ndarray:
        ids = [gene_to_idx[g] for g in subunits]
        sub = X[:, ids]
        arr = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
        arr = np.asarray(arr, dtype=np.float64)
        if arr.shape[1] == 1:
            return arr[:, 0]
        if complex_policy == "min":
            return arr.min(axis=1)
        if complex_policy == "gmean":
            return np.exp(np.mean(np.log(np.maximum(arr, 0.0) + 1e-12), axis=1)) - 1e-12
        return arr.mean(axis=1)

    lig_vec = _extract_complex(row["ligand_subunits"])
    rec_vec = _extract_complex(row["receptor_subunits"])

    coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    if radius is None:
        c_r, s_r = auto_spatial_ranges(coords)
        ann = str(row["annotation"])
        radius = c_r if ann in {"Cell-Cell Contact", "ECM-Receptor"} else s_r

    K = build_spatial_kernel(coords, radius=float(radius), include_self=include_self)
    row_sum = np.asarray(K.sum(axis=1)).ravel()
    inv_row = np.where(row_sum > 0, 1.0 / np.maximum(row_sum, 1e-12), 0.0)
    W = sp.diags(inv_row) @ K

    nbr_rec = W @ rec_vec
    nbr_lig = W @ lig_vec
    sending = lig_vec * nbr_rec
    receiving = rec_vec * nbr_lig

    return pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "ligand_expr": lig_vec,
            "receptor_expr": rec_vec,
            "sending_score": sending,
            "receiving_score": receiving,
            "local_score": 0.5 * (sending + receiving),
        },
        index=adata.obs_names,
    )

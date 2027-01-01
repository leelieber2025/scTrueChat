from __future__ import annotations

import numbers
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from ..db import load_cofactors, load_resource
from ..db._resource import _infer_species, resolve_resource_name
from ._expression import aggregate_complex, cofactor_factor, resolve_expression_matrix


def is_contact(annotation: str) -> bool:
    """Whether an interaction needs touching cells (contact range) or can diffuse."""
    return str(annotation) in {"Cell-Cell Contact", "ECM-Receptor"}


def warn_single_section() -> None:
    """Overlapping sections analyzed as one create false neighbors and a wrong auto range."""
    warnings.warn(
        "No sample_key: all cells are treated as one tissue section. If the data hold several "
        "sections, pass sample_key, otherwise cells of different sections count as neighbors.",
        UserWarning,
        stacklevel=3,
    )


def section_ranges(
    coords: np.ndarray, spatial_range: str | float | tuple[float, float]
) -> tuple[float, float]:
    """``(contact_range, secreted_range)`` of one section for any ``spatial_range`` setting."""
    if isinstance(spatial_range, str) and spatial_range == "auto":
        return auto_spatial_ranges(coords) if len(coords) >= 2 else (1.8, 6.0)
    if isinstance(spatial_range, numbers.Real):
        return float(spatial_range), float(spatial_range)
    if isinstance(spatial_range, (tuple, list)) and len(spatial_range) == 2:
        return float(spatial_range[0]), float(spatial_range[1])
    raise ValueError(
        "spatial_range must be 'auto', a positive float, or a (contact, secreted) tuple."
    )


def sample_labels(adata: ad.AnnData, sample_key: str | None) -> np.ndarray:
    """Integer section code of each cell; one section if ``sample_key`` is ``None``."""
    if sample_key is None:
        return np.zeros(adata.n_obs, dtype=np.int64)
    if sample_key not in adata.obs:
        raise KeyError(f"Column {sample_key!r} not found in adata.obs.")
    codes = pd.factorize(adata.obs[sample_key])[0]
    if (codes < 0).any():
        raise ValueError(f"adata.obs[{sample_key!r}] has missing values.")
    return codes


def auto_spatial_ranges(
    coords: np.ndarray, samples: np.ndarray | None = None
) -> tuple[float, float]:
    """Infer coordinate-scale-invariant contact and secreted ranges from 1-NN spacing.

    Uses the median distance to each cell/spot's nearest neighbor ``d_nn`` as
    one unit of tissue spacing:
    - ``contact_range = 1.8 * d_nn`` (immediate touching neighbors)
    - ``secreted_range = 6.0 * d_nn`` (paracrine diffusion zone)
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        raise ValueError("Spatial coordinates must be a 2D array with at least 2 observations.")
    samples = np.zeros(len(pts), dtype=np.int64) if samples is None else samples
    sections = [pts[samples == s] for s in np.unique(samples) if int((samples == s).sum()) >= 2]
    if not sections:
        return 1.8, 6.0
    nn1 = np.concatenate([cKDTree(p).query(p, k=2)[0][:, 1] for p in sections])
    pos_nn = nn1[(nn1 > 0) & np.isfinite(nn1)]
    d_nn = float(np.median(pos_nn)) if len(pos_nn) > 0 else 1.0
    return 1.8 * d_nn, 6.0 * d_nn


def auto_spatial_ranges_per_section(
    coords: np.ndarray, samples: np.ndarray
) -> dict[int, tuple[float, float]]:
    """Infer ``(contact_range, secreted_range)`` independently per tissue section."""
    pts = np.asarray(coords, dtype=np.float64)
    out: dict[int, tuple[float, float]] = {}
    for s in np.unique(samples):
        p = pts[samples == s]
        if len(p) < 2:
            out[int(s)] = (1.8, 6.0)
            continue
        nn1 = cKDTree(p).query(p, k=2)[0][:, 1]
        pos_nn = nn1[(nn1 > 0) & np.isfinite(nn1)]
        d_nn = float(np.median(pos_nn)) if len(pos_nn) > 0 else 1.0
        out[int(s)] = (1.8 * d_nn, 6.0 * d_nn)
    return out


def build_spatial_kernel(
    coords: np.ndarray,
    radius: float | dict[int, float],
    *,
    samples: np.ndarray | None = None,
    sigma: float | None = None,
    include_self: bool = False,
) -> sp.csr_matrix:
    """Build a truncated Gaussian spatial kernel matrix in ``O(N log N)`` via ``cKDTree``.

    Only cells with the same ``samples`` value (tissue section) are neighbors. ``radius``
    may be a single float or a ``{section_code: radius}`` dict for multi-resolution sections.
    """
    pts = np.asarray(coords, dtype=np.float64)
    n = pts.shape[0]
    if not isinstance(radius, dict) and radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}.")

    samples = np.zeros(n, dtype=np.int64) if samples is None else samples
    parts = []
    for s in np.unique(samples):
        r_s = float(radius[int(s)]) if isinstance(radius, dict) else float(radius)
        if r_s <= 0:
            raise ValueError(f"radius must be positive, got {r_s}.")
        sig_s = (r_s / 2.0) if sigma is None else float(sigma)
        idx = np.flatnonzero(samples == s)
        tree = cKDTree(pts[idx])
        coo = tree.sparse_distance_matrix(tree, max_distance=r_s, output_type="coo_matrix")
        w_s = np.exp(-0.5 * (coo.data / max(sig_s, 1e-12)) ** 2)
        parts.append((idx[coo.row], idx[coo.col], w_s))
    rows, cols, weights = (np.concatenate(p) for p in zip(*parts))

    if not include_self:
        keep = rows != cols
        rows, cols, weights = rows[keep], cols[keep], weights[keep]

    K = sp.csr_matrix((weights, (rows, cols)), shape=(n, n), dtype=np.float64)
    if include_self:
        K.setdiag(1.0)
        K.eliminate_zeros()
    return K


def mean_composition(
    labels: np.ndarray, cell_types: list[str], samples: np.ndarray
) -> np.ndarray:
    """Cell-type fractions averaged over sections with equal weight, ``(n_ct,)``."""
    keep = np.isin(labels, cell_types)
    table = pd.crosstab(samples[keep], labels[keep], normalize="index")
    return table.reindex(columns=cell_types, fill_value=0.0).mean(axis=0).to_numpy()


def spatial_proximity_matrix(
    coords: np.ndarray,
    labels: np.ndarray,
    cell_types: list[str],
    radius: float | dict[int, float],
    *,
    samples: np.ndarray | None = None,
    include_self: bool = False,
    composition: np.ndarray | None = None,
) -> np.ndarray:
    """Compute an abundance-invariant ``(n_ct x n_ct)`` spatial proximity weight matrix in ``[0, 1]``.

    The neighbor density ``rho[s, t]`` is the kernel weight between cells of types ``s`` and
    ``t`` per possible pair of such cells in the same section. Its expectation does not depend
    on how many cells of any type were captured. It is compared with the density expected
    around ``s`` for a tissue of fixed ``composition``, ``E = rho[s, t] / sum_u(pi[u] * rho[s, u])``,
    and mapped to ``[0, 1]`` by ``E / (1 + E)``:

    - ``0.0`` when cell types ``s`` and ``t`` have zero neighbors within ``radius``
    - ``~0.5`` under random spatial mixing (invariant to cell-type abundance)
    - ``(0.5, 1.0)`` when ``s`` and ``t`` are spatially co-localized.

    ``composition`` holds the reference fractions ``pi`` (default: the fractions of these
    cells). Sections are comparable when they share one composition, because the gain or loss of
    a third cell type then does not move the baseline.
    """
    n_ct = len(cell_types)
    valid = np.isin(labels, cell_types)
    codes = pd.Categorical(labels[valid], categories=cell_types).codes.astype(np.int64)
    n_v = len(codes)
    if n_v < 2:
        return np.zeros((n_ct, n_ct), dtype=np.float64)
    samples = np.zeros(n_v, dtype=np.int64) if samples is None else samples[valid]
    pts = np.asarray(coords, dtype=np.float64)[valid]
    if composition is None:
        composition = np.bincount(codes, minlength=n_ct) / n_v

    K = build_spatial_kernel(pts, radius=radius, samples=samples, include_self=include_self)
    M = sp.csr_matrix((np.ones(n_v), (np.arange(n_v), codes)), shape=(n_v, n_ct))
    observed = (M.T @ (K @ M)).toarray()
    counts = pd.crosstab(samples, codes).reindex(columns=range(n_ct), fill_value=0)
    counts = counts.to_numpy(dtype=np.float64)
    pairs = counts.T @ counts
    if not include_self:
        pairs -= np.diag(counts.sum(axis=0))

    density = np.divide(observed, pairs, out=np.zeros_like(observed), where=pairs > 0)
    # Types without any pair in these cells cannot enter the baseline
    pi = composition * (pairs > 0)
    pi = np.divide(pi, pi.sum(axis=1, keepdims=True), out=np.zeros_like(pi), where=pi.any(axis=1, keepdims=True))
    expected = (pi * density).sum(axis=1, keepdims=True)
    total = density + expected
    return np.divide(density, total, out=np.zeros_like(density), where=total > 0)


def spatial_local_scores(
    adata: ad.AnnData,
    interaction: str,
    *,
    spatial_key: str = "spatial",
    sample_key: str | None = None,
    resource: str | pd.DataFrame | None = None,
    layer: str | None = None,
    use_raw: bool = False,
    input: str = "auto",
    species: str | None = None,
    radius: float | None = None,
    include_self: bool = False,
    complex_policy: str = "min",
    use_cofactors: bool = True,
) -> pd.DataFrame:
    """Compute per-cell/spot local spatial LR coupling scores for a single interaction.

    For each cell/spot ``i``, computes:
    - ``ligand_expr``: local ligand (or complex) expression :math:`L_i`
    - ``receptor_expr``: local receptor (or complex) expression :math:`R_i`
    - ``sending_score``: :math:`L_i \\cdot (W_{\\text{norm}} R)_i` (ligand cells adjacent to receptors)
    - ``receiving_score``: :math:`R_i \\cdot (W_{\\text{norm}} L)_i` (receptor cells adjacent to ligands)
    - ``local_score``: ``0.5 * (sending_score + receiving_score)``

    As in :func:`communicate`, expression is modulated by CellChatDB cofactors
    (``use_cofactors``), and with ``sample_key`` only cells of the same section are neighbors.
    """
    if spatial_key not in adata.obsm:
        raise KeyError(f"Key {spatial_key!r} not found in adata.obsm.")

    if sample_key is None:
        warn_single_section()

    eff_resource = resolve_resource_name(resource, species)
    res_df = load_resource(eff_resource)
    match = res_df[res_df["interaction_name"] == interaction]
    if match.empty:
        raise ValueError(f"Interaction {interaction!r} not found in resource {eff_resource!r}.")
    row = match.iloc[0]

    X, var_names, _ = resolve_expression_matrix(
        adata, layer=layer, use_raw=use_raw, input=input
    )

    gene_to_idx = {g: i for i, g in enumerate(var_names)}
    for g in (*row["ligand_subunits"], *row["receptor_subunits"]):
        if g not in gene_to_idx:
            raise KeyError(f"Subunit gene {g!r} for {interaction!r} not found in adata.var_names.")

    eff_species = species or _infer_species(eff_resource) or res_df.attrs.get("species")
    cofactors = load_cofactors(eff_species) if (use_cofactors and eff_species is not None) else {}

    def _expression(subunits: tuple[str, ...], positive: str, negative: str) -> np.ndarray:
        groups = [cofactors.get(positive, ()), cofactors.get(negative, ())]
        genes = sorted({*subunits, *(g for grp in groups for g in grp if g in gene_to_idx)})
        sub = X[:, [gene_to_idx[g] for g in genes]]
        arr = np.asarray(sub.toarray() if sp.issparse(sub) else sub, dtype=np.float64)
        idx = {g: i for i, g in enumerate(genes)}
        expr = aggregate_complex(arr[:, [idx[g] for g in subunits]].T, complex_policy)
        return expr * cofactor_factor(arr, idx, cofactors, positive, negative)

    lig_vec = _expression(row["ligand_subunits"], row["agonist"], row["antagonist"])
    rec_vec = _expression(row["receptor_subunits"], row["co_A_receptor"], row["co_I_receptor"])

    coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    samples = sample_labels(adata, sample_key)
    eff_radius: float | dict[int, float]
    if radius is None:
        contact = is_contact(row["annotation"])
        if sample_key is not None and len(np.unique(samples)) > 1:
            per_sec = auto_spatial_ranges_per_section(coords, samples)
            eff_radius = {k: v[0] if contact else v[1] for k, v in per_sec.items()}
        else:
            c_r, s_r = auto_spatial_ranges(coords, samples)
            eff_radius = c_r if contact else s_r
    else:
        eff_radius = float(radius)

    K = build_spatial_kernel(coords, eff_radius, samples=samples, include_self=include_self)
    row_sum = np.asarray(K.sum(axis=1)).ravel()
    inv_row = np.where(row_sum > 0, 1.0 / np.maximum(row_sum, 1e-12), 0.0)
    W = sp.diags(inv_row) @ K

    nbr_rec = W @ rec_vec
    nbr_lig = W @ lig_vec
    sending = lig_vec * nbr_rec
    receiving = rec_vec * nbr_lig

    out = pd.DataFrame(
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
    if coords.shape[1] >= 3:
        out.insert(2, "z", coords[:, 2])
    return out

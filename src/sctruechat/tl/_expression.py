from __future__ import annotations

import logging
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

_AUTO_INT_MAX = 2.0
_AUTO_INT_ROWSUM = 10.0


def _matrix_min_max_is_int(X: sp.spmatrix | np.ndarray) -> tuple[float, float, bool, float]:
    """Inspect min, max, integrality, and max row sum identically across dense/sparse formats.

    Checks all values in chunks (1M elements) to reject NaN/Inf and guarantee invariance to
    matrix storage format (dense, CSR, CSC) and cell ordering.
    """
    if sp.issparse(X):
        if not getattr(X, "has_canonical_format", False):
            X = X.tocsr(copy=True)
            X.sum_duplicates()
        vals = X.data
        max_row_sum = float(np.asarray(X.sum(axis=1)).max()) if X.shape[0] > 0 else 0.0
    else:
        arr = np.asarray(X)
        vals = arr.ravel()
        max_row_sum = float(arr.sum(axis=1).max()) if arr.shape[0] > 0 else 0.0
    if vals.size == 0:
        return 0.0, 0.0, True, 0.0

    is_int_dtype = np.issubdtype(vals.dtype, np.integer)
    is_int = True
    vmin = float("inf")
    vmax = float("-inf")
    chunk = 1_000_000
    for start in range(0, vals.size, chunk):
        block = vals[start : start + chunk]
        if not is_int_dtype and not np.isfinite(block).all():
            raise ValueError(
                "Expression matrix contains NaN or Inf values. Clean or filter invalid entries first."
            )
        b_min = float(block.min())
        b_max = float(block.max())
        if b_min < vmin:
            vmin = b_min
        if b_max > vmax:
            vmax = b_max
        if is_int and not is_int_dtype:
            if not np.allclose(block, np.rint(block), atol=1e-6, rtol=0.0):
                is_int = False
    if sp.issparse(X) and X.nnz < X.shape[0] * X.shape[1]:
        vmin = min(vmin, 0.0)
        vmax = max(vmax, 0.0)
    return vmin, vmax, is_int, max_row_sum


def _normalize_log1p_cp10k(
    X: sp.spmatrix | np.ndarray, target_sum: float = 1e4
) -> sp.csr_matrix | np.ndarray:
    """Sparse-safe library-size normalization (CP10k) followed by ``log1p``."""
    if sp.issparse(X):
        mat = X.tocsr().astype(np.float64, copy=True)
        mat.sum_duplicates()
        row_sums = np.asarray(mat.sum(axis=1)).ravel()
        safe = np.where(row_sums > 0, row_sums, 1.0)
        scale = np.where(row_sums > 0, target_sum / safe, 0.0)
        mat.data *= np.repeat(scale, np.diff(mat.indptr))
        np.log1p(mat.data, out=mat.data)
        return mat
    arr = np.asarray(X, dtype=np.float64).copy()
    row_sums = arr.sum(axis=1, keepdims=True)
    safe = np.where(row_sums > 0, row_sums, 1.0)
    arr *= np.where(row_sums > 0, target_sum / safe, 0.0)
    np.log1p(arr, out=arr)
    return arr


def resolve_expression_matrix(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    use_raw: bool = False,
    input: str = "auto",
) -> tuple[sp.spmatrix | np.ndarray, pd.Index, str]:
    """Select and validate the expression matrix, auto-normalizing raw counts when detected.

    Parameters
    ----------
    input
        ``"auto"`` (default), ``"counts"`` (always apply CP10k + log1p), or
        ``"lognorm"`` (use as-is without normalizing).

    Priority when ``layer is None`` and ``use_raw is False``:
    1. ``adata.layers["counts"]`` if present and non-negative integer counts (auto CP10k + log1p).
    2. ``adata.X``: auto CP10k + log1p if non-negative integer counts
       (``max >= 2`` or ``max_row_sum > 10``); raises ``ValueError`` on negative/scaled
       matrices or ``NaN``/``Inf`` values; warns if non-integer values exceed 15.
    """
    if input not in {"auto", "counts", "lognorm"}:
        raise ValueError(f"Unknown input={input!r}. Choose from 'auto', 'counts', 'lognorm'.")
    if getattr(adata, "isbacked", False):
        raise ValueError(
            "Backed AnnData objects are not supported directly. Call `adata = adata.to_memory()` first."
        )

    selected_names = (
        adata.raw.var_names
        if layer is None and use_raw and adata.raw is not None
        else adata.var_names
    )
    if not selected_names.is_unique:
        duplicates = selected_names[selected_names.duplicated()].unique().tolist()
        raise ValueError(
            f"Expression matrix has duplicate gene names: {duplicates[:5]}. "
            "Resolve duplicate genes before analysis."
        )

    if layer is not None:
        X, var_names = adata.layers[layer], adata.var_names
        source = f"layer:{layer}"
    elif use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True requested, but adata.raw is None.")
        X, var_names = adata.raw.X, adata.raw.var_names
        source = "raw"
    elif input != "lognorm" and "counts" in adata.layers:
        X_c = adata.layers["counts"]
        vmin_c, vmax_c, is_int_c, _ = _matrix_min_max_is_int(X_c)
        if vmin_c >= -1e-6 and vmax_c > 0 and (input == "counts" or is_int_c):
            if adata.raw is not None and adata.raw.n_vars > adata.n_vars:
                warnings.warn(
                    f"adata has {adata.n_vars} genes whereas adata.raw has {adata.raw.n_vars} "
                    "genes; pass use_raw=True if ligands/receptors were subsetted out.",
                    UserWarning,
                    stacklevel=3,
                )
            elif adata.n_vars < 5000 and adata.raw is None and vmax_c >= 2.0:
                warnings.warn(
                    f"Normalizing adata.layers['counts'] across only {adata.n_vars} genes; "
                    "if adata was subsetted (e.g. to HVGs), library sizes may be distorted. "
                    "Pass input='lognorm' to use pre-normalized adata.X directly.",
                    UserWarning,
                    stacklevel=3,
                )
            logger.info("Using adata.layers['counts'] with automatic CP10k + log1p normalization.")
            return _normalize_log1p_cp10k(X_c), adata.var_names, "counts_layer_normalized"
        X, var_names = adata.X, adata.var_names
        source = "X"
    else:
        X, var_names = adata.X, adata.var_names
        source = "X"

    if not use_raw and layer is None and adata.raw is not None and adata.raw.n_vars > adata.n_vars:
        warnings.warn(
            f"adata.X has {adata.n_vars} genes whereas adata.raw has {adata.raw.n_vars} genes "
            "(likely subsetted to HVGs); pass use_raw=True to score on the full transcriptome.",
            UserWarning,
            stacklevel=3,
        )

    if sp.issparse(X) and not getattr(X, "has_canonical_format", False):
        X = X.tocsr(copy=True)
        X.sum_duplicates()
    vmin, vmax, is_int, max_row_sum = _matrix_min_max_is_int(X)
    if vmin < -1e-6:
        raise ValueError(
            f"Negative expression values detected in {source} (min={vmin:.2f}), which looks like "
            "scaled/z-scored data. scTrueChat requires raw counts (layers['counts']) or "
            "non-negative log-normalized expression; pass layer=... or use_raw=True."
        )

    if input == "counts":
        return _normalize_log1p_cp10k(X), var_names, f"{source}_counts_normalized"

    if input == "lognorm":
        if vmax > 20.0:
            warnings.warn(
                f"Input matrix ({source}) has max={vmax:.1f} with input='lognorm'; "
                "verify that values are log-transformed.",
                UserWarning,
                stacklevel=3,
            )
        return X, var_names, f"{source}_log_normalized"

    # input == "auto"
    if is_int and (vmax >= _AUTO_INT_MAX or max_row_sum > _AUTO_INT_ROWSUM):
        logger.info(
            "Detected raw integer counts in %s (max=%.0f, max_row_sum=%.0f); "
            "applying CP10k + log1p normalization.",
            source,
            vmax,
            max_row_sum,
        )
        return _normalize_log1p_cp10k(X), var_names, f"{source}_auto_normalized"

    if not is_int and vmax > 15.0:
        warnings.warn(
            f"Input matrix ({source}) has non-integer values with max={vmax:.1f} (> 15), "
            "which looks like un-logged counts (e.g. SoupX) or CP10k without log1p. "
            "Pass input='counts' to normalize+log1p automatically, or log1p-transform first.",
            UserWarning,
            stacklevel=3,
        )
        return X, var_names, f"{source}_unlogged_warned"

    logger.info("Detected log-normalized expression in %s (max=%.2f); using directly.", source, vmax)
    return X, var_names, f"{source}_log_normalized"


def round_significant(x: np.ndarray, digits: int = 10) -> np.ndarray:
    """Round to significant digits, so that values equal up to rounding error tie in ranks."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore"):
        exponent = np.where(x == 0, 0.0, np.floor(np.log10(np.abs(x))))
    scale = 10.0 ** (digits - 1 - exponent)
    return np.round(x * scale) / scale


def rank_pct(x: np.ndarray) -> np.ndarray:
    """Percentile ranks with averaged ties."""
    return pd.Series(round_significant(x)).rank(pct=True).to_numpy()


def cofactor_factor(
    gene_means: np.ndarray,
    gene_to_idx: dict[str, int],
    cofactors: dict[str, tuple[str, ...]],
    pos_group: str,
    neg_group: str,
) -> np.ndarray:
    """CellChat v2 cofactor modulation factor: (1 + agonist/coA) / (1 + antagonist/coI)."""
    n_ct = gene_means.shape[0]
    factor = np.ones(n_ct, dtype=np.float64)
    if pos_group and pos_group in cofactors:
        ids = [gene_to_idx[g] for g in cofactors[pos_group] if g in gene_to_idx]
        if ids:
            factor *= 1.0 + gene_means[:, ids].mean(axis=1)
    if neg_group and neg_group in cofactors:
        ids = [gene_to_idx[g] for g in cofactors[neg_group] if g in gene_to_idx]
        if ids:
            factor /= 1.0 + gene_means[:, ids].mean(axis=1)
    return factor


def aggregate_complex(values: np.ndarray, policy: str) -> np.ndarray:
    if values.shape[0] == 1:
        return values[0]
    if policy == "min":
        return values.min(axis=0)
    if policy == "gmean":
        return np.exp(np.mean(np.log(np.maximum(values, 0.0) + 1e-12), axis=0)) - 1e-12
    if policy == "mean":
        return values.mean(axis=0)
    raise ValueError(f"Unknown complex_policy {policy!r}. Choose from 'min', 'gmean', 'mean'.")


def _soft_gmean(x: np.ndarray, eps: float) -> np.ndarray:
    """Soft geometric mean along the last axis; strictly 0 when all subunits are 0."""
    if x.shape[-1] == 1:
        return x[..., 0]
    any_pos = (x > 0).any(axis=-1)
    gm = np.exp(np.mean(np.log(x + eps), axis=-1)) - eps
    return np.where(any_pos, np.maximum(gm, 0.0), 0.0)


def adaptive_min_cells(ct_sizes: np.ndarray, min_expr_cells: int) -> np.ndarray:
    """Per-cluster expressing-cell threshold that scales down for small clusters.

    For large clusters returns ``min_expr_cells`` (default 5); for small clusters
    scales as ``max(2, ceil(0.05 * n_c))`` capped at ``min_expr_cells`` so 10%-expressed
    receptors in 20–50 cell clusters are preserved while single-cell noise is rejected.
    """
    if min_expr_cells <= 0:
        return np.zeros_like(ct_sizes, dtype=np.float64)
    return np.minimum(
        float(min_expr_cells),
        np.maximum(2.0, np.ceil(0.05 * np.asarray(ct_sizes, dtype=np.float64))),
    )


def global_subunit_expr_ok(
    n_expr_by_gene: np.ndarray,
    l_ids: list[int],
    r_ids: list[int],
    min_expr_cells: int,
) -> bool:
    """Return True iff every ligand and receptor subunit has >= min_expr_cells cells globally."""
    if min_expr_cells <= 0:
        return True
    return bool(
        (n_expr_by_gene[l_ids] >= min_expr_cells).all()
        and (n_expr_by_gene[r_ids] >= min_expr_cells).all()
    )


def complex_coexpr_ok(
    n_expr_ct_gene: np.ndarray,
    ids: list[int],
    ct_min_expr: np.ndarray,
) -> bool:
    """Return True iff a multi-subunit complex is co-expressed in >= 1 cell type above threshold."""
    if len(ids) <= 1:
        return True
    return bool((n_expr_ct_gene[:, ids] >= ct_min_expr[:, None]).all(axis=1).any())


def warn_missing_cofactor_species(
    resource: str | pd.DataFrame,
    eff_species: str | None,
    use_cofactors: bool,
) -> None:
    """Warn when a custom/concatenated resource DataFrame lacks species metadata for cofactors."""
    if use_cofactors and eff_species is None and isinstance(resource, pd.DataFrame):
        warnings.warn(
            "Custom resource DataFrame has no species metadata; cofactor modulation is disabled. "
            "Pass species='human' or species='mouse' to enable CellChatDB v2 cofactors.",
            UserWarning,
            stacklevel=3,
        )


def assign_pseudo_replicates(
    group_keys: np.ndarray,
    k: int,
    seed: int = 1337,
    arm_prefixes: np.ndarray | None = None,
) -> np.ndarray:
    """Randomly partition each group (e.g. condition × cell_type) into ``k`` balanced pseudo-replicates.

    When ``arm_prefixes`` is provided (e.g. condition labels), each pseudo-replicate ID is
    prefixed with its arm label so pseudo-replicates across conditions are strictly disjoint
    and never enter paired tests.
    """
    if k < 2:
        raise ValueError(f"pseudo_replicates must be >= 2, got {k}.")
    rng = np.random.default_rng(seed)
    out = np.empty(len(group_keys), dtype=object)
    for key in pd.unique(group_keys):
        idx = np.flatnonzero(group_keys == key)
        perm = rng.permutation(idx)
        pref = f"{arm_prefixes[idx[0]]}_" if arm_prefixes is not None else ""
        for j, sub_idx in enumerate(np.array_split(perm, k)):
            out[sub_idx] = f"{pref}pseudo_{j}"
    return out


def v3b_side_ref(
    means: np.ndarray,
    ids: list[int],
    cf: np.ndarray | float = 1.0,
    eps: float | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute V3b reference ``(col_sum, row_sum, side_score)`` on ``(n_ct, n_genes)``.

    Returns strictly zero scores if any required subunit is globally unexpressed
    (``col_sum == 0``) or if a multi-subunit complex is never co-expressed in
    any cell type.
    """
    n_ct = means.shape[0]
    if eps is None:
        eps = 0.01 / n_ct
    sub = np.maximum(means[:, ids], 0.0)
    sq = np.sqrt(sub)
    col_sum = sq.sum(axis=0)
    if (col_sum <= 0).any():
        return col_sum, 0.0, np.zeros(n_ct, dtype=np.float64)
    if len(ids) > 1 and not (sub > 0).all(axis=1).any():
        return col_sum, 0.0, np.zeros(n_ct, dtype=np.float64)
    spec_sqrt = sq / col_sum
    score = _soft_gmean(spec_sqrt, eps) * cf
    row_sum = float(score.sum())
    side = score / row_sum if row_sum > 0 else np.zeros(n_ct, dtype=np.float64)
    return col_sum, row_sum, side


def v3b_side_score(
    means: np.ndarray,
    ids: list[int],
    cf: np.ndarray | float = 1.0,
    eps: float | None = None,
    *,
    ref: tuple[np.ndarray, float] | None = None,
) -> np.ndarray:
    """V3b side specificity: per-subunit sqrt-NATMI -> soft geometric mean -> cofactor -> row-norm.

    Supports ``means`` of shape ``(n_ct, n_genes)`` or ``(..., n_ct, n_genes)``.
    When ``ref=(col_sum, row_sum)`` from ``v3b_side_ref`` is provided, normalizes
    against the shared pooled reference so global expression shifts are preserved.
    """
    n_ct = means.shape[-2]
    if eps is None:
        eps = 0.01 / n_ct
    if ref is None:
        if means.ndim != 2:
            raise ValueError("ref must be provided when means has more than 2 dimensions.")
        _, _, side = v3b_side_ref(means, ids, cf, eps)
        return side

    col_sum, row_sum = ref
    if row_sum <= 0 or (col_sum <= 0).any():
        return np.zeros(means.shape[:-1], dtype=np.float64)
    sq = np.sqrt(np.maximum(means[..., ids], 0.0))
    spec_sqrt = sq / col_sum
    score = _soft_gmean(spec_sqrt, eps) * cf
    return score / row_sum


def lr_expression(
    means: np.ndarray,
    rows: list,
    gene_to_idx: dict[str, int],
    cofactors: dict[str, tuple[str, ...]],
    complex_policy: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Ligand and receptor expression, each ``(n_interactions, *means.shape[:-1])``."""
    flat = means.reshape(-1, means.shape[-1])
    out = np.empty((2, len(rows), len(flat)))
    for i, row in enumerate(rows):
        for j, (genes, pos, neg) in enumerate(
            (
                (row.ligand_subunits, row.agonist, row.antagonist),
                (row.receptor_subunits, row.co_A_receptor, row.co_I_receptor),
            )
        ):
            expr = aggregate_complex(flat[:, [gene_to_idx[g] for g in genes]].T, complex_policy)
            out[j, i] = expr * cofactor_factor(flat, gene_to_idx, cofactors, pos, neg)
    lig, rec = out.reshape(2, len(rows), *means.shape[:-1])
    return lig, rec

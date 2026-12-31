from __future__ import annotations

import numpy as np
import pandas as pd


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


def v3b_side_ref(
    means: np.ndarray,
    ids: list[int],
    cf: np.ndarray | float = 1.0,
    eps: float | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute V3b reference ``(col_sum, row_sum, side_score)`` on ``(n_ct, n_genes)``."""
    n_ct = means.shape[0]
    if eps is None:
        eps = 0.01 / n_ct
    sq = np.sqrt(np.maximum(means[:, ids], 0.0))
    col_sum = sq.sum(axis=0)
    safe_col = np.where(col_sum > 0, col_sum, 1.0)
    spec_sqrt = np.where(col_sum > 0, sq / safe_col, 0.0)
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
    if row_sum <= 0:
        return np.zeros(means.shape[:-1], dtype=np.float64)
    sq = np.sqrt(np.maximum(means[..., ids], 0.0))
    safe_col = np.where(col_sum > 0, col_sum, 1.0)
    spec_sqrt = np.where(col_sum > 0, sq / safe_col, 0.0)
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

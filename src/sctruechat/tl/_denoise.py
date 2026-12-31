from __future__ import annotations

import logging

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

logger = logging.getLogger(__name__)


def denoise_lr_means(
    X: sp.spmatrix | np.ndarray,
    labels: np.ndarray,
    cell_types: list[str],
    gene_means: np.ndarray,
    target_idx: list[int],
    *,
    n_comp: int = 15,
    ridge: float = 5.0,
    blend: float = 0.3,
    seed: int = 1337,
) -> np.ndarray:
    """Self-supervised whole-transcriptome Empirical-Bayes denoising (EB-Tx) for LR genes.

    Splits each cell type into balanced metacell shards, extracts low-rank SVD programs from
    non-target variable genes (preventing target leakage), estimates 2-fold out-of-fold
    ``R^2`` per target gene on ``sqrt(mean)``, and shrinks noisy observations toward their
    whole-transcriptome prediction proportionally to ``blend * cv_r2``.

    Returns a copy of ``gene_means`` with ``target_idx`` columns replaced by ``denoised_sq**2``
    so downstream ``v3b_side_score`` receives the denoised ``sqrt(mean)`` directly. Falls back
    to unmodified ``gene_means`` and logs a warning when the dataset has too few shards,
    background genes, or SVD components.
    """

    def unchanged(reason: str) -> np.ndarray:
        logger.warning("denoise=True left ligand/receptor means unchanged: %s", reason)
        return gene_means

    if not target_idx:
        return unchanged("no ligand or receptor genes were measured")
    if len(cell_types) < 2:
        return unchanged("fewer than 2 cell types")

    is_sparse = sp.issparse(X)
    if is_sparse and not sp.isspmatrix_csr(X):
        X = X.tocsr()

    rng = np.random.default_rng(seed)
    shard_rows = []
    shard_folds = []
    for ct in cell_types:
        idx = np.flatnonzero(labels == ct)
        if len(idx) < 2:
            continue
        perm = rng.permutation(idx)
        n_shards = min(10, max(2, len(idx) // 80))
        for k, chunk in enumerate(np.array_split(perm, n_shards)):
            if len(chunk) == 0:
                continue
            sub = X[chunk]
            vec = np.asarray(sub.mean(axis=0)).ravel() if is_sparse else np.asarray(sub, dtype=np.float64).mean(axis=0)
            shard_rows.append(vec.astype(np.float64))
            shard_folds.append(k % 2)

    if len(shard_rows) < 6:
        return unchanged(f"only {len(shard_rows)} metacell shards; need at least 6")

    M = np.vstack(shard_rows)
    folds = np.asarray(shard_folds)
    n_genes = M.shape[1]
    target_set = set(target_idx)
    g_std = M.std(axis=0)
    g_mean = M.mean(axis=0)
    feat_idx = np.array(
        [j for j in range(n_genes) if j not in target_set and g_std[j] > 1e-6],
        dtype=np.int64,
    )
    if len(feat_idx) < 20:
        return unchanged(
            f"only {len(feat_idx)} variable background genes; need at least 20"
        )
    if len(feat_idx) > 4000:
        feat_idx = feat_idx[np.argsort(g_std[feat_idx])[-4000:]]

    mu_f = g_mean[feat_idx]
    sd_f = g_std[feat_idx]
    Z_sh = (M[:, feat_idx] - mu_f) / sd_f
    Z_ct = (gene_means[:, feat_idx] - mu_f) / sd_f

    k_svd = min(n_comp, min(Z_sh.shape) - 2)
    if k_svd < 2:
        return unchanged("fewer than 2 SVD components could be fit")
    _, s, vt = svds(Z_sh, k=k_svd)
    vt = vt[np.argsort(s)[::-1]]
    P_sh = Z_sh @ vt.T
    P_ct = Z_ct @ vt.T

    p_sd = np.maximum(P_sh.std(axis=0), 1e-8)
    P_sh /= p_sd
    P_ct /= p_sd

    Y_sh_sq = np.sqrt(np.maximum(M[:, target_idx], 0.0))

    def _fit_pred(P_tr: np.ndarray, Y_tr: np.ndarray, P_te: np.ndarray) -> np.ndarray:
        mu_y = Y_tr.mean(axis=0, keepdims=True)
        G = P_tr.T @ P_tr + ridge * np.eye(P_tr.shape[1])
        W = np.linalg.solve(G, P_tr.T @ (Y_tr - mu_y))
        return mu_y + P_te @ W

    oof_sq = np.zeros_like(Y_sh_sq)
    for f in (0, 1):
        tr = folds != f
        te = folds == f
        if tr.any() and te.any():
            oof_sq[te] = _fit_pred(P_sh[tr], Y_sh_sq[tr], P_sh[te])

    ss_res = ((Y_sh_sq - oof_sq) ** 2).sum(axis=0)
    ss_tot = ((Y_sh_sq - Y_sh_sq.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    cv_r2 = np.where(
        ss_tot > 1e-12,
        np.clip(1.0 - ss_res / np.where(ss_tot > 1e-12, ss_tot, 1.0), 0.0, 1.0),
        0.0,
    )

    pred_sq = np.maximum(_fit_pred(P_sh, Y_sh_sq, P_ct), 0.0)
    obs_sq = np.sqrt(np.maximum(gene_means[:, target_idx], 0.0))
    w = blend * cv_r2[None, :]
    denoised_sq = (1.0 - w) * obs_sq + w * pred_sq

    out = gene_means.copy()
    out[:, target_idx] = denoised_sq**2
    return out

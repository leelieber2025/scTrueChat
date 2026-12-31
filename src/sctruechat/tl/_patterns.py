from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd


def _nmf(
    V: np.ndarray,
    n_components: int,
    *,
    max_iter: int = 300,
    tol: float = 1e-5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight multiplicative-update NMF (Lee & Seung) with zero external dependencies."""
    rng = np.random.default_rng(seed)
    n_rows, n_cols = V.shape
    k = min(n_components, n_rows, n_cols)
    scale = float(np.sqrt(max(V.mean(), 1e-8) / max(k, 1)))
    W = np.maximum(rng.random((n_rows, k)) * scale, 1e-8)
    H = np.maximum(rng.random((k, n_cols)) * scale, 1e-8)

    eps = 1e-12
    prev_err = np.inf
    for it in range(max_iter):
        # Update H
        H *= (W.T @ V) / np.maximum(W.T @ W @ H, eps)
        # Update W
        W *= (V @ H.T) / np.maximum(W @ H @ H.T, eps)
        if (it + 1) % 20 == 0:
            err = float(np.linalg.norm(V - W @ H, ord="fro"))
            if abs(prev_err - err) / max(prev_err, 1e-12) < tol:
                break
            prev_err = err
    return W, H


def identify_patterns(
    data: pd.DataFrame | ad.AnnData,
    *,
    pattern: str = "outgoing",
    n_patterns: int = 3,
    top_pathways: int | None = None,
    seed: int = 42,
    key: str = "sctruechat",
) -> dict[str, pd.DataFrame]:
    """Identify coordinated communication patterns via NMF (CellChat ``identifyCommunicationPatterns``).

    Factorizes the ``cell_type x pathway`` signaling role matrix into ``n_patterns``
    latent modules, returning normalized contribution weights for both cell types
    and signaling pathways.

    Parameters
    ----------
    data
        ``signaling_roles`` DataFrame or ``AnnData`` after :func:`communicate`.
    pattern
        ``"outgoing"`` (Sender patterns) or ``"incoming"`` (Receiver patterns).
    n_patterns
        Number of latent communication patterns ``K`` (default ``3``).
    top_pathways
        Optional cap on the number of top pathways included in NMF.
    seed
        Random seed for NMF initialization.
    key
        Key in ``adata.uns`` when an ``AnnData`` object is passed.

    Returns
    -------
    dict[str, pd.DataFrame]
        - ``"cell_patterns"``: ``(cell_type, pattern, contribution)`` normalized per cell type.
        - ``"pathway_patterns"``: ``(pathway_name, pattern, contribution)`` normalized per pathway.
    """
    if pattern not in {"outgoing", "incoming"}:
        raise ValueError(f"Unknown pattern {pattern!r}. Choose 'outgoing' or 'incoming'.")
    if n_patterns < 2:
        raise ValueError(f"n_patterns must be >= 2, got {n_patterns}.")

    adata_ref: ad.AnnData | None = None
    if isinstance(data, ad.AnnData):
        adata_ref = data
        roles_df = adata_ref.uns[key]["signaling_roles"].copy()
    else:
        roles_df = data.copy()

    if roles_df.empty:
        raise ValueError("signaling_roles table is empty.")

    role_col = "sender" if pattern == "outgoing" else "receiver"
    mat = roles_df.pivot_table(
        index="cell_type", columns="pathway_name", values=role_col, fill_value=0.0
    )
    # Keep pathways with positive total strength
    pw_sums = mat.sum(axis=0)
    mat = mat.loc[:, pw_sums > 0]
    if top_pathways is not None and mat.shape[1] > top_pathways:
        keep_pws = pw_sums.nlargest(top_pathways).index.tolist()
        mat = mat[keep_pws]

    if mat.shape[0] < 2 or mat.shape[1] < 2:
        raise ValueError("Need at least 2 cell types and 2 active pathways for pattern NMF.")

    # Scale each pathway to max=1 so every pathway contributes equally to pattern discovery
    col_max = np.maximum(mat.to_numpy(dtype=np.float64).max(axis=0, keepdims=True), 1e-12)
    V = mat.to_numpy(dtype=np.float64) / col_max

    W, H = _nmf(V, n_components=n_patterns, seed=seed)
    k = W.shape[1]
    pat_names = [f"Pattern {i + 1}" for i in range(k)]

    # Normalize W per cell type (rows sum to 1) and H per pathway (cols sum to 1)
    W_norm = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
    H_norm = H / np.maximum(H.sum(axis=0, keepdims=True), 1e-12)

    cell_df = (
        pd.DataFrame(W_norm, index=mat.index, columns=pat_names)
        .reset_index()
        .melt(id_vars="cell_type", var_name="pattern", value_name="contribution")
    )
    pw_df = (
        pd.DataFrame(H_norm.T, index=mat.columns, columns=pat_names)
        .reset_index()
        .melt(id_vars="pathway_name", var_name="pattern", value_name="contribution")
    )

    res = {"cell_patterns": cell_df, "pathway_patterns": pw_df, "pattern_type": pattern}
    if adata_ref is not None:
        adata_ref.uns[key][f"patterns_{pattern}"] = res
    return res

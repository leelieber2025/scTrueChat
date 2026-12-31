from __future__ import annotations

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd


def _noisy_or(values: np.ndarray) -> float:
    clipped = np.clip(values, 0.0, 1.0)
    return float(1.0 - np.prod(1.0 - clipped))


def lr_score(lr_df: pd.DataFrame) -> str:
    """Default score of an L-R table: distance-weighted if it was computed with coordinates."""
    return "spatial_score" if "spatial_score" in lr_df else "natmi_spec"


def aggregate_pathways(
    lr_res: pd.DataFrame | ad.AnnData,
    *,
    method: str = "noisy_or",
    score_col: str | None = None,
    key: str = "sctruechat",
) -> pd.DataFrame:
    """Aggregate LR-level communication scores to signaling pathways.

    Integrates CellChat's pathway-level communication abstraction
    (``computeCommunProbPathway``):

    - ``"noisy_or"`` (default): :math:`1 - \\prod_i (1 - s_i)`, bounded in
      ``[0, 1]``; approaches 1 for pathways with many LR pairs.
    - ``"cellchat_sum"`` / ``"sum"``: native CellChat additive pooling.
    - ``"max"`` / ``"mean"``: strongest or average LR per pathway.

    Parameters
    ----------
    lr_res
        Output DataFrame from :func:`sctruechat.tl.communicate`, or an
        ``AnnData`` object containing ``adata.uns[key]["lr_res"]``.
    method
        Aggregation operator: ``"noisy_or"`` (default), ``"cellchat_sum"``,
        ``"sum"``, ``"max"``, or ``"mean"``.
    score_col
        Score column to aggregate. Defaults to ``"spatial_score"`` for spatial results
        and ``"natmi_spec"`` otherwise.
    key
        Key in ``adata.uns`` when an ``AnnData`` object is passed.

    Returns
    -------
    pd.DataFrame
        Pathway-level ``(source, target, pathway_name)`` communication table.
    """
    adata_ref: ad.AnnData | None = None
    if isinstance(lr_res, ad.AnnData):
        adata_ref = lr_res
        lr_df = adata_ref.uns[key]["lr_res"]
    else:
        lr_df = lr_res
    score_col = score_col or lr_score(lr_df)

    if lr_df.empty:
        out = pd.DataFrame(
            columns=[
                "source", "target", "pathway_name", "pathway_score",
                "natmi_spec", "scseq_cdf", "n_interactions",
            ]
        )
        if adata_ref is not None:
            adata_ref.uns[key]["pathway_res"] = out
        return out

    valid_methods = {"noisy_or", "cellchat_sum", "sum", "max", "mean"}
    if method not in valid_methods:
        raise ValueError(f"Unknown method {method!r}. Choose from {sorted(valid_methods)}.")

    keys = ["source", "target", "pathway_name"]
    if method == "noisy_or":
        tmp = lr_df[keys].copy()
        tmp["_s"] = 1.0 - np.clip(lr_df[score_col].to_numpy(dtype=np.float64), 0.0, 1.0)
        tmp["_n"] = 1.0 - np.clip(lr_df["natmi_spec"].to_numpy(dtype=np.float64), 0.0, 1.0)
        tmp["_c"] = 1.0 - np.clip(lr_df["scseq_cdf"].to_numpy(dtype=np.float64), 0.0, 1.0)
        agg = tmp.groupby(keys, observed=True, as_index=False).agg(
            pathway_score=("_s", "prod"),
            natmi_spec=("_n", "prod"),
            scseq_cdf=("_c", "prod"),
            n_interactions=("_s", "size"),
        )
        agg["pathway_score"] = 1.0 - agg["pathway_score"]
        agg["natmi_spec"] = 1.0 - agg["natmi_spec"]
        agg["scseq_cdf"] = 1.0 - agg["scseq_cdf"]
    else:
        op = "sum" if method in {"cellchat_sum", "sum"} else method
        agg = lr_df.groupby(keys, observed=True, as_index=False).agg(
            pathway_score=(score_col, op),
            natmi_spec=("natmi_spec", op),
            scseq_cdf=("scseq_cdf", op),
            n_interactions=(score_col, "size"),
        )

    out = agg.sort_values("pathway_score", ascending=False).reset_index(drop=True)
    if adata_ref is not None:
        adata_ref.uns[key]["pathway_res"] = out
    return out


def aggregate_donor_values(values: np.ndarray, method: str) -> np.ndarray:
    """Aggregate a ``(n_lr, n_donors)`` matrix into a ``(n_donors,)`` pathway vector.

    Preserves ``NaN`` for donors where all LR entries are ``NaN``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    valid = np.isfinite(arr)
    missing = ~valid.any(axis=0)
    if method in {"sum", "cellchat_sum"}:
        res = np.nansum(arr, axis=0)
    elif method == "mean":
        res = np.divide(np.nansum(arr, axis=0), np.maximum(valid.sum(axis=0), 1))
    elif method == "max":
        res = np.max(np.where(valid, arr, -np.inf), axis=0)
    elif method == "noisy_or":
        res = 1.0 - np.prod(1.0 - np.where(valid, np.clip(arr, 0.0, 1.0), 0.0), axis=0)
    else:
        raise ValueError(f"Unknown pathway aggregation method {method!r}.")
    return np.where(missing, np.nan, res)


def signaling_roles(
    pw_res: pd.DataFrame | ad.AnnData,
    *,
    score_col: str = "pathway_score",
    key: str = "sctruechat",
) -> pd.DataFrame:
    """Compute CellChat-style network centrality roles per pathway and cell type.

    Mirrors CellChat's ``netAnalysis_computeCentrality`` using weighted directed
    graphs (via ``networkx``):

    - **sender**: weighted out-degree (total outgoing signaling strength).
    - **receiver**: weighted in-degree (total incoming signaling strength).
    - **mediator**: weighted betweenness centrality (using ``1 / weight`` as
      shortest-path distance).
    - **influencer**: total weighted degree (``sender + receiver``).

    Each role is also provided in ``[0, 1]`` min-max normalized form per pathway
    (``*_norm``) for direct heatmap visualization.
    """
    adata_ref: ad.AnnData | None = None
    if isinstance(pw_res, ad.AnnData):
        adata_ref = pw_res
        pw_df = adata_ref.uns[key]["pathway_res"]
    else:
        pw_df = pw_res

    cols = [
        "pathway_name", "cell_type",
        "sender", "receiver", "mediator", "influencer",
        "sender_norm", "receiver_norm", "mediator_norm", "influencer_norm",
    ]
    if pw_df.empty:
        out = pd.DataFrame(columns=cols)
        if adata_ref is not None:
            adata_ref.uns[key]["signaling_roles"] = out
        return out

    all_nodes = sorted(set(pw_df["source"].astype(str)) | set(pw_df["target"].astype(str)))
    records = []

    for pw, grp in pw_df.groupby("pathway_name", observed=True):
        G = nx.DiGraph()
        G.add_nodes_from(all_nodes)
        for row in grp.itertuples(index=False):
            w = float(getattr(row, score_col))
            if w > 0:
                G.add_edge(str(row.source), str(row.target), weight=w, dist=1.0 / (w + 1e-12))

        sender_d = dict(G.out_degree(weight="weight"))
        receiver_d = dict(G.in_degree(weight="weight"))
        mediator_d = nx.betweenness_centrality(G, weight="dist", normalized=True)

        pw_rows = []
        for node in all_nodes:
            s_val = float(sender_d.get(node, 0.0))
            r_val = float(receiver_d.get(node, 0.0))
            m_val = float(mediator_d.get(node, 0.0))
            i_val = s_val + r_val
            pw_rows.append(
                {
                    "pathway_name": pw,
                    "cell_type": node,
                    "sender": s_val,
                    "receiver": r_val,
                    "mediator": m_val,
                    "influencer": i_val,
                }
            )
        pw_tbl = pd.DataFrame(pw_rows)
        for col in ("sender", "receiver", "mediator", "influencer"):
            cmax = float(pw_tbl[col].max())
            pw_tbl[f"{col}_norm"] = pw_tbl[col] / cmax if cmax > 0 else 0.0
        records.append(pw_tbl)

    out = pd.concat(records, ignore_index=True)
    if adata_ref is not None:
        adata_ref.uns[key]["signaling_roles"] = out
    return out

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from ..db import load_relay_prior


def _noisy_or(values: np.ndarray) -> float:
    clipped = np.clip(values, 0.0, 1.0)
    return float(1.0 - np.prod(1.0 - clipped))


def infer_cascades(
    data: pd.DataFrame | ad.AnnData,
    *,
    diff_lr: pd.DataFrame | None = None,
    relay_prior: str | pd.DataFrame | None = "human",
    score_col: str = "ortho_score",
    alpha: float = 0.20,
    min_hop_score: float = 0.25,
    lfc_thresh: float = 0.5,
    exclude_autocrine_relay: bool = False,
    key: str = "sctruechat",
) -> dict[str, pd.DataFrame]:
    """Infer 2-hop paracrine signaling cascades (``S --L1--> Y --L2--> X``).

    Explicitly decomposes communication into **direct (1-hop)** and **indirect
    paracrine (2-hop)** contributions so secondary cascades (which account for
    >50% of *in vivo* cytokine responses) are surfaced without hiding 1-hop
    scores in an opaque black box.

    Supports two clean, non-overlapping modes:

    - **Mode A (Data-driven, when ``diff_lr`` is provided)**: zero external
      prior. Uses secondary ligands ``L2`` that are empirically upregulated in
      intermediate cell type ``Y`` (``log2fc_mean >= lfc_thresh`` and
      ``delta_cdf > 0`` in ``diff_lr`` from :func:`compare_conditions`) to
      bridge Hop 1 (``S --L1--> Y``) and Hop 2 (``Y --L2--> X``).
    - **Mode B (Perturbation-calibrated relay prior, single-condition)**:
      uses ``relay_prior`` (default ``"human"`` from Parse 10M, or ``"mouse"``,
      or a custom DataFrame with ``primary_ligand``, ``relay_ligand``,
      ``weight``) intersected with ligands and receptors actively expressed in
      the user's dataset.

    Parameters
    ----------
    data
        LR communication table from :func:`communicate`, or an ``AnnData``
        object containing ``adata.uns[key]["lr_res"]``.
    diff_lr
        Optional LR differential table (``compare_conditions(...)["lr"]``).
        When provided, activates **Mode A (data-driven)**.
    relay_prior
        Used in **Mode B** when ``diff_lr is None``: ``"human"``, ``"mouse"``,
        or a custom DataFrame with ``primary_ligand``, ``relay_ligand``,
        ``weight``.
    score_col
        Score column in ``lr_res`` used for Hop 1 and Hop 2 (default ``"ortho_score"``).
    alpha
        Weight of 2-hop indirect score when computing ``total_score``
        (default ``0.20``, calibrated by zero-shot Human -> Mouse *in vivo*
        validation).
    min_hop_score
        Minimum score threshold for Hop 1 and Hop 2 edges to enter 2-hop paths.
    lfc_thresh
        Minimum ``log2fc_mean`` for an upregulated relay ligand in Mode A.
    exclude_autocrine_relay
        If ``True``, excludes paths where ``source == mediator`` or
        ``mediator == target``.
    key
        Key in ``adata.uns`` when an ``AnnData`` object is passed.

    Returns
    -------
    dict[str, pd.DataFrame]
        - ``"paths"``: detailed 2-hop cascades ``(source, primary_ligand,
          primary_pathway, mediator, relay_ligand, relay_pathway, target,
          hop1_score, relay_weight, hop2_score, cascade_score)``.
        - ``"summary"``: ``(source, primary_pathway, target)`` table with
          ``direct_score``, ``indirect_score``, ``total_score``,
          ``indirect_fraction``, ``n_paths``, and ``top_mediator``.
    """
    adata_ref: ad.AnnData | None = None
    if isinstance(data, ad.AnnData):
        adata_ref = data
        lr_df = adata_ref.uns[key]["lr_res"].copy()
    else:
        lr_df = data.copy()

    empty_paths = pd.DataFrame(
        columns=[
            "source", "primary_ligand", "primary_pathway", "mediator",
            "relay_ligand", "relay_pathway", "target",
            "hop1_score", "relay_weight", "hop2_score", "cascade_score",
        ]
    )
    empty_summary = pd.DataFrame(
        columns=[
            "source", "primary_pathway", "target",
            "direct_score", "indirect_score", "total_score",
            "indirect_fraction", "n_paths", "top_mediator",
        ]
    )
    if lr_df.empty:
        return {"paths": empty_paths, "summary": empty_summary}

    # Collapse LR table to (source, target, ligand, pathway_name) using max over cognate receptors
    hop_df = (
        lr_df.groupby(["source", "target", "ligand", "pathway_name"], observed=True, as_index=False)[
            score_col
        ]
        .max()
        .rename(columns={score_col: "score"})
    )
    active = hop_df[hop_df["score"] >= min_hop_score].copy()
    if active.empty:
        return {"paths": empty_paths, "summary": empty_summary}

    if diff_lr is not None:
        # Mode A: Data-driven — secondary ligands L2 purely upregulated in mediator Y
        # Uses ligand-only log2fc_ligand (when available) so receptor changes are not conflated.
        lfc_col = "log2fc_ligand" if "log2fc_ligand" in diff_lr.columns else "log2fc_mean"
        up_l2 = diff_lr[(diff_lr[lfc_col] >= lfc_thresh) & (diff_lr["delta_cdf"] > 0.0)]
        if up_l2.empty:
            paths = empty_paths
        else:
            l2_relay = (
                up_l2.groupby(["source", "ligand"], observed=True, as_index=False)[lfc_col]
                .max()
                .rename(columns={"source": "mediator", "ligand": "relay_ligand", lfc_col: "lfc"})
            )
            l2_relay["relay_weight"] = np.clip(l2_relay["lfc"] / 3.0, 0.2, 1.0)

            h1 = active.rename(
                columns={
                    "target": "mediator",
                    "ligand": "primary_ligand",
                    "pathway_name": "primary_pathway",
                    "score": "hop1_score",
                }
            )
            h2 = active.rename(
                columns={
                    "source": "mediator",
                    "ligand": "relay_ligand",
                    "pathway_name": "relay_pathway",
                    "score": "hop2_score",
                }
            )
            m1 = h1.merge(l2_relay[["mediator", "relay_ligand", "relay_weight"]], on="mediator")
            paths = m1.merge(h2, on=["mediator", "relay_ligand"])
            paths = paths[paths["primary_ligand"] != paths["relay_ligand"]]
    else:
        # Mode B: Perturbation-calibrated relay prior
        if isinstance(relay_prior, pd.DataFrame):
            prior_df = relay_prior.copy()
        elif isinstance(relay_prior, str):
            prior_df = load_relay_prior(relay_prior)
        else:
            raise ValueError("Provide either `diff_lr` (Mode A) or `relay_prior` (Mode B).")

        if not {"primary_ligand", "relay_ligand"}.issubset(prior_df.columns):
            raise ValueError("relay_prior must contain 'primary_ligand' and 'relay_ligand' columns.")
        if "weight" not in prior_df.columns:
            prior_df["weight"] = 1.0

        h1 = active.rename(
            columns={
                "target": "mediator",
                "ligand": "primary_ligand",
                "pathway_name": "primary_pathway",
                "score": "hop1_score",
            }
        )
        h2 = active.rename(
            columns={
                "source": "mediator",
                "ligand": "relay_ligand",
                "pathway_name": "relay_pathway",
                "score": "hop2_score",
            }
        )
        m1 = h1.merge(
            prior_df[["primary_ligand", "relay_ligand", "weight"]].rename(
                columns={"weight": "relay_weight"}
            ),
            on="primary_ligand",
        )
        paths = m1.merge(h2, on=["mediator", "relay_ligand"])

    if not paths.empty:
        if exclude_autocrine_relay:
            paths = paths[(paths["source"] != paths["mediator"]) & (paths["mediator"] != paths["target"])]
        paths["cascade_score"] = (
            paths["hop1_score"].to_numpy(dtype=float)
            * paths["relay_weight"].to_numpy(dtype=float)
            * paths["hop2_score"].to_numpy(dtype=float)
        )
        paths = (
            paths[
                [
                    "source", "primary_ligand", "primary_pathway", "mediator",
                    "relay_ligand", "relay_pathway", "target",
                    "hop1_score", "relay_weight", "hop2_score", "cascade_score",
                ]
            ]
            .sort_values("cascade_score", ascending=False)
            .reset_index(drop=True)
        )

    # Direct (1-hop) pathway summary
    direct_df = (
        hop_df.groupby(["source", "pathway_name", "target"], observed=True)["score"]
        .apply(lambda s: _noisy_or(s.to_numpy(dtype=float)))
        .reset_index()
        .rename(columns={"pathway_name": "primary_pathway", "score": "direct_score"})
    )

    if paths.empty:
        summary = direct_df.copy()
        summary["indirect_score"] = 0.0
        summary["total_score"] = summary["direct_score"]
        summary["indirect_fraction"] = 0.0
        summary["n_paths"] = 0
        summary["top_mediator"] = ""
    else:
        ind_rows = []
        for (src, pw, tgt), grp in paths.groupby(
            ["source", "primary_pathway", "target"], observed=True
        ):
            top_r = grp.iloc[0]
            ind_rows.append(
                {
                    "source": src,
                    "primary_pathway": pw,
                    "target": tgt,
                    "indirect_score": _noisy_or(grp["cascade_score"].to_numpy(dtype=float)),
                    "n_paths": int(len(grp)),
                    "top_mediator": f"{top_r['mediator']} ({top_r['relay_ligand']})",
                }
            )
        ind_df = pd.DataFrame(ind_rows)
        summary = pd.merge(
            direct_df, ind_df, on=["source", "primary_pathway", "target"], how="outer"
        )
        summary["direct_score"] = summary["direct_score"].fillna(0.0)
        summary["indirect_score"] = summary["indirect_score"].fillna(0.0)
        summary["n_paths"] = summary["n_paths"].fillna(0).astype(int)
        summary["top_mediator"] = summary["top_mediator"].fillna("")
        has_ind = summary["n_paths"] > 0
        summary["total_score"] = np.where(
            has_ind,
            (1.0 - alpha) * summary["direct_score"] + alpha * summary["indirect_score"],
            summary["direct_score"],
        )
        denom = summary["direct_score"] + summary["indirect_score"]
        summary["indirect_fraction"] = np.where(denom > 0, summary["indirect_score"] / denom, 0.0)

    summary = summary.sort_values("total_score", ascending=False).reset_index(drop=True)

    result = {"paths": paths, "summary": summary}
    if adata_ref is not None:
        adata_ref.uns[key]["cascades"] = result
    return result

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from ..db import load_relay_prior
from ._pathway import lr_score


def _noisy_or(values: np.ndarray) -> float:
    clipped = np.clip(values, 0.0, 1.0)
    return float(1.0 - np.prod(1.0 - clipped))


def infer_cascades(
    data: pd.DataFrame | ad.AnnData,
    *,
    diff_lr: pd.DataFrame | None = None,
    relay_prior: str | pd.DataFrame | None = "auto",
    score_col: str | None = None,
    alpha: float = 0.20,
    min_hop_score: float | None = None,
    lfc_thresh: float = 0.5,
    include_condition_specific: bool = False,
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
      prior. Both steps must change in ``diff_lr`` from :func:`compare_conditions`: Hop 1
      (``S --L1--> Y``) is stronger in condition B (``delta_spec > 0``) and ``Y`` upregulates
      the secondary ligand ``L2`` of Hop 2 (``log2fc_ligand >= lfc_thresh``). This is a joint
      change, not evidence that ``L1`` induces ``L2``.
    - **Mode B (Perturbation-calibrated relay prior, single-condition)**:
      uses ``relay_prior`` (``"auto"`` infers ``"human"`` or ``"mouse"`` from
      ``adata.uns[key]["params"]["species"]`` or ligand gene casing; or pass
      ``"human"``, ``"mouse"``, or a custom DataFrame with ``primary_ligand``,
      ``relay_ligand``, ``weight``) intersected with ligands and receptors
      actively expressed in the user's dataset.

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
        Score column in ``lr_res`` used for Hop 1 and Hop 2. Defaults to
        ``"spatial_score"`` for spatial results and ``"natmi_spec"`` otherwise.
    alpha
        Weight of 2-hop indirect score when computing ``total_score``
        (default ``0.20``).
    min_hop_score
        Minimum score threshold for Hop 1 and Hop 2 edges to enter 2-hop paths.
        When ``None`` (default), automatically scales as ``1 / n_cell_types**2``
        for ``natmi_spec`` / ``spatial_score`` (matching the uniform specificity
        expectation) or ``0.25`` for ``ortho_score``.
    lfc_thresh
        Minimum ``log2fc_ligand`` for an upregulated relay ligand in Mode A.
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
    score_col = score_col or lr_score(lr_df)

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
        result = {"paths": empty_paths, "summary": empty_summary}
        if adata_ref is not None:
            adata_ref.uns[key]["cascades"] = result
        return result

    # Collapse LR table to (source, target, ligand, pathway_name) using max over cognate receptors
    hop_df = (
        lr_df.groupby(["source", "target", "ligand", "pathway_name"], observed=True, as_index=False)[
            score_col
        ]
        .max()
        .rename(columns={score_col: "score"})
    )
    if min_hop_score is None:
        n_ct = max(len(set(lr_df["source"]) | set(lr_df["target"])), 1)
        eff_min_hop = (1.0 / float(n_ct * n_ct)) if score_col in {"natmi_spec", "spatial_score"} else 0.25
    else:
        eff_min_hop = float(min_hop_score)
    active = hop_df[hop_df["score"] >= eff_min_hop].copy()

    if active.empty:
        paths = empty_paths
    elif diff_lr is not None:
        # Mode A: ligand change only for L2, excluding condition-specific composition artifacts by default
        diff_use = diff_lr
        if not include_condition_specific and "composition" in diff_lr.columns:
            diff_use = diff_lr[diff_lr["composition"] == "shared"]
        up_l2 = diff_use[diff_use["log2fc_ligand"] >= lfc_thresh]
        up_hop1 = diff_use.loc[diff_use["delta_spec"] > 0, ["source", "target", "ligand"]]
        if up_l2.empty or up_hop1.empty:
            paths = empty_paths
        else:
            l2_relay = (
                up_l2.groupby(["source", "ligand"], observed=True, as_index=False)["log2fc_ligand"]
                .max()
                .rename(columns={"source": "mediator", "ligand": "relay_ligand"})
            )
            l2_relay["relay_weight"] = np.clip(l2_relay["log2fc_ligand"] / 3.0, 0.2, 1.0)

            h1 = active.merge(up_hop1.drop_duplicates(), on=["source", "target", "ligand"]).rename(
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
            sp_name = relay_prior
            if sp_name == "auto":
                sp_hint = (
                    adata_ref.uns.get(key, {}).get("params", {}).get("species")
                    if adata_ref is not None
                    else None
                )
                if sp_hint in {"human", "mouse"}:
                    sp_name = sp_hint
                else:
                    ligs = lr_df["ligand"].dropna().astype(str).tolist()
                    has_lower = sum(any(ch.islower() for ch in g) for g in ligs[:200])
                    sp_name = "mouse" if ligs and (has_lower / min(len(ligs), 200)) > 0.3 else "human"
            prior_df = load_relay_prior(sp_name)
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
        d_clip = np.clip(summary["direct_score"].to_numpy(dtype=float), 0.0, 1.0)
        i_clip = np.clip(summary["indirect_score"].to_numpy(dtype=float), 0.0, 1.0)
        summary["total_score"] = 1.0 - (1.0 - d_clip) * (1.0 - alpha * i_clip)
        denom = summary["direct_score"] + summary["indirect_score"]
        summary["indirect_fraction"] = np.where(denom > 0, summary["indirect_score"] / denom, 0.0)

    summary = summary.sort_values("total_score", ascending=False).reset_index(drop=True)

    result = {"paths": paths, "summary": summary}
    if adata_ref is not None:
        adata_ref.uns[key]["cascades"] = result
    return result

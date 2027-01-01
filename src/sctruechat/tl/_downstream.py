from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import false_discovery_control, ttest_ind, ttest_rel

from ..db import load_nichenet_prior, load_resource
from ._expression import resolve_expression_matrix

# Curated mapping from PROGENy (14 pathways) to CellChatDB pathway_name(s)
PROGENY_TO_PATHWAYS: dict[str, tuple[str, ...]] = {
    "EGFR": ("EGF", "NRG"),
    "Estrogen": ("Estradiol",),
    "Hypoxia": ("VEGF", "ANGPT", "ANGPTL"),
    "JAK-STAT": ("IFN-I", "IFN-II", "IFN-III", "IL2", "IL4", "IL6", "IL10", "IL12", "IL35", "CSF", "CSF3", "EPO", "GH", "PRL", "LEP", "LIFR", "OSM"),
    "MAPK": ("FGF", "EGF", "PDGF", "VEGF", "IGF", "NGF", "NT", "KIT", "FLT3", "CSF"),
    "NFkB": ("TNF", "IL1", "IL17", "IL36", "CD40", "LT", "LIGHT", "BAFF", "APRIL", "RANKL", "TWEAK", "EDA", "OX40", "CD30", "CD137", "GITRL"),
    "PI3K": ("IGF", "INSULIN", "EGF", "FGF", "PDGF", "VEGF", "CSF", "KIT", "FLT3", "HGF"),
    "TGFb": ("TGFb", "ACTIVIN", "BMP", "GDF", "NODAL"),
    "TNFa": ("TNF", "LT", "LIGHT", "TWEAK", "TRAIL", "FASLG"),
    "Trail": ("TRAIL", "FASLG", "TNF"),
    "VEGF": ("VEGF",),
    "WNT": ("WNT", "ncWNT"),
    "Androgen": ("Testosterone", "Androstenedione", "Androsterone"),
    "p53": ("FASLG", "TRAIL"),
}

# Curated mapping from CytoSig cytokine names to CellChatDB pathway_name(s)
CYTOSIG_TO_PATHWAYS: dict[str, tuple[str, ...]] = {
    "IFNG": ("IFN-II",),
    "IFNA": ("IFN-I",),
    "IFNB": ("IFN-I",),
    "IFNL": ("IFN-III",),
    "IFNL3": ("IFN-III",),
    "TNFA": ("TNF",),
    "IL1A": ("IL1",),
    "IL1B": ("IL1",),
    "IL2": ("IL2",),
    "IL4": ("IL4",),
    "IL6": ("IL6",),
    "IL10": ("IL10",),
    "IL12": ("IL12",),
    "IL13": ("IL4",),
    "IL15": ("IL2",),
    "IL17A": ("IL17",),
    "IL21": ("IL2",),
    "IL22": ("IL10",),
    "IL27": ("IL12",),
    "IL36": ("IL36",),
    "TGFB1": ("TGFb",),
    "TGFB3": ("TGFb",),
    "BMP2": ("BMP",),
    "BMP4": ("BMP",),
    "BMP6": ("BMP",),
    "GDF11": ("GDF",),
    "ACTIVIN_A": ("ACTIVIN",),
    "CD40L": ("CD40",),
    "TRAIL": ("TRAIL",),
    "TWEAK": ("TWEAK",),
    "LTA": ("LT",),
    "GMCSF": ("CSF",),
    "MCSF": ("CSF",),
    "GCSF": ("CSF3",),
    "EGF": ("EGF",),
    "FGF2": ("FGF",),
    "HGF": ("HGF",),
    "IGF1": ("IGF",),
    "PDGFB": ("PDGF",),
    "VEGFA": ("VEGF",),
    "WNT3A": ("WNT",),
    "OSM": ("OSM",),
    "LIF": ("LIFR",),
    "CXCL12": ("CXCL",),
    "BDNF": ("NT",),
}


def _load_downstream_net(downstream: str | pd.DataFrame, species: str = "human") -> tuple[pd.DataFrame, dict[str, tuple[str, ...]]]:
    """Load a regulator -> target_gene network via decoupler or accept a custom DataFrame."""
    if isinstance(downstream, pd.DataFrame):
        if not {"source", "target", "weight"}.issubset(downstream.columns):
            raise ValueError("Custom downstream DataFrame must have 'source', 'target', and 'weight' columns.")
        return downstream[["source", "target", "weight"]].copy(), {}

    try:
        import decoupler as dc
    except ImportError as exc:
        raise ImportError(
            "Install 'decoupler>=2.0' (e.g. `pip install 'sctruechat[downstream]'`) to run "
            "differential downstream activity analysis."
        ) from exc

    name = str(downstream).lower()
    if name == "nichenet":
        net = load_nichenet_prior(species=species)
        res = load_resource(f"sctruechat_{species}")
        reg_to_pws: dict[str, set[str]] = {}
        for row in res.itertuples(index=False):
            for g in row.ligand_subunits:
                reg_to_pws.setdefault(g, set()).add(row.pathway_name)
        return net, {k: tuple(sorted(v)) for k, v in reg_to_pws.items()}
    if name == "progeny":
        net = dc.op.progeny(organism=species, top=500)
        return net[["source", "target", "weight"]].copy(), PROGENY_TO_PATHWAYS
    if name == "cytosig":
        net = dc.op.resource("CytoSig", organism=species)
        col_map = {}
        if "source" not in net.columns:
            for cand in ("cytokine_genesymbol", "cytokine"):
                if cand in net.columns:
                    col_map[cand] = "source"
                    break
        if "target" not in net.columns:
            for cand in ("genesymbol", "target_genesymbol"):
                if cand in net.columns:
                    col_map[cand] = "target"
                    break
        if "weight" not in net.columns and "score" in net.columns:
            col_map["score"] = "weight"
        net = net.rename(columns=col_map)
        if "weight" not in net.columns:
            net["weight"] = 1.0
        return net[["source", "target", "weight"]].copy(), CYTOSIG_TO_PATHWAYS
    raise ValueError(
        f"Unknown downstream resource {downstream!r}. "
        "Choose 'nichenet', 'progeny', 'cytosig', or pass a DataFrame."
    )


def compute_differential_downstream(
    adata: ad.AnnData,
    groupby: str,
    condition_key: str,
    condition_a: str,
    condition_b: str,
    downstream: str | pd.DataFrame = "progeny",
    *,
    donor_key: str | None = None,
    paired: bool | str = "auto",
    layer: str | None = None,
    use_raw: bool = False,
    input: str = "auto",
    min_cells: int = 5,
    species: str = "human",
    tmin: int = 5,
) -> pd.DataFrame:
    """Estimate receiver-cell B-vs-A differential downstream signaling activity via ``decoupler``.

    Computes per-cell-type B-vs-A differential expression vectors (never using
    unstimulated baseline expression) and runs ``decoupler.mt.ulm`` to score
    downstream pathway/cytokine activation in each receiver cell type.

    Returns
    -------
    pd.DataFrame
        Tidy table with columns ``target``, ``regulator``, ``pathway_name``,
        ``downstream_score``, ``downstream_pvalue``, and ``downstream_fdr``.
    """
    try:
        import decoupler as dc
    except ImportError as exc:
        raise ImportError(
            "Install 'decoupler>=2.0' (e.g. `pip install 'sctruechat[downstream]'`) to run "
            "differential downstream activity analysis."
        ) from exc

    X, var_names, _ = resolve_expression_matrix(
        adata, layer=layer, use_raw=use_raw, input=input
    )
    X = sp.csr_matrix(X) if not sp.isspmatrix_csr(X) else X

    cond = adata.obs[condition_key].astype(str).to_numpy()
    gb_s = adata.obs[groupby]
    valid_gb = gb_s.notna().to_numpy()
    labels = np.where(valid_gb, gb_s.astype(str).to_numpy(), "")
    m_a = (cond == str(condition_a)) & valid_gb
    m_b = (cond == str(condition_b)) & valid_gb

    shared_cts = sorted(
        {
            ct
            for ct in np.unique(labels[valid_gb])
            if (m_a & (labels == ct)).sum() >= min_cells and (m_b & (labels == ct)).sum() >= min_cells
        }
    )
    if not shared_cts:
        return pd.DataFrame(
            columns=["target", "regulator", "pathway_name", "downstream_score", "downstream_pvalue", "downstream_fdr"]
        )

    net, reg_to_pws = _load_downstream_net(downstream, species=species)
    var_str = var_names.astype(str)

    # When donor replicates are available, score ULM per donor and test B vs A across donors
    tidy_parts = []
    if donor_key is not None and donor_key in adata.obs.columns:
        donors = adata.obs[donor_key].astype(str).to_numpy()
        valid_d = adata.obs[donor_key].notna().to_numpy()
        donor_rows, donor_meta = [], []
        for ct in shared_cts:
            for cond_tag, mask in (("a", m_a), ("b", m_b)):
                idx_ct = np.flatnonzero(mask & (labels == ct) & valid_d)
                for d in sorted(np.unique(donors[idx_ct])):
                    d_idx = idx_ct[donors[idx_ct] == d]
                    if len(d_idx) >= min_cells:
                        donor_rows.append(np.asarray(X[d_idx].mean(axis=0)).ravel())
                        donor_meta.append((ct, cond_tag, d))
        if donor_rows:
            d_mat = pd.DataFrame(np.vstack(donor_rows), columns=var_str)
            d_est, _ = dc.mt.ulm(data=d_mat, net=net, tmin=tmin)
            meta_df = pd.DataFrame(donor_meta, columns=["target", "cond", "donor"])
            for ct in shared_cts:
                sub_a = meta_df[(meta_df["target"] == ct) & (meta_df["cond"] == "a")]
                sub_b = meta_df[(meta_df["target"] == ct) & (meta_df["cond"] == "b")]
                shared_d = sorted(set(sub_a["donor"]) & set(sub_b["donor"]))
                use_paired = (paired is True) or (paired == "auto" and len(shared_d) >= 3)
                if use_paired:
                    if len(shared_d) < 3:
                        continue
                    ia = sub_a.set_index("donor").loc[shared_d].index
                    idx_a = [sub_a[sub_a["donor"] == d].index[0] for d in ia]
                    idx_b = [sub_b[sub_b["donor"] == d].index[0] for d in ia]
                    va = d_est.iloc[idx_a].to_numpy(dtype=float)
                    vb = d_est.iloc[idx_b].to_numpy(dtype=float)
                    diff_mean = (vb - va).mean(axis=0)
                    pvals = np.ones(va.shape[1])
                    for j in range(va.shape[1]):
                        if np.ptp(vb[:, j] - va[:, j]) > 1e-12:
                            pvals[j] = float(ttest_rel(vb[:, j], va[:, j]).pvalue)
                    tidy_parts.append(
                        pd.DataFrame(
                            {
                                "target": ct,
                                "regulator": d_est.columns,
                                "downstream_score": diff_mean,
                                "downstream_pvalue": np.nan_to_num(pvals, nan=1.0),
                            }
                        )
                    )
                elif not use_paired:
                    if paired == "auto" and 0 < len(shared_d) < 3:
                        sub_a = sub_a.loc[~sub_a["donor"].isin(shared_d)]
                        sub_b = sub_b.loc[~sub_b["donor"].isin(shared_d)]
                    if len(sub_a) >= 2 and len(sub_b) >= 2:
                        va = d_est.iloc[sub_a.index].to_numpy(dtype=float)
                        vb = d_est.iloc[sub_b.index].to_numpy(dtype=float)
                        diff_mean = vb.mean(axis=0) - va.mean(axis=0)
                        pvals = np.ones(va.shape[1])
                        for j in range(va.shape[1]):
                            if np.ptp(np.concatenate([va[:, j], vb[:, j]])) > 1e-12:
                                pvals[j] = float(
                                    ttest_ind(vb[:, j], va[:, j], equal_var=False).pvalue
                                )
                        tidy_parts.append(
                            pd.DataFrame(
                                {
                                    "target": ct,
                                    "regulator": d_est.columns,
                                    "downstream_score": diff_mean,
                                    "downstream_pvalue": np.nan_to_num(pvals, nan=1.0),
                                }
                            )
                        )

    if tidy_parts:
        tidy = pd.concat(tidy_parts, ignore_index=True)
    else:
        de_rows = [
            np.asarray(X[m_b & (labels == ct)].mean(axis=0)).ravel()
            - np.asarray(X[m_a & (labels == ct)].mean(axis=0)).ravel()
            for ct in shared_cts
        ]
        de_mat = pd.DataFrame(np.vstack(de_rows), index=shared_cts, columns=var_str)
        est, pval = dc.mt.ulm(data=de_mat, net=net, tmin=tmin)
        est_long = est.reset_index(names="target").melt(
            id_vars="target", var_name="regulator", value_name="downstream_score"
        )
        if donor_key is not None and paired is True:
            warnings.warn(
                "paired=True requested for downstream testing, but fewer than 3 paired donors "
                "were available; returning descriptive downstream_score with NaN p-values/FDR.",
                UserWarning,
                stacklevel=2,
            )
            tidy = est_long.assign(downstream_pvalue=np.nan)
        else:
            if donor_key is not None:
                warnings.warn(
                    "Too few donors per condition for donor-level downstream testing; "
                    "falling back to pseudobulk ULM (p-values treat genes as independent).",
                    UserWarning,
                    stacklevel=2,
                )
            pval_long = pval.reset_index(names="target").melt(
                id_vars="target", var_name="regulator", value_name="downstream_pvalue"
            )
            tidy = est_long.merge(pval_long, on=["target", "regulator"])
    tested_ds = tidy["downstream_pvalue"].notna()
    tidy["downstream_fdr"] = np.nan
    if tested_ds.any():
        tidy.loc[tested_ds, "downstream_pvalue"] = (
            tidy.loc[tested_ds, "downstream_pvalue"].clip(0.0, 1.0)
        )
        tidy.loc[tested_ds, "downstream_fdr"] = false_discovery_control(
            tidy.loc[tested_ds, "downstream_pvalue"].to_numpy(dtype=np.float64), method="bh"
        )

    # Expand regulator -> CellChatDB pathway_name mapping (falling back to regulator name itself)
    expanded = []
    for row in tidy.itertuples(index=False):
        pws = reg_to_pws.get(str(row.regulator), (str(row.regulator),))
        for pw in pws:
            expanded.append(
                {
                    "target": row.target,
                    "regulator": row.regulator,
                    "pathway_name": pw,
                    "downstream_score": float(row.downstream_score),
                    "downstream_pvalue": float(row.downstream_pvalue),
                    "downstream_fdr": float(row.downstream_fdr),
                }
            )
    out = pd.DataFrame(expanded)
    is_ligand_level = isinstance(downstream, str) and downstream.lower() == "nichenet"
    if is_ligand_level:
        out = (
            out.sort_values("downstream_score", key=np.abs, ascending=False)
            .drop_duplicates(subset=["target", "regulator", "pathway_name"])
            .reset_index(drop=True)
        )
    else:
        # If multiple regulators map to the same (target, pathway_name), keep the strongest |downstream_score|
        out = (
            out.sort_values("downstream_score", key=np.abs, ascending=False)
            .drop_duplicates(subset=["target", "pathway_name"])
            .reset_index(drop=True)
        )
    out.attrs["donor_tested"] = bool(tidy_parts)
    out.attrs["ligand_level"] = is_ligand_level
    return out

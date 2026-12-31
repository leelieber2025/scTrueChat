from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import false_discovery_control

# Curated mapping from PROGENy (14 pathways) to CellChatDB pathway_name(s)
PROGENY_TO_PATHWAYS: dict[str, tuple[str, ...]] = {
    "EGFR": ("EGF", "ERBB", "NRG"),
    "Estrogen": ("ESTROGEN",),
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
    "Androgen": ("ANDROGEN",),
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
    if name == "progeny":
        net = dc.op.progeny(organism=species, top=500)
        return net[["source", "target", "weight"]].copy(), PROGENY_TO_PATHWAYS
    if name == "cytosig":
        net = dc.op.resource("CytoSig")
        if "weight" not in net.columns:
            net["weight"] = 1.0
        return net[["source", "target", "weight"]].copy(), CYTOSIG_TO_PATHWAYS
    raise ValueError(
        f"Unknown downstream resource {downstream!r}. Choose 'progeny', 'cytosig', or pass a DataFrame."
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
    layer: str | None = None,
    use_raw: bool = False,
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

    if layer is not None:
        X, var_names = adata.layers[layer], adata.var_names
    elif use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True requested, but adata.raw is None.")
        X, var_names = adata.raw.X, adata.raw.var_names
    else:
        X, var_names = adata.X, adata.var_names
    X = sp.csr_matrix(X) if not sp.isspmatrix_csr(X) else X

    cond = adata.obs[condition_key].astype(str).to_numpy()
    labels = adata.obs[groupby].astype(str).to_numpy()
    m_a = cond == str(condition_a)
    m_b = cond == str(condition_b)

    shared_cts = sorted(
        {
            ct
            for ct in np.unique(labels)
            if (m_a & (labels == ct)).sum() >= min_cells and (m_b & (labels == ct)).sum() >= min_cells
        }
    )
    if not shared_cts:
        return pd.DataFrame(
            columns=["target", "regulator", "pathway_name", "downstream_score", "downstream_pvalue", "downstream_fdr"]
        )

    # Compute B - A differential expression per shared receiver cell type
    de_rows = []
    if donor_key is not None and donor_key in adata.obs.columns:
        donors = adata.obs[donor_key].astype(str).to_numpy()
        valid_d = adata.obs[donor_key].notna().to_numpy()
        for ct in shared_cts:
            idx_a = np.flatnonzero(m_a & (labels == ct) & valid_d)
            idx_b = np.flatnonzero(m_b & (labels == ct) & valid_d)
            da_means = [
                np.asarray(X[idx_a[donors[idx_a] == d]].mean(axis=0)).ravel()
                for d in np.unique(donors[idx_a])
                if (donors[idx_a] == d).sum() >= min_cells
            ]
            db_means = [
                np.asarray(X[idx_b[donors[idx_b] == d]].mean(axis=0)).ravel()
                for d in np.unique(donors[idx_b])
                if (donors[idx_b] == d).sum() >= min_cells
            ]
            if da_means and db_means:
                de_rows.append(np.mean(db_means, axis=0) - np.mean(da_means, axis=0))
            else:
                de_rows.append(
                    np.asarray(X[m_b & (labels == ct)].mean(axis=0)).ravel()
                    - np.asarray(X[m_a & (labels == ct)].mean(axis=0)).ravel()
                )
    else:
        for ct in shared_cts:
            de_rows.append(
                np.asarray(X[m_b & (labels == ct)].mean(axis=0)).ravel()
                - np.asarray(X[m_a & (labels == ct)].mean(axis=0)).ravel()
            )

    de_mat = pd.DataFrame(np.vstack(de_rows), index=shared_cts, columns=var_names.astype(str))
    net, reg_to_pws = _load_downstream_net(downstream, species=species)
    est, pval = dc.mt.ulm(data=de_mat, net=net, tmin=tmin)

    est_long = est.reset_index(names="target").melt(
        id_vars="target", var_name="regulator", value_name="downstream_score"
    )
    pval_long = pval.reset_index(names="target").melt(
        id_vars="target", var_name="regulator", value_name="downstream_pvalue"
    )
    tidy = est_long.merge(pval_long, on=["target", "regulator"])
    tidy["downstream_pvalue"] = tidy["downstream_pvalue"].fillna(1.0).clip(0.0, 1.0)
    tidy["downstream_fdr"] = false_discovery_control(
        tidy["downstream_pvalue"].to_numpy(dtype=np.float64), method="bh"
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
    # If multiple regulators map to the same (target, pathway_name), keep the strongest |downstream_score|
    out = (
        out.sort_values("downstream_score", key=np.abs, ascending=False)
        .drop_duplicates(subset=["target", "pathway_name"])
        .reset_index(drop=True)
    )
    return out

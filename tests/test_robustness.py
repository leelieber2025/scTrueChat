import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import sctruechat as stc


def test_cell_count_invariance():
    """scseq_cdf and ortho_score must NOT be biased by cell-type abundance (big vs small)."""
    rng = np.random.default_rng(123)
    n_genes = 600
    genes = ["TNF", "TNFRSF1A"] + [f"G_{i}" for i in range(n_genes - 2)]

    # Exact same expression distribution in Big (500 cells) and Small (10 cells)
    X_big = rng.exponential(0.2, size=(500, n_genes)).astype(np.float32)
    X_small = rng.exponential(0.2, size=(10, n_genes)).astype(np.float32)
    X_big[:, 0] = 2.0
    X_big[:, 1] = 2.0
    X_small[:, 0] = 2.0
    X_small[:, 1] = 2.0

    X = sp.csr_matrix(np.vstack([X_big, X_small]))
    obs = pd.DataFrame({"ct": ["Big"] * 500 + ["Small"] * 10})
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))

    res_df = pd.DataFrame({"ligand": ["TNF"], "receptor": ["TNFRSF1A"], "pathway_name": ["TNF"]})
    lr = stc.tl.communicate(adata, groupby="ct", resource=res_df, bg_mode="full", pathway_method=None)

    bb = lr[(lr["source"] == "Big") & (lr["target"] == "Big")].iloc[0]
    ss = lr[(lr["source"] == "Small") & (lr["target"] == "Small")].iloc[0]
    assert abs(bb["scseq_cdf"] - ss["scseq_cdf"]) < 0.05
    assert abs(bb["natmi_spec"] - ss["natmi_spec"]) < 1e-4


def test_compare_conditions_disjoint_cell_types(synthetic_adata):
    """Cell types present in only one condition must not trigger ZeroDivisionError."""
    adata = synthetic_adata.copy()
    # Remove all B_cell from ctrl so B_cell exists ONLY in stim
    keep = ~((adata.obs["condition"] == "ctrl") & (adata.obs["cell_type"] == "B_cell"))
    adata_disjoint = adata[keep].copy()

    diff = stc.tl.compare_conditions(
        adata_disjoint,
        groupby="cell_type",
        condition_key="condition",
        condition_a="ctrl",
        condition_b="stim",
        pooled_reference=True,
        resource="sctruechat_human",
    )
    assert not diff["lr"].empty
    assert "B_cell" in set(diff["lr"]["target"])


def test_sparse_explicit_zeros_not_counted():
    """Explicit stored 0.0 values in CSR matrices must not inflate expr_prop."""
    genes = ["TNF", "TNFRSF1A", "BG1", "BG2"]
    # Build CSR with explicit stored zeros in column 0 for group A
    rows = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    cols = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    vals = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]  # Only 1/5 nonzero in col 0!
    X_a = sp.csr_matrix((vals[:5], (rows[:5], cols[:5])), shape=(5, 4), dtype=np.float32)
    X_b = sp.csr_matrix((vals[5:], (np.arange(5), cols[5:])), shape=(5, 4), dtype=np.float32)
    X = sp.vstack([X_a, X_b], format="csr")
    assert X_a.getnnz(axis=0)[0] == 5  # explicit zeros stored in CSR

    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"ct": ["A"] * 5 + ["B"] * 5}),
        var=pd.DataFrame(index=genes),
    )
    res_df = pd.DataFrame({"ligand": ["TNF"], "receptor": ["TNFRSF1A"], "pathway_name": ["TNF"]})
    lr = stc.tl.communicate(adata, groupby="ct", resource=res_df, pathway_method=None)
    row = lr[(lr["source"] == "A") & (lr["target"] == "B")].iloc[0]
    assert np.isclose(row["ligand_prop"], 0.2)  # 1/5, NOT 5/5!


def test_permutation_pvalues_unbiased_with_cofactors_and_fdr():
    """On null data with cofactors active, permutation p-values should be unbiased (~0.5) and include FDR."""
    rng = np.random.default_rng(99)
    # Include TGFb interaction + TGFb agonist/antagonist cofactor genes
    genes = ["TGFB1", "TGFBR1", "TGFBR2", "LTBP1", "DCN", "BG1", "BG2", "BG3"]
    X = rng.exponential(1.0, size=(60, len(genes))).astype(np.float32)
    obs = pd.DataFrame({"ct": ["C1"] * 20 + ["C2"] * 20 + ["C3"] * 20})
    adata = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))

    lr = stc.tl.communicate(
        adata,
        groupby="ct",
        resource="sctruechat_human",
        use_cofactors=True,
        n_perms=50,
        seed=7,
        pathway_method=None,
    )
    assert not lr.empty
    assert {"pvalue", "fdr"}.issubset(lr.columns)
    assert (lr["fdr"] >= 0.0).all() and (lr["fdr"] <= 1.0).all()
    # Under null, mean p-value should be near 0.5 (not systematically shifted down)
    assert 0.30 < float(lr["pvalue"].mean()) < 0.75


def test_rank_scope_global_and_ligand_only_lfc(synthetic_adata):
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    lr_glob = stc.tl.communicate(
        ctrl, groupby="cell_type", resource="sctruechat_human", rank_scope="global", pathway_method=None
    )
    assert not lr_glob.empty
    assert (lr_glob["ortho_score"] > 0).all() and (lr_glob["ortho_score"] <= 1.0).all()

    diff = stc.tl.compare_conditions(
        synthetic_adata,
        groupby="cell_type",
        condition_key="condition",
        condition_a="ctrl",
        condition_b="stim",
        resource="sctruechat_human",
    )
    assert "log2fc_ligand" in diff["lr"].columns

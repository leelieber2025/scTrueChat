import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import sctruechat as stc
from sctruechat.tl._protein import load_protein_model, predict_protein_zscores, protein_factor


def test_bundled_human_protein_model_loads_and_mouse_is_graceful():
    model = load_protein_model("human")
    assert model is not None
    assert len(model["pca_genes"]) > 5000
    assert len(model["genes"]) >= 300
    for g in ("IFNGR1", "IL6ST", "TGFBR1", "TGFBR2", "CSF1R", "CD40", "FAS"):
        assert g in set(model["genes"])
    # Mouse model not bundled yet -> graceful None (auto-activates once protein_mouse.npz is added)
    assert load_protein_model("mouse") is None


def test_protein_auto_activates_on_whole_transcriptome_and_skips_panels():
    model = load_protein_model("human")
    assert model is not None
    pca_genes = model["pca_genes"].tolist()

    # 1. Targeted panel (<50% overlap) -> automatic no-op
    panel_genes = ["IFNG", "IFNGR1", "IFNGR2", "BG1", "BG2"]
    X_panel = np.ones((20, len(panel_genes)), dtype=np.float32)
    X_panel[10:, 1] = 3.0
    ad_panel = ad.AnnData(
        sp.csr_matrix(X_panel),
        obs=pd.DataFrame({"ct": ["A"] * 10 + ["B"] * 10}),
        var=pd.DataFrame(index=panel_genes),
    )
    lr_on = stc.tl.communicate(ad_panel, "ct", resource="sctruechat_human", use_protein=True, pathway_method=None)
    lr_off = stc.tl.communicate(ad_panel, "ct", resource="sctruechat_human", use_protein=False, key_added=None, pathway_method=None)
    assert ad_panel.uns["sctruechat"]["params"]["use_protein"] is False
    pd.testing.assert_frame_equal(lr_on, lr_off)

    # 2. Whole transcriptome (all pca_genes + IFNG + IL2 + IL2RA) -> auto-activates
    extra = [g for g in ("IFNG", "IFNGR2", "IL2", "IL2RA", "IL2RB", "IL2RG") if g not in set(pca_genes)]
    all_genes = pca_genes + extra
    rng = np.random.default_rng(42)
    # 3 cell types with distinct global transcriptome profiles
    X_full = np.vstack(
        [
            rng.exponential(0.3, size=(10, len(all_genes))).astype(np.float32),
            rng.exponential(0.6, size=(10, len(all_genes))).astype(np.float32),
            rng.exponential(1.0, size=(10, len(all_genes))).astype(np.float32),
        ]
    )
    g2i = {g: i for i, g in enumerate(all_genes)}
    X_full[:, g2i["IFNG"]] = 2.0
    X_full[:, g2i["IFNGR1"]] = 1.5
    X_full[:, g2i["IFNGR2"]] = 1.5
    # Zero out IFNGR1 & IFNGR2 in C3 to verify strict zero preservation
    X_full[20:, g2i["IFNGR1"]] = 0.0
    X_full[20:, g2i["IFNGR2"]] = 0.0

    ad_full = ad.AnnData(
        sp.csr_matrix(X_full),
        obs=pd.DataFrame({"ct": ["C1"] * 10 + ["C2"] * 10 + ["C3"] * 10}),
        var=pd.DataFrame(index=all_genes),
    )
    res_sub = stc.db.load_resource("sctruechat_human")
    res_ifng = res_sub[res_sub["ligand"] == "IFNG"].copy()
    lr_p_on = stc.tl.communicate(ad_full, "ct", resource="sctruechat_human", use_protein=True, pathway_method=None)
    lr_p_off = stc.tl.communicate(ad_full, "ct", resource="sctruechat_human", use_protein=False, key_added=None, pathway_method=None)
    assert ad_full.uns["sctruechat"]["params"]["use_protein"] is True

    # Covered IFNGR1 pair is modulated while C3 (zero mRNA) stays strictly excluded
    ifng_on = lr_p_on[(lr_p_on["ligand"] == "IFNG") & (lr_p_on["source"] == "C1")].set_index("target")
    ifng_off = lr_p_off[(lr_p_off["ligand"] == "IFNG") & (lr_p_off["source"] == "C1")].set_index("target")
    assert "C3" not in ifng_on.index
    assert not np.allclose(ifng_on["natmi_spec"], ifng_off["natmi_spec"])
    assert np.isclose(ifng_on["receptor_spec"].sum(), 1.0, atol=1e-12)

    # Pooled z-score helper preserves equal-condition symmetry
    means = np.vstack([X_full[:10].mean(axis=0), X_full[10:20].mean(axis=0), X_full[20:].mean(axis=0)])
    pz, ref = predict_protein_zscores(means, all_genes, "human")
    pz2, _ = predict_protein_zscores(means, all_genes, "human", ref_stats=ref)
    assert ref is not None and "IFNGR1" in pz
    np.testing.assert_allclose(pz["IFNGR1"], pz2["IFNGR1"], atol=1e-12)
    assert np.all(protein_factor(("UNCOVERED_GENE",), pz) == 1.0)
    assert not res_ifng.empty

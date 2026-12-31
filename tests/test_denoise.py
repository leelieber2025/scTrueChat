import logging

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import sctruechat as stc


def test_denoise_optional_ebtx_runs_and_falls_back_gracefully(caplog):
    rng = np.random.default_rng(7)
    n_per = 40
    n_bg = 60
    genes = ["L1", "R1"] + [f"BG{i}" for i in range(n_bg)]

    # 3 cell types with distinct co-expression modules; R1 tracks module 1 + noise
    X = rng.exponential(0.2, size=(3 * n_per, len(genes))).astype(np.float32)
    X[:n_per, 0] = 2.0  # L1 in C1
    X[n_per : 2 * n_per, 2:22] += 2.0  # module for C2
    X[n_per : 2 * n_per, 1] = rng.exponential(1.5, size=n_per)  # R1 high in C2
    X[2 * n_per :, 22:42] += 2.0  # module for C3

    obs = pd.DataFrame({"ct": ["C1"] * n_per + ["C2"] * n_per + ["C3"] * n_per})
    adata = ad.AnnData(sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
    res = pd.DataFrame({"ligand": ["L1"], "receptor": ["R1"], "pathway_name": ["P1"]})

    lr_off = stc.tl.communicate(adata, "ct", resource=res, denoise=False, pathway_method=None)
    lr_on = stc.tl.communicate(adata, "ct", resource=res, denoise=True, pathway_method=None)

    assert adata.uns["sctruechat"]["params"]["denoise"] is True
    assert not lr_on.empty
    assert np.isclose(lr_on[lr_on["source"] == "C1"]["receptor_spec"].sum(), 1.0, atol=1e-12)
    # Denoised specificity should differ from raw when co-expression has positive R^2
    s_on = lr_on.set_index(["source", "target"])["natmi_spec"]
    s_off = lr_off.set_index(["source", "target"])["natmi_spec"]
    assert not np.allclose(s_on, s_off)
    # C2 remains top receiver of L1 from C1
    assert lr_on[lr_on["source"] == "C1"].sort_values("natmi_spec", ascending=False).iloc[0]["target"] == "C2"

    # Tiny gene panel (<20 non-target genes) falls back cleanly to exact raw scoring
    ad_tiny = adata[:, :10].copy()
    lr_t_off = stc.tl.communicate(ad_tiny, "ct", resource=res, denoise=False, key_added=None, pathway_method=None)
    with caplog.at_level(logging.WARNING, logger="sctruechat.tl._denoise"):
        lr_t_on = stc.tl.communicate(ad_tiny, "ct", resource=res, denoise=True, key_added=None, pathway_method=None)
    pd.testing.assert_frame_equal(lr_t_off, lr_t_on)
    assert any("left ligand/receptor means unchanged" in rec.message for rec in caplog.records)

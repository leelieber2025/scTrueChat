import anndata as ad
import numpy as np
import pandas as pd
import pytest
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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rank_scope", ["interaction", "global"])
def test_equal_expression_gives_equal_ortho_scores(dtype, rank_scope):
    """Rounding errors of the means depend on the cell number and must not be ranked."""
    cells = np.random.default_rng(0).exponential(0.3, size=(5, 602)).astype(dtype)
    repeats = {"Big": 400, "Mid": 60, "Small": 7}
    X = np.vstack([np.tile(cells, (n, 1)) for n in repeats.values()])
    ct = np.repeat(list(repeats), [5 * n for n in repeats.values()])
    genes = ["LIG", "REC", *(f"G{i}" for i in range(600))]
    obs = pd.DataFrame({"ct": ct, "cond": "a"}, index=[f"c{i}" for i in range(len(ct))])
    adata = ad.AnnData(sp.csr_matrix(X), obs, pd.DataFrame(index=genes))
    resource = pd.DataFrame({"ligand": ["LIG"], "receptor": ["REC"], "pathway_name": ["PW"]})
    lr = stc.tl.communicate(adata, "ct", resource, rank_scope=rank_scope)
    assert np.ptp(lr["ortho_score"]) < 1e-12

    both = ad.concat([adata, adata], index_unique="-")
    both.obs["cond"] = np.repeat(["a", "b"], adata.n_obs)
    diff = stc.tl.compare_conditions(both, "ct", "cond", "a", "b", resource)["lr"]
    assert np.ptp(diff[["ortho_score_a", "ortho_score_b"]].to_numpy()) < 1e-12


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
    lr = stc.tl.communicate(
        adata, groupby="ct", resource=res_df, min_expr_cells=1, pathway_method=None
    )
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


def test_plotting_sources_targets_subset(synthetic_adata):
    """Verify global and single-string / list sources & targets filtering across pl functions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    stc.tl.communicate(ctrl, groupby="cell_type", resource="sctruechat_human")
    diff = stc.tl.compare_conditions(
        synthetic_adata,
        groupby="cell_type",
        condition_key="condition",
        condition_a="ctrl",
        condition_b="stim",
        resource="sctruechat_human",
    )

    import importlib.util

    figs = [
        stc.pl.compare_interactions(diff["lr"], sources="Mono", targets=["T_cell", "Mono"]),
        stc.pl.info_flow(diff["pathway"], sources="Mono", targets="T_cell"),
        stc.pl.diff_heatmap(diff["pathway"], sources=["Mono", "T_cell"], targets="T_cell"),
        stc.pl.network_heatmap(ctrl, sources="Mono", targets=["T_cell", "Mono"]),
    ]
    if importlib.util.find_spec("pycirclize") is not None:
        figs.append(stc.pl.chord_plot(ctrl, sources="Mono", targets=["T_cell", "Mono"]))
    for obj in figs:
        assert isinstance(obj, plt.Figure)
        plt.close(obj)

    for ax in [
        stc.pl.circle_plot(ctrl, sources="Mono", targets="T_cell"),
        stc.pl.diff_circle_plot(diff["pathway"], sources="Mono", targets=["T_cell", "Mono"]),
    ]:
        assert isinstance(ax, plt.Axes)
        plt.close(ax.figure)


def test_adaptive_cascade_threshold_20_cell_types():
    """Default min_hop_score scales as 1/n_ct^2 so 20-cell-type tissues still yield cascades."""
    n_ct = 20
    cts = [f"CT{i:02d}" for i in range(n_ct)]
    rows = []
    for s in cts:
        for t in cts:
            rows.append({"source": s, "target": t, "ligand": "L1", "pathway_name": "P1", "natmi_spec": 1.0 / (n_ct * n_ct)})
            rows.append({"source": s, "target": t, "ligand": "L2", "pathway_name": "P2", "natmi_spec": 1.0 / (n_ct * n_ct)})
    lr_df = pd.DataFrame(rows)
    prior = pd.DataFrame({"primary_ligand": ["L1"], "relay_ligand": ["L2"], "weight": [0.8]})
    res = stc.tl.infer_cascades(lr_df, relay_prior=prior)
    assert not res["paths"].empty


def test_use_raw_missing_and_nan_condition_raise(synthetic_adata):
    import pytest

    with pytest.raises(ValueError, match="adata.raw is None"):
        stc.tl.communicate(synthetic_adata, groupby="cell_type", use_raw=True)

    ad_nan = synthetic_adata.copy()
    ad_nan.obs["condition"] = ad_nan.obs["condition"].astype(object)
    ad_nan.obs.iloc[0, ad_nan.obs.columns.get_loc("condition")] = np.nan
    with pytest.raises(ValueError, match="missing \\(NaN\\)"):
        stc.tl.compare_conditions(
            ad_nan, groupby="cell_type", condition_key="condition", condition_a="ctrl", condition_b="stim"
        )
    with pytest.raises(ValueError, match="missing \\(NaN\\)"):
        stc.tl.compare_multi_conditions(ad_nan, groupby="cell_type", condition_key="condition")


def test_compare_multi_conditions_total_strength_tracks_natmi_spec(synthetic_adata):
    res = stc.tl.compare_multi_conditions(
        synthetic_adata,
        groupby="cell_type",
        condition_key="condition",
        conditions=["ctrl", "stim"],
        resource="sctruechat_human",
    )
    s = res["summary"].set_index("condition")["total_strength"]
    assert s["stim"] > s["ctrl"]


def test_rerun_communicate_invalidates_stale_derived_results(synthetic_adata):
    """Re-running communicate() must replace stale pathway_res, signaling_roles, and cascades."""
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    stc.tl.communicate(ctrl, groupby="cell_type", resource="sctruechat_human")
    assert "pathway_res" in ctrl.uns["sctruechat"]
    assert "signaling_roles" in ctrl.uns["sctruechat"]

    # Zero out expression and re-run with pathway_method=None
    ctrl.X = sp.csr_matrix(ctrl.shape, dtype=np.float32)
    lr2 = stc.tl.communicate(
        ctrl, groupby="cell_type", resource="sctruechat_human", pathway_method=None
    )
    assert lr2.empty
    assert "pathway_res" not in ctrl.uns["sctruechat"]
    assert "signaling_roles" not in ctrl.uns["sctruechat"]


def test_compare_multi_conditions_pooled_ortho_score_reflects_global_upregulation():
    """A 4x global upregulation in condition B must increase ortho_score in B vs A."""
    genes = ["L1", "R1"] + [f"BG_{i}" for i in range(10)]
    X_a = np.full((10, len(genes)), 0.5, dtype=np.float32)
    X_a[:5, 0], X_a[:5, 1] = 2.0, 1.0
    X_a[5:, 0], X_a[5:, 1] = 1.0, 2.0
    X_b = X_a.copy()
    X_b[:, 0] *= 4.0
    X_b[:, 1] *= 4.0

    X = sp.csr_matrix(np.vstack([X_a, X_b]))
    obs = pd.DataFrame(
        {
            "ct": ["S"] * 5 + ["T"] * 5 + ["S"] * 5 + ["T"] * 5,
            "cond": ["A"] * 10 + ["B"] * 10,
        }
    )
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
    res_df = pd.DataFrame({"ligand": ["L1"], "receptor": ["R1"], "pathway_name": ["P1"]})
    out = stc.tl.compare_multi_conditions(
        adata, groupby="ct", condition_key="cond", conditions=["A", "B"], resource=res_df
    )
    lr = out["lr"]
    a_st = lr[(lr["condition"] == "A") & (lr["source"] == "S") & (lr["target"] == "T")].iloc[0]
    b_st = lr[(lr["condition"] == "B") & (lr["source"] == "S") & (lr["target"] == "T")].iloc[0]
    assert b_st["ortho_score"] > a_st["ortho_score"]


def test_infer_cascades_preserves_direct_signal_when_no_active_2hop(synthetic_adata):
    """High min_hop_score leaving no 2-hop edges must still retain direct_score and update uns."""
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    stc.tl.communicate(ctrl, groupby="cell_type", resource="sctruechat_human")
    res = stc.tl.infer_cascades(ctrl, relay_prior="human", min_hop_score=10.0)
    assert res["paths"].empty
    assert not res["summary"].empty
    assert (res["summary"]["direct_score"] > 0).any()
    assert (res["summary"]["indirect_score"] == 0).all()
    assert "cascades" in ctrl.uns["sctruechat"]


def test_compare_multi_conditions_below_min_cells_excluded_from_normalization():
    """Groups below min_cells in one condition must not perturb pooled normalization."""
    genes = ["L1", "R1", "BG1", "BG2"]
    # A: S(5), T(5), U(1 < min_cells); B: S(5), T(5), U(5)
    ct_a = ["S"] * 5 + ["T"] * 5 + ["U"] * 1
    ct_b = ["S"] * 5 + ["T"] * 5 + ["U"] * 5
    X1 = np.ones((len(ct_a) + len(ct_b), len(genes)), dtype=np.float32)
    X2 = X1.copy()
    X2[10, 0] = 1000.0  # Modify the single U cell in condition A
    X2[10, 1] = 1000.0

    obs = pd.DataFrame({"ct": ct_a + ct_b, "cond": ["A"] * len(ct_a) + ["B"] * len(ct_b)})
    res_df = pd.DataFrame({"ligand": ["L1"], "receptor": ["R1"], "pathway_name": ["P1"]})

    out1 = stc.tl.compare_multi_conditions(
        ad.AnnData(X=sp.csr_matrix(X1), obs=obs.copy(), var=pd.DataFrame(index=genes)),
        groupby="ct", condition_key="cond", conditions=["A", "B"], resource=res_df,
        min_cells=5, input="lognorm",
    )["lr"]
    out2 = stc.tl.compare_multi_conditions(
        ad.AnnData(X=sp.csr_matrix(X2), obs=obs.copy(), var=pd.DataFrame(index=genes)),
        groupby="ct", condition_key="cond", conditions=["A", "B"], resource=res_df,
        min_cells=5, input="lognorm",
    )["lr"]

    st1 = out1[(out1["condition"] == "A") & (out1["source"] == "S") & (out1["target"] == "T")].iloc[0]
    st2 = out2[(out2["condition"] == "A") & (out2["source"] == "S") & (out2["target"] == "T")].iloc[0]
    assert np.isclose(st1["natmi_spec"], st2["natmi_spec"], atol=1e-12)
    assert np.isclose(st1["ortho_score"], st2["ortho_score"], atol=1e-12)


def test_infer_cascades_empty_lr_updates_uns(synthetic_adata):
    """Empty LR input must write empty cascades to adata.uns (both first run and overwrite)."""
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    stc.tl.communicate(ctrl, groupby="cell_type", resource="sctruechat_human")
    stc.tl.infer_cascades(ctrl, relay_prior="human")
    assert not ctrl.uns["sctruechat"]["cascades"]["summary"].empty

    # Overwrite lr_res with empty table and re-run
    ctrl.uns["sctruechat"]["lr_res"] = ctrl.uns["sctruechat"]["lr_res"].iloc[:0]
    res = stc.tl.infer_cascades(ctrl, relay_prior="human")
    assert res["paths"].empty and res["summary"].empty
    assert ctrl.uns["sctruechat"]["cascades"]["summary"].empty

    # First-time call on empty lr_res also stores cascades key
    ctrl2 = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    ctrl2.X = sp.csr_matrix(ctrl2.shape, dtype=np.float32)
    stc.tl.communicate(ctrl2, groupby="cell_type", resource="sctruechat_human")
    res2 = stc.tl.infer_cascades(ctrl2, relay_prior="human")
    assert res2["summary"].empty
    assert "cascades" in ctrl2.uns["sctruechat"]
    assert ctrl2.uns["sctruechat"]["cascades"]["summary"].empty


def test_v3b_rescues_single_subunit_dropout_and_zeros_all_absent():
    """V3b rescues single-subunit dropout in heteromeric complexes while keeping all-zero at 0."""
    genes = ["L1", "R1", "R2", "BG1", "BG2"]
    # 4 cell types: Sender (L1 only), Both (R1+R2), Partial (R1 only, R2=0), Neither (no R)
    n_per = 10
    X = np.zeros((4 * n_per, len(genes)), dtype=np.float32)
    X[:n_per, 0] = 2.0  # Sender: L1
    X[n_per : 2 * n_per, 1] = 2.0  # Both: R1
    X[n_per : 2 * n_per, 2] = 2.0  # Both: R2
    X[2 * n_per : 3 * n_per, 1] = 2.0  # Partial: R1 only (R2 dropped out)
    X[:, 3:] = 0.5  # background
    obs = pd.DataFrame(
        {
            "ct": ["Sender"] * n_per + ["Both"] * n_per + ["Partial"] * n_per + ["Neither"] * n_per,
        }
    )
    adata = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
    res_df = pd.DataFrame({"ligand": ["L1"], "receptor": ["R1_R2"], "pathway_name": ["P1"]})

    lr = stc.tl.communicate(
        adata, groupby="ct", resource=res_df, min_expr_cells=1, pathway_method=None
    )
    from_sender = lr[lr["source"] == "Sender"].set_index("target")
    assert "Both" in from_sender.index
    assert "Partial" in from_sender.index
    assert "Neither" not in from_sender.index
    assert from_sender.loc["Both", "natmi_spec"] > from_sender.loc["Partial", "natmi_spec"] > 0.0
    assert np.isclose(from_sender["receptor_spec"].sum(), 1.0, atol=1e-12)

    # Also verify compare_conditions and compare_multi_conditions rescue Partial & preserve 4x shift
    adata_b = adata.copy()
    adata_b.X = adata_b.X * 4.0
    both = ad.concat({"a": adata, "b": adata_b}, label="cond", index_unique="-")
    diff = stc.tl.compare_conditions(
        both, groupby="ct", condition_key="cond", condition_a="a", condition_b="b", resource=res_df
    )["lr"]
    diff_s = diff[diff["source"] == "Sender"].set_index("target")
    assert "Partial" in diff_s.index and "Neither" not in diff_s.index
    assert (diff_s["delta_spec"] > 0).all()

    multi = stc.tl.compare_multi_conditions(
        both, groupby="ct", condition_key="cond", conditions=["a", "b"], resource=res_df
    )["lr"]
    m_partial = multi[(multi["source"] == "Sender") & (multi["target"] == "Partial")].set_index("condition")
    assert m_partial.loc["b", "natmi_spec"] > m_partial.loc["a", "natmi_spec"] > 0.0


def test_input_normalization_detection_and_warnings():
    """Auto-normalizes layers['counts'] or raw integer X; warns on scaled X or HVG-subsetted X."""
    genes = ["L1", "R1", "BG1", "BG2", "BG3"]
    obs = pd.DataFrame({"ct": ["A"] * 10 + ["B"] * 10})
    res_df = pd.DataFrame({"ligand": ["L1"], "receptor": ["R1"], "pathway_name": ["P1"]})

    # 1. layers["counts"] is auto-normalized to CP10k + log1p
    raw_counts = np.full((20, 5), 10.0, dtype=np.float32)
    raw_counts[:10, 0] = 100.0
    raw_counts[10:, 1] = 100.0
    ad_counts = ad.AnnData(
        sp.csr_matrix(np.zeros_like(raw_counts)),
        obs=obs.copy(),
        var=pd.DataFrame(index=genes),
        layers={"counts": sp.csr_matrix(raw_counts)},
    )
    lr_c = stc.tl.communicate(ad_counts, "ct", resource=res_df, pathway_method=None)
    assert ad_counts.uns["sctruechat"]["params"]["input_norm"] == "counts_layer_normalized"
    assert not lr_c.empty

    # 2. Raw integer counts in adata.X (max > 50) are auto-normalized; matches layers["counts"]
    ad_raw_x = ad.AnnData(sp.csr_matrix(raw_counts), obs=obs.copy(), var=pd.DataFrame(index=genes))
    lr_rx = stc.tl.communicate(ad_raw_x, "ct", resource=res_df, pathway_method=None)
    assert ad_raw_x.uns["sctruechat"]["params"]["input_norm"] == "X_auto_normalized"
    np.testing.assert_allclose(lr_c["natmi_spec"], lr_rx["natmi_spec"], atol=1e-12)

    # 3. Scaled/negative adata.X raises ValueError
    ad_neg = ad.AnnData(
        np.where(raw_counts > 50, 2.0, -1.0).astype(np.float32),
        obs=obs.copy(),
        var=pd.DataFrame(index=genes),
    )
    with pytest.raises(ValueError, match="Negative expression values"):
        stc.tl.communicate(ad_neg, "ct", resource=res_df, pathway_method=None)

    # 4. Subsetted adata.X with larger adata.raw emits UserWarning
    ad_sub = ad.AnnData(
        sp.csr_matrix(np.log1p(raw_counts[:, :3])),
        obs=obs.copy(),
        var=pd.DataFrame(index=genes[:3]),
    )
    ad_full = ad.AnnData(
        sp.csr_matrix(np.log1p(raw_counts)),
        obs=obs.copy(),
        var=pd.DataFrame(index=genes),
    )
    ad_sub.raw = ad_full
    with pytest.warns(UserWarning, match="fewer genes|adata.raw"):
        stc.tl.communicate(ad_sub, "ct", resource=res_df, pathway_method=None)


def test_invariance_counts_vs_lognorm_and_resource_roundtrip_and_noise_ranking():
    """Core invariances: raw counts == lognorm, load_resource round-trip, real signal beats 1-cell noise."""
    res = stc.db.load_resource("sctruechat_human")
    res_rt = stc.db.load_resource(res)
    assert len(res_rt) == len(res)
    assert res_rt.attrs.get("species") == "human"
    assert (res_rt["ligand_subunits"] == res["ligand_subunits"]).all()
    assert (res_rt["receptor_subunits"] == res["receptor_subunits"]).all()

    # Raw counts vs pre-lognorm produce identical natmi_spec
    rng = np.random.default_rng(11)
    genes = ["TNF", "TNFRSF1A", "TGFB1", "TGFBR1", "TGFBR2"] + [f"BG{i}" for i in range(40)]
    X_cnt = rng.poisson(0.5, size=(120, len(genes))).astype(np.float32)
    X_cnt[:40, 0] = rng.poisson(8.0, size=40)
    X_cnt[40:80, 1] = rng.poisson(8.0, size=40)
    X_cnt[:, 3] = 0.0  # TGFBR1 completely unexpressed everywhere -> must score 0!
    X_cnt[40:80, 4] = 5.0
    obs = pd.DataFrame({"ct": ["T0"] * 40 + ["T1"] * 40 + ["T2"] * 40})
    ad_cnt = ad.AnnData(sp.csr_matrix(X_cnt), obs=obs.copy(), var=pd.DataFrame(index=genes))
    X_ln = np.log1p(X_cnt / np.maximum(X_cnt.sum(axis=1, keepdims=True), 1.0) * 1e4)
    ad_ln = ad.AnnData(sp.csr_matrix(X_ln), obs=obs.copy(), var=pd.DataFrame(index=genes))

    lr_cnt = stc.tl.communicate(ad_cnt, "ct", resource="sctruechat_human", input="counts", pathway_method=None)
    lr_ln = stc.tl.communicate(ad_ln, "ct", resource="sctruechat_human", input="lognorm", pathway_method=None)
    key = ["source", "target", "interaction_name"]
    np.testing.assert_allclose(
        lr_cnt.sort_values(key)["natmi_spec"],
        lr_ln.sort_values(key)["natmi_spec"],
        atol=1e-10,
    )
    # All-zero required subunit TGFBR1 must be strictly excluded
    assert "TGFB1_TGFBR1_TGFBR2" not in set(lr_ln["interaction_name"])
    # Real TNF->TNFRSF1A signal ranks #1
    top = lr_ln.iloc[0]
    assert (top["interaction_name"], top["source"], top["target"]) == ("TNF_TNFRSF1A", "T0", "T1")




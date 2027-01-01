from __future__ import annotations

import anndata as ad
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import sctruechat as stc

matplotlib.use("Agg")


def _make_timecourse_adata(with_donors: bool = True) -> ad.AnnData:
    """Synthetic 3-timepoint × 2-group (Ctrl vs Treated) dataset with temporal waves.

    - TNF -> TNFRSF1A (TNF pathway, Mono -> T): early wave peaking at t1 in Treated.
    - CXCL10 -> CXCR3 (CXCL pathway, Mono -> T): late wave peaking at t2 in Treated.
    - CCL2 -> CCR2 (CCL pathway, Fibro -> Mono): constitutive baseline drift in both arms.
    """
    rng = np.random.default_rng(42)
    genes = [
        "TNF",
        "TNFRSF1A",
        "CXCL10",
        "CXCR3",
        "CCL2",
        "CCR2",
        "IL1B",
        "IL1R1",
        "IFNG",
        "IFNGR1",
        "IFNGR2",
        *[f"BG{i}" for i in range(60)],
    ]
    g_idx = {g: i for i, g in enumerate(genes)}
    cell_types = ["Mono", "T", "Fibro"]
    timepoints = ["t0", "t1", "t2"]
    groups = ["Ctrl", "Treated"]
    donors = ["D1", "D2", "D3"]

    rows, obs_rows = [], []
    for tp in timepoints:
        for grp in groups:
            for donor in donors:
                for ct in cell_types:
                    n = 12
                    X = rng.uniform(0.0, 0.25, size=(n, len(genes)))
                    # Baseline background
                    X[:, 11:] += rng.uniform(0.0, 1.0, size=(n, len(genes) - 11))
                    # Constitutive CCL2 -> CCR2 with temporal drift in BOTH Ctrl and Treated
                    drift = {"t0": 0.6, "t1": 1.1, "t2": 1.6}[tp]
                    if ct == "Fibro":
                        X[:, g_idx["CCL2"]] += drift + rng.normal(0, 0.1, n)
                    if ct == "Mono":
                        X[:, g_idx["CCR2"]] += drift + rng.normal(0, 0.1, n)

                    # Early TNF wave in Treated at t1 (Mono -> T)
                    if ct == "Mono":
                        tnf_lvl = 2.6 if (grp == "Treated" and tp == "t1") else 0.4
                        X[:, g_idx["TNF"]] += tnf_lvl + rng.normal(0, 0.1, n)
                    if ct == "T":
                        X[:, g_idx["TNFRSF1A"]] += 1.8 + rng.normal(0, 0.1, n)

                    # Late CXCL10 wave in Treated at t2 (Mono -> T)
                    if ct == "Mono":
                        cxcl_lvl = 2.8 if (grp == "Treated" and tp == "t2") else 0.3
                        X[:, g_idx["CXCL10"]] += cxcl_lvl + rng.normal(0, 0.1, n)
                    if ct == "T":
                        X[:, g_idx["CXCR3"]] += 1.9 + rng.normal(0, 0.1, n)

                    X = np.clip(X, 0.0, None)
                    rows.append(X)
                    for _ in range(n):
                        rec = {"cell_type": ct, "timepoint": tp, "group": grp}
                        if with_donors:
                            rec["donor"] = donor
                        obs_rows.append(rec)

    return ad.AnnData(
        X=np.vstack(rows).astype(np.float32),
        obs=pd.DataFrame(obs_rows),
        var=pd.DataFrame(index=genes),
    )


def test_compare_timecourse_detects_early_and_late_waves():
    adata = _make_timecourse_adata(with_donors=True)
    res = stc.tl.compare_timecourse(
        adata,
        groupby="cell_type",
        time_key="timepoint",
        group_key="group",
        control="Ctrl",
        treated="Treated",
        timepoints=["t0", "t1", "t2"],
        donor_key="donor",
        input="lognorm",
        n_draws=5,
    )
    assert set(res) >= {
        "lr",
        "pathway",
        "pathway_summary",
        "cluster_summary",
        "cluster_pathway",
        "summary",
        "meta",
    }
    assert res["meta"]["timepoints"] == ["t0", "t1", "t2"]
    assert res["meta"]["has_donors"] is True

    pw_sum = res["pathway_summary"]
    assert {"sem_control", "sem_treated", "pvalue", "fdr"}.issubset(pw_sum.columns)

    # TNF peaks at t1 in Treated vs Ctrl; CXCL peaks at t2
    tnf = pw_sum.loc[pw_sum["pathway_name"] == "TNF"].set_index("timepoint")["delta_score"]
    cxcl = pw_sum.loc[pw_sum["pathway_name"] == "CXCL"].set_index("timepoint")["delta_score"]
    assert tnf.idxmax() == "t1"
    assert float(tnf["t1"]) > 0.05
    assert cxcl.idxmax() == "t2"
    assert float(cxcl["t2"]) > 0.05

    # Baseline drift in CCL cancels out in delta_score (small near 0 across all timepoints)
    ccl = pw_sum.loc[pw_sum["pathway_name"] == "CCL"].set_index("timepoint")["delta_score"]
    assert float(ccl.abs().max()) < float(tnf["t1"])

    # Cluster summary captures Mono outgoing increase and T incoming increase
    cl_sum = res["cluster_summary"]
    mono_t1 = cl_sum.loc[(cl_sum["cluster"] == "Mono") & (cl_sum["timepoint"] == "t1")]
    t_t1 = cl_sum.loc[(cl_sum["cluster"] == "T") & (cl_sum["timepoint"] == "t1")]
    assert float(mono_t1["delta_outgoing"].iloc[0]) > 0
    assert float(t_t1["delta_incoming"].iloc[0]) > 0


def test_compare_timecourse_validation():
    adata = _make_timecourse_adata(with_donors=False)
    with pytest.raises(ValueError, match="distinct"):
        stc.tl.compare_timecourse(
            adata, "cell_type", "timepoint", "group", "Ctrl", "Ctrl", input="lognorm"
        )
    with pytest.raises(ValueError, match="Duplicate"):
        stc.tl.compare_timecourse(
            adata,
            "cell_type",
            "timepoint",
            "group",
            "Ctrl",
            "Treated",
            timepoints=["t0", "t0"],
            input="lognorm",
        )
    with pytest.raises(ValueError, match="at least 2"):
        stc.tl.compare_timecourse(
            adata,
            "cell_type",
            "timepoint",
            "group",
            "Ctrl",
            "Treated",
            timepoints=["t0"],
            input="lognorm",
        )


def test_timecourse_plots_and_vector_export(tmp_path):
    adata = _make_timecourse_adata(with_donors=True)
    res = stc.tl.compare_timecourse(
        adata,
        groupby="cell_type",
        time_key="timepoint",
        group_key="group",
        control="Ctrl",
        treated="Treated",
        timepoints=["t0", "t1", "t2"],
        donor_key="donor",
        input="lognorm",
        n_draws=3,
    )

    figs = [
        # 1) Global, single-pathway, and single-cluster heatmaps
        stc.pl.timepoint_diff_heatmap(res, annotate=True),
        stc.pl.timepoint_diff_heatmap(res, pathway="TNF"),
        stc.pl.timepoint_diff_heatmap(res, cluster="Mono", role="outgoing"),
        stc.pl.timepoint_diff_heatmap(res, cluster="T", role="both"),
        # 2) Pathway trajectories (groups, delta, overlay, cluster-scoped)
        stc.pl.pathway_trajectory(res, pathways=["TNF", "CXCL"], mode="groups"),
        stc.pl.pathway_trajectory(res, pathways=["TNF", "CXCL"], mode="delta", overlay=True),
        stc.pl.pathway_trajectory(res, pathways="TNF", cluster="Mono", role="outgoing"),
        # 3) Cluster trajectories (groups, delta, single pathway)
        stc.pl.cluster_trajectory(res, clusters=["Mono", "T"], mode="groups"),
        stc.pl.cluster_trajectory(res, clusters="Mono", mode="delta"),
        stc.pl.cluster_trajectory(res, clusters="Mono", pathway="CXCL", mode="groups"),
        # 4) Synchronized differential networks across timepoints
        stc.pl.timepoint_diff_network(res, kind="circle"),
        stc.pl.timepoint_diff_network(res, pathway="TNF", kind="circle"),
        stc.pl.timepoint_diff_network(res, cluster="Mono", kind="heatmap"),
    ]
    for fig in figs:
        assert isinstance(fig, plt.Figure)

    # Verify editable vector PDF & SVG export
    pdf_path = tmp_path / "tc_heatmap.pdf"
    svg_path = tmp_path / "tc_traj.svg"
    stc.pl.save_fig(figs[0], str(pdf_path))
    stc.pl.save_fig(figs[4], str(svg_path))
    assert pdf_path.stat().st_size > 1000
    assert svg_path.stat().st_size > 1000
    assert "<text" in svg_path.read_text(encoding="utf-8")

    for fig in figs:
        plt.close(fig)


def test_timecourse_missing_celltype_and_small_donor_and_empty_tp():
    """Regression tests for [12] missing cell type, [13] 5-cell donor, [14] natural sort & empty tp."""
    adata = _make_timecourse_adata(with_donors=True)

    # [12] Dropping Fibro only in t1 Treated must warn, tag composition, and not create false hits
    drop_mask = (
        (adata.obs["cell_type"] == "Fibro")
        & (adata.obs["group"] == "Treated")
        & (adata.obs["timepoint"] == "t1")
    )
    with pytest.warns(UserWarning, match="asymmetric cell-type composition"):
        res_asym = stc.tl.compare_timecourse(
            adata[~drop_mask].copy(),
            groupby="cell_type",
            time_key="timepoint",
            group_key="group",
            control="Ctrl",
            treated="Treated",
            timepoints=["t0", "t1", "t2"],
            donor_key="donor",
            input="lognorm",
            n_draws=3,
        )
    assert "composition" in res_asym["pathway"].columns
    assert "control_only" in set(res_asym["pathway"]["composition"])
    assert "interaction_pvalue" in res_asym["pathway_summary"].columns

    # [13] Shrinking one t0 Ctrl donor to 5 cells/ct must NOT inflate t1/t2 SEM or destroy p-values
    res_full = stc.tl.compare_timecourse(
        adata,
        groupby="cell_type",
        time_key="timepoint",
        group_key="group",
        control="Ctrl",
        treated="Treated",
        timepoints=["t0", "t1", "t2"],
        donor_key="donor",
        input="lognorm",
        n_draws=3,
    )
    ord_c = adata.obs.groupby(["timepoint", "group", "donor", "cell_type"]).cumcount()
    shrink = (
        (adata.obs["timepoint"] == "t0")
        & (adata.obs["group"] == "Ctrl")
        & (adata.obs["donor"] == "D1")
        & (ord_c >= 5)
    )
    res_shrunk = stc.tl.compare_timecourse(
        adata[~shrink].copy(),
        groupby="cell_type",
        time_key="timepoint",
        group_key="group",
        control="Ctrl",
        treated="Treated",
        timepoints=["t0", "t1", "t2"],
        donor_key="donor",
        input="lognorm",
        n_draws=3,
    )
    p_full = float(
        res_full["pathway_summary"]
        .query("pathway_name == 'TNF' and timepoint == 't1'")["pvalue"]
        .iloc[0]
    )
    p_shrunk = float(
        res_shrunk["pathway_summary"]
        .query("pathway_name == 'TNF' and timepoint == 't1'")["pvalue"]
        .iloc[0]
    )
    assert np.isclose(p_full, p_shrunk, atol=1e-2)

    # [14a] Natural sort order for D2, D10, D1 -> D1, D2, D10
    ad_nat = adata.copy()
    ad_nat.obs["timepoint"] = ad_nat.obs["timepoint"].map({"t0": "D2", "t1": "D10", "t2": "D1"})
    res_nat = stc.tl.compare_timecourse(
        ad_nat,
        groupby="cell_type",
        time_key="timepoint",
        group_key="group",
        control="Ctrl",
        treated="Treated",
        input="lognorm",
        n_draws=2,
    )
    assert res_nat["meta"]["timepoints"] == ["D1", "D2", "D10"]

    # [14b] Empty timepoint in timepoint_diff_network draws cleanly without ValueError
    res_empty = {**res_full, "pathway": res_full["pathway"].copy()}
    res_empty["pathway"].loc[res_empty["pathway"]["timepoint"] == "t0", "delta_score"] = 0.0
    fig = stc.pl.timepoint_diff_network(res_empty, pathway="TNF", kind="circle")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)

    # Pseudo-replicates mode for pooled samples without donor_key
    with pytest.warns(UserWarning, match="pseudo-replicates"):
        res_pr = stc.tl.compare_timecourse(
            adata,
            groupby="cell_type",
            time_key="timepoint",
            group_key="group",
            control="Ctrl",
            treated="Treated",
            pseudo_replicates=3,
            input="lognorm",
            n_draws=2,
        )
    assert res_pr["meta"]["replicate_type"] == "pseudo"
    assert "pvalue" in res_pr["pathway_summary"].columns
    assert "interaction_pvalue" in res_pr["pathway_summary"].columns

    # [15] Rare cell type in 2 of 3 donors must warn & still test remaining cell types
    ord_rare = adata.obs.groupby(["timepoint", "group", "donor", "cell_type"]).cumcount()
    rare_mask = (
        (adata.obs["cell_type"] == "Fibro")
        & (~adata.obs["donor"].eq("D3"))
        & (ord_rare >= 3)
    )
    with pytest.warns(UserWarning, match="excluding rare cell type"):
        res_rare = stc.tl.compare_timecourse(
            adata[~rare_mask].copy(),
            groupby="cell_type",
            time_key="timepoint",
            group_key="group",
            control="Ctrl",
            treated="Treated",
            timepoints=["t0", "t1", "t2"],
            donor_key="donor",
            input="lognorm",
            n_draws=2,
        )
    assert res_rare["pathway_summary"]["pvalue"].notna().sum() >= 3

    # [16] timepoint_diff_network heatmap masks absent cell types instead of plotting fake drops
    fig_hm = stc.pl.timepoint_diff_network(res_asym, kind="heatmap")
    arr_t1 = fig_hm.axes[1].collections[0].get_array().reshape(3, 3)
    fibro_idx = res_asym["meta"]["cell_types"].index("Fibro")
    assert np.ma.getmaskarray(arr_t1[fibro_idx, :]).all()
    plt.close(fig_hm)


def test_timecourse_donor_mean_max_and_repeated_interaction_and_global_shared():
    """Verify donor mean/max aggregation, repeated-donor interaction F-test, and global_shared scope."""
    from sctruechat.tl._timecourse import _interaction_f_pvalue

    # 1) Repeated-measures interaction F-test removes donor baseline variance
    rng = np.random.default_rng(123)
    rows = []
    for d in range(8):
        base = rng.normal(5.0, 3.0)  # huge donor baseline offset
        for tp in ("t1", "t2"):
            for grp in ("C", "T"):
                eff = 1.5 if (tp == "t2" and grp == "T") else 0.0
                rows.append(
                    {
                        "donor": f"D{d}",
                        "timepoint": tp,
                        "group": grp,
                        "pathway_score": float(np.expm1(max(base + eff + rng.normal(0, 0.15), 0.1))),
                    }
                )
    df_rep = pd.DataFrame(rows)
    p_fwd = _interaction_f_pvalue(df_rep, ["t1", "t2"], "T")
    p_rev = _interaction_f_pvalue(df_rep, ["t2", "t1"], "T")
    assert p_fwd < 0.001
    assert np.isclose(p_fwd, p_rev, rtol=1e-6)

    # 2) pathway_method="mean" vs "max" vs "sum" + global_shared edge_scope
    adata = _make_timecourse_adata(with_donors=True)
    res_sum = stc.tl.compare_timecourse(
        adata,
        "cell_type",
        "timepoint",
        "group",
        "Ctrl",
        "Treated",
        donor_key="donor",
        pathway_method="cellchat_sum",
        edge_scope="global_shared",
        input="lognorm",
        n_draws=2,
    )
    res_mean = stc.tl.compare_timecourse(
        adata,
        "cell_type",
        "timepoint",
        "group",
        "Ctrl",
        "Treated",
        donor_key="donor",
        pathway_method="mean",
        edge_scope="global_shared",
        input="lognorm",
        n_draws=2,
    )
    res_max = stc.tl.compare_timecourse(
        adata,
        "cell_type",
        "timepoint",
        "group",
        "Ctrl",
        "Treated",
        donor_key="donor",
        pathway_method="max",
        edge_scope="global_shared",
        input="lognorm",
        n_draws=2,
    )
    assert {"n_edges", "mean_edge_control", "mean_edge_treated", "delta_mean_edge"}.issubset(
        res_sum["pathway_summary"].columns
    )
    assert res_mean["pathway_summary"]["pvalue"].notna().any()
    assert res_max["pathway_summary"]["pvalue"].notna().any()


def test_timecourse_donor_celltype_without_lr_edges_and_exact_donor_agg():
    """Cell type passing min_cells with 0 LR edges must not crash; donor agg matches exact values."""
    from sctruechat.tl._pathway import aggregate_donor_values

    # Exact verification of shared donor pathway aggregator
    vals = np.array([[0.2, np.nan], [0.4, np.nan], [0.6, np.nan]])
    assert np.isclose(aggregate_donor_values(vals, "sum")[0], 1.2)
    assert np.isclose(aggregate_donor_values(vals, "mean")[0], 0.4)
    assert np.isclose(aggregate_donor_values(vals, "max")[0], 0.6)
    assert np.isclose(aggregate_donor_values(vals, "noisy_or")[0], 1.0 - 0.8 * 0.6 * 0.4)
    assert np.isnan(aggregate_donor_values(vals, "mean")[1])

    # Add an Erythrocyte cluster with 0 expression of all LR genes -> must not KeyError
    adata = _make_timecourse_adata(with_donors=True)
    n_ery = 12
    ery_rows, ery_obs = [], []
    for tp in ("t0", "t1", "t2"):
        for grp in ("Ctrl", "Treated"):
            for donor in ("D1", "D2", "D3"):
                X_e = np.zeros((n_ery, adata.n_vars), dtype=np.float32)
                X_e[:, -10:] = 1.0  # background only, zero LR genes
                ery_rows.append(X_e)
                ery_obs.extend(
                    [{"cell_type": "Erythrocyte", "timepoint": tp, "group": grp, "donor": donor}] * n_ery
                )
    ad_ery = ad.AnnData(
        X=np.vstack(ery_rows), obs=pd.DataFrame(ery_obs), var=adata.var.copy()
    )
    combined = ad.concat([adata, ad_ery])
    combined.obs_names_make_unique()
    res = stc.tl.compare_timecourse(
        combined,
        "cell_type",
        "timepoint",
        "group",
        "Ctrl",
        "Treated",
        donor_key="donor",
        input="lognorm",
        n_draws=2,
    )
    assert "Erythrocyte" in res["meta"]["cell_types"]
    assert res["meta"]["edge_scope"] == "within_timepoint"
    assert res["pathway_summary"]["pvalue"].notna().any()

    # Empty timecourse schema includes all new summary columns
    from sctruechat.tl._timecourse import _empty_timecourse_tables

    emp = _empty_timecourse_tables()
    assert {"n_edges", "mean_edge_control", "mean_edge_treated", "delta_mean_edge"}.issubset(
        emp["pathway_summary"].columns
    )






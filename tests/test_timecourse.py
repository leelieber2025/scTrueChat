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

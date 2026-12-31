import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

import sctruechat as stc


def test_gene_expression_single_and_split_condition(synthetic_adata):
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    fig1 = stc.pl.gene_expression(ctrl, pathway="TNF", groupby="cell_type")
    assert isinstance(fig1, plt.Figure)
    plt.close(fig1)

    fig2 = stc.pl.gene_expression(
        synthetic_adata, pathway="IL2", groupby="cell_type", condition_key="condition"
    )
    assert isinstance(fig2, plt.Figure)
    plt.close(fig2)


def test_identify_patterns_nmf_and_river_plot(synthetic_adata):
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    stc.tl.communicate(ctrl, groupby="cell_type", resource="sctruechat_human")

    pat = stc.tl.identify_patterns(ctrl, pattern="outgoing", n_patterns=2)
    assert {"cell_patterns", "pathway_patterns"}.issubset(pat.keys())
    assert "patterns_outgoing" in ctrl.uns["sctruechat"]
    # Contributions per cell type sum to ~1
    ct_sums = pat["cell_patterns"].groupby("cell_type")["contribution"].sum()
    assert np.allclose(ct_sums.to_numpy(), 1.0, atol=1e-5)

    ax = stc.pl.river_plot(ctrl, pattern="outgoing", cutoff=0.1)
    assert isinstance(ax, plt.Axes)
    plt.close(ax.figure)


def test_compare_multi_conditions_3_groups_and_plot(synthetic_adata):
    # Create a 3-condition dataset: ctrl, mild, stim
    c1 = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    c2 = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    c3 = synthetic_adata[synthetic_adata.obs["condition"] == "stim"].copy()
    c1.obs["stage"] = "Healthy"
    c2.obs["stage"] = "Mild"
    c3.obs["stage"] = "Severe"
    c2.X = (c2.X * 1.5).tocsr()
    adata3 = ad.concat([c1, c2, c3], merge="same")

    res = stc.tl.compare_multi_conditions(
        adata3,
        groupby="cell_type",
        condition_key="stage",
        conditions=["Healthy", "Mild", "Severe"],
        resource="sctruechat_human",
    )
    assert set(res.keys()) == {"lr", "pathway", "summary"}
    assert list(res["summary"]["condition"]) == ["Healthy", "Mild", "Severe"]

    fig1 = stc.pl.multi_info_flow(res, stacked=True)
    assert isinstance(fig1, plt.Figure)
    plt.close(fig1)

    fig2 = stc.pl.multi_info_flow(res, sources="Mono", targets=["T_cell", "Mono"], stacked=False)
    assert isinstance(fig2, plt.Figure)
    plt.close(fig2)


def test_spatial_network_2d_and_3d():
    rng = np.random.default_rng(12)
    n = 90
    genes = ["TNF", "TNFRSF1A", "IL2", "IL2RA", "IL2RB", "IL2RG"] + [f"BG_{i}" for i in range(20)]
    X = rng.exponential(0.2, size=(n, len(genes))).astype(np.float32)
    X[:30, 0] = 3.0
    X[30:, 1] = 2.5
    obs = pd.DataFrame({"ct": ["A"] * 30 + ["B"] * 30 + ["C"] * 30})
    adata = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))

    # 3D spatial coordinates
    coords_3d = np.vstack(
        [
            rng.uniform([0, 0, 0], [5, 5, 5], size=(30, 3)),
            rng.uniform([3, 3, 3], [8, 8, 8], size=(30, 3)),
            rng.uniform([6, 6, 6], [11, 11, 11], size=(30, 3)),
        ]
    )
    adata.obsm["spatial"] = coords_3d
    stc.tl.communicate(adata, groupby="ct", resource="sctruechat_human", spatial_key="spatial")

    ax_3d_net = stc.pl.spatial_network(adata, spatial_key="spatial")
    assert isinstance(ax_3d_net, plt.Axes)
    plt.close(ax_3d_net.figure)

    fig_3d_sig = stc.pl.spatial_signal(adata, interaction="TNF_TNFRSF1A", groupby="ct", spatial_key="spatial")
    assert isinstance(fig_3d_sig, plt.Figure)
    plt.close(fig_3d_sig)

    # 2D spatial network with sources/targets subset
    adata.obsm["spatial_2d"] = coords_3d[:, :2]
    ax_2d_net = stc.pl.spatial_network(
        adata, spatial_key="spatial_2d", sources="A", targets=["B", "C"]
    )
    assert isinstance(ax_2d_net, plt.Axes)
    plt.close(ax_2d_net.figure)

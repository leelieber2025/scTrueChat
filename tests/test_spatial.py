import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctruechat as stc


def _make_spatial_adata(scale: float = 1.0) -> ad.AnnData:
    """Three cell types on 2D tissue: A & B co-localized on the left, C isolated far right."""
    rng = np.random.default_rng(7)
    n_each = 40
    # A and B are intermixed in [0, 10] x [0, 10]; C is isolated in [100, 110] x [0, 10]
    coords_a = rng.uniform(0.0, 10.0, size=(n_each, 2))
    coords_b = rng.uniform(0.0, 10.0, size=(n_each, 2))
    coords_c = rng.uniform([100.0, 0.0], [110.0, 10.0], size=(n_each, 2))
    coords = np.vstack([coords_a, coords_b, coords_c]) * scale

    genes = ["TNF", "TNFRSF1A", "CD40LG", "CD40"] + [f"BG_{i}" for i in range(50)]
    X = rng.exponential(0.15, size=(3 * n_each, len(genes))).astype(np.float32)
    X[n_each:, 0] = 0.0          # Only A expresses TNF
    X[:n_each, 0] = 3.0          # A expresses TNF (Secreted)
    X[n_each:, 1] = 2.5          # Both B and C express TNFRSF1A equally
    X[n_each:, 2] = 0.0          # Only A expresses CD40LG
    X[:n_each, 2] = 3.0          # A expresses CD40LG (Cell-Cell Contact)
    X[n_each:, 3] = 2.5          # Both B and C express CD40 equally

    obs = pd.DataFrame({"ct": ["A"] * n_each + ["B"] * n_each + ["C"] * n_each})
    adata = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
    adata.obsm["spatial"] = coords
    return adata


def test_spatial_blocks_distant_and_is_scale_invariant():
    ad1 = _make_spatial_adata(scale=1.0)
    ad1000 = _make_spatial_adata(scale=1000.0)

    lr1 = stc.tl.communicate(
        ad1, groupby="ct", resource="sctruechat_human", spatial_key="spatial", spatial_range="auto"
    )
    lr1000 = stc.tl.communicate(
        ad1000, groupby="ct", resource="sctruechat_human", spatial_key="spatial", spatial_range="auto"
    )

    assert {"spatial_weight", "spatial_ortho_score"}.issubset(lr1.columns)

    # A -> B (co-localized) must strongly beat A -> C (spatially isolated -> weight 0)
    ab = lr1[(lr1["source"] == "A") & (lr1["target"] == "B") & (lr1["ligand"] == "TNF")].iloc[0]
    ac = lr1[(lr1["source"] == "A") & (lr1["target"] == "C") & (lr1["ligand"] == "TNF")].iloc[0]
    assert ab["spatial_weight"] > 0.5
    assert ac["spatial_weight"] == 0.0
    assert ab["spatial_ortho_score"] > ac["spatial_ortho_score"]

    # Auto range is strictly invariant to coordinate rescaling (e.g., mm -> um)
    ab_1000 = lr1000[(lr1000["source"] == "A") & (lr1000["target"] == "B") & (lr1000["ligand"] == "TNF")].iloc[0]
    assert np.isclose(ab["spatial_weight"], ab_1000["spatial_weight"], atol=1e-6)


def test_spatial_abundance_invariance_under_random_mixing():
    """Randomly mixed Big (200) and Small (40) cell types must get ~0.5 spatial_weight."""
    rng = np.random.default_rng(11)
    n_big, n_small = 200, 40
    coords = rng.uniform(0.0, 20.0, size=(n_big + n_small, 2))
    genes = ["TNF", "TNFRSF1A"] + [f"BG_{i}" for i in range(20)]
    X = rng.exponential(0.2, size=(n_big + n_small, len(genes))).astype(np.float32)
    X[:, 0] = 2.0
    X[:, 1] = 2.0
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"ct": ["Big"] * n_big + ["Small"] * n_small}),
        var=pd.DataFrame(index=genes),
    )
    adata.obsm["spatial"] = coords
    res = pd.DataFrame({"ligand": ["TNF"], "receptor": ["TNFRSF1A"], "pathway_name": ["TNF"]})
    lr = stc.tl.communicate(adata, groupby="ct", resource=res, spatial_key="spatial", pathway_method=None)

    big_t = lr[(lr["source"] == "Big") & (lr["target"] == "Big")].iloc[0]["spatial_weight"]
    small_t = lr[(lr["source"] == "Big") & (lr["target"] == "Small")].iloc[0]["spatial_weight"]
    assert abs(big_t - small_t) < 0.12


def test_spatial_local_scores_and_plot():
    adata = _make_spatial_adata(scale=1.0)
    local = stc.tl.spatial_local_scores(adata, interaction="TNF_TNFRSF1A", spatial_key="spatial")
    assert {"sending_score", "receiving_score", "local_score"}.issubset(local.columns)
    # Isolated C cells should have zero receiving_score while co-localized B cells have positive receiving_score
    b_mask = adata.obs["ct"].to_numpy() == "B"
    c_mask = adata.obs["ct"].to_numpy() == "C"
    assert local.loc[b_mask, "receiving_score"].mean() > 0.5
    assert local.loc[c_mask, "receiving_score"].mean() == 0.0

    fig = stc.pl.spatial_signal(adata, interaction="TNF_TNFRSF1A", groupby="ct", spatial_key="spatial")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.fixture
def spatial_result():
    adata = _make_spatial_adata()
    stc.tl.communicate(adata, groupby="ct", spatial_key="spatial")
    yield adata
    plt.close("all")


@pytest.mark.parametrize(
    "plot",
    [
        lambda a: stc.pl.spatial_cells(a, "ct"),
        lambda a: stc.pl.spatial_cells(a, "ct", highlight=["A"], spot_size=5),
        lambda a: stc.pl.spatial_network(a),
        lambda a: stc.pl.spatial_network(a, pathway="TNF", top_edges=None),
        lambda a: stc.pl.spatial_feature(a, ["TNF", "CD40", "BG_1", "BG_2", "BG_3"]),
        lambda a: stc.pl.spatial_coexpression(a, "TNF_TNFRSF1A", cutoff=1.0),
        lambda a: stc.pl.spatial_signal(a, "TNF_TNFRSF1A", score="receiving"),
    ],
)
def test_spatial_plots_render(spatial_result, plot):
    out = plot(spatial_result)
    (out if isinstance(out, plt.Figure) else out.figure).canvas.draw()


def test_lr_plots_drop_spatially_blocked_pairs(spatial_result):
    fig = stc.pl.dotplot(spatial_result, sources=["A"], pathways="TNF")
    receivers = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert "B" in receivers and "C" not in receivers

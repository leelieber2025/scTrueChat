import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctruechat as stc


@pytest.mark.parametrize("receptor", ["R1", "R1_R2"])
def test_repeated_sections_preserve_spatial_scores_across_rank_scopes(receptor):
    """Duplicating an identical section must preserve single-section spatial scores."""
    section = ad.AnnData(
        X=np.tile([2.0, 3.0, 4.0, 0.1], (20, 1)),
        obs=pd.DataFrame({"ct": ["A"] * 10 + ["B"] * 10}, index=[f"c{i}" for i in range(20)]),
        var=pd.DataFrame(index=["L", "R1", "R2", "BG"]),
    )
    section.obsm["spatial"] = np.column_stack([np.arange(20), np.zeros(20)])
    repeated = ad.concat({"s1": section, "s2": section}, label="section", index_unique="-")
    resource = pd.DataFrame({"ligand": ["L"], "receptor": [receptor], "pathway_name": ["P"]})
    kwargs = dict(
        groupby="ct", resource=resource, input="lognorm", use_cofactors=False,
        spatial_key="spatial", spatial_range=100.0, min_cells_section=10, key_added=None,
    )
    expected = stc.tl.communicate(section, **kwargs).set_index(["source", "target"]).sort_index()
    for scope in ("interaction", "global"):
        actual = stc.tl.communicate(
            repeated, sample_key="section", rank_scope=scope, **kwargs
        ).set_index(["source", "target"]).sort_index()
        np.testing.assert_allclose(actual["spatial_score"], expected["spatial_score"])
        np.testing.assert_array_equal(actual["n_samples_detected"], 2)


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

    assert {"spatial_weight", "spatial_score"}.issubset(lr1.columns)

    # A -> B (co-localized) must strongly beat A -> C (spatially isolated -> weight 0)
    ab = lr1[(lr1["source"] == "A") & (lr1["target"] == "B") & (lr1["ligand"] == "TNF")].iloc[0]
    ac = lr1[(lr1["source"] == "A") & (lr1["target"] == "C") & (lr1["ligand"] == "TNF")].iloc[0]
    assert ab["spatial_weight"] > 0.5
    assert ac["spatial_weight"] == 0.0
    assert ab["spatial_score"] > ac["spatial_score"]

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


def test_no_cross_section_expression_leakage():
    """Complementary expression in two different sections must yield spatial_score == 0."""
    rng = np.random.default_rng(42)
    n = 20
    genes = ["L1", "R1", *[f"BG{i}" for i in range(30)]]
    # Section 1: A expresses L1=4, B expresses R1=0
    X1 = rng.exponential(0.1, size=(2 * n, len(genes))).astype(np.float32)
    X1[:, 0] = 0.0
    X1[:, 1] = 0.0
    X1[:n, 0] = 4.0
    # Section 2: A expresses L1=0, B expresses R1=4
    X2 = rng.exponential(0.1, size=(2 * n, len(genes))).astype(np.float32)
    X2[:, 0] = 0.0
    X2[:, 1] = 0.0
    X2[n:, 1] = 4.0

    coords = np.vstack([rng.uniform(0, 5, (2 * n, 2)), rng.uniform(0, 5, (2 * n, 2))])
    obs = pd.DataFrame(
        {
            "ct": (["A"] * n + ["B"] * n) * 2,
            "section": ["S1"] * (2 * n) + ["S2"] * (2 * n),
        }
    )
    adata = ad.AnnData(X=sp.csr_matrix(np.vstack([X1, X2])), obs=obs, var=pd.DataFrame(index=genes))
    adata.obsm["spatial"] = coords
    res = pd.DataFrame({"ligand": ["L1"], "receptor": ["R1"], "pathway_name": ["P1"]})

    lr = stc.tl.communicate(
        adata,
        groupby="ct",
        resource=res,
        spatial_key="spatial",
        sample_key="section",
        spatial_aggregation="per_sample",
        pathway_method=None,
        input="lognorm",
    )
    ab = lr[(lr["source"] == "A") & (lr["target"] == "B")].iloc[0]
    assert ab["spatial_score"] == 0.0
    assert ab["n_samples_present"] == 2
    assert ab["n_samples_detected"] == 0


def test_per_section_auto_radius_and_rigid_invariance():
    """Sections with 10x different spacing both get valid radii; rigid transforms leave scores invariant."""
    # Section A: 100 spots on 10x10 grid with spacing 1; Section B: 20 spots on 5x4 grid with spacing 10
    gx1, gy1 = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
    pts1 = np.column_stack([gx1.ravel(), gy1.ravel()])
    gx2, gy2 = np.meshgrid(np.arange(5, dtype=float) * 10.0, np.arange(4, dtype=float) * 10.0)
    pts2 = np.column_stack([gx2.ravel(), gy2.ravel()])
    coords = np.vstack([pts1, pts2])

    rng = np.random.default_rng(19)
    n_tot = len(coords)
    genes = ["L1", "R1", *[f"BG{i}" for i in range(20)]]
    X = rng.exponential(0.5, size=(n_tot, len(genes))).astype(np.float32)
    X[:, 0] += 1.5
    X[:, 1] += 1.5
    obs = pd.DataFrame(
        {
            "ct": ["A" if i % 2 == 0 else "B" for i in range(n_tot)],
            "section": ["secA"] * len(pts1) + ["secB"] * len(pts2),
        }
    )
    adata = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
    adata.obsm["spatial"] = coords
    res = pd.DataFrame({"ligand": ["L1"], "receptor": ["R1"], "pathway_name": ["P1"]})

    lr = stc.tl.communicate(
        adata,
        groupby="ct",
        resource=res,
        spatial_key="spatial",
        sample_key="section",
        min_cells_section=10,
        pathway_method=None,
        input="lognorm",
    )
    ranges = adata.uns["sctruechat"]["params"]["spatial_ranges"]
    assert np.isclose(ranges["secA"]["contact_range"], 1.8, atol=1e-6)
    assert np.isclose(ranges["secB"]["contact_range"], 18.0, atol=1e-6)
    assert (lr["n_samples_detected"] == 2).all()

    # Translation + rotation invariance on continuous coordinates (avoids exact grid-boundary ties)
    ad_cont = _make_spatial_adata(scale=1.0)
    lr_c = stc.tl.communicate(
        ad_cont, groupby="ct", resource="sctruechat_human", spatial_key="spatial", pathway_method=None
    )
    ad_rot = ad_cont.copy()
    theta = np.pi / 3
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    ad_rot.obsm["spatial"] = ad_cont.obsm["spatial"] @ rot.T + np.array([500.0, -300.0])
    lr_rot = stc.tl.communicate(
        ad_rot, groupby="ct", resource="sctruechat_human", spatial_key="spatial", pathway_method=None
    )
    key = ["source", "target", "interaction_name"]
    assert np.allclose(
        lr_c.sort_values(key)["spatial_score"].to_numpy(),
        lr_rot.sort_values(key)["spatial_score"].to_numpy(),
        atol=1e-6,
    )

    # spatial_local_scores also uses per-section auto radius (secB gets positive local scores)
    local = stc.tl.spatial_local_scores(
        adata, interaction="L1_R1", resource=res, spatial_key="spatial", sample_key="section", input="lognorm"
    )
    assert local.loc[adata.obs["section"].to_numpy() == "secB", "local_score"].max() > 0

    # Empty per-sample spatial result preserves n_samples_present / n_samples_detected columns
    ad_zero = adata.copy()
    ad_zero.X = sp.csr_matrix(np.zeros(ad_zero.shape, dtype=np.float32))
    empty_lr = stc.tl.communicate(
        ad_zero,
        groupby="ct",
        resource=res,
        spatial_key="spatial",
        sample_key="section",
        pathway_method=None,
        input="lognorm",
    )
    assert empty_lr.empty
    assert {
        "spatial_weight",
        "spatial_score",
        "n_samples_present",
        "n_samples_detected",
        "spatial_status",
    }.issubset(empty_lr.columns)

    # Single-section with sample_key also emits consistent sample-level columns
    ad_one = adata[adata.obs["section"] == "secA"].copy()
    lr_one = stc.tl.communicate(
        ad_one,
        groupby="ct",
        resource=res,
        spatial_key="spatial",
        sample_key="section",
        pathway_method=None,
        input="lognorm",
    )
    assert {"n_samples_present", "n_samples_detected", "spatial_status"}.issubset(lr_one.columns)
    assert (lr_one["n_samples_present"] == 1).all()

    # Zero eligible sections for A<->B (S1 has 20 A + 2 B; S2 has 2 A + 20 B) -> insufficient_samples
    X_z = rng.exponential(0.5, size=(44, len(genes))).astype(np.float32)
    X_z[:, :2] += 2.0
    obs_z = pd.DataFrame(
        {
            "ct": ["A"] * 20 + ["B"] * 2 + ["A"] * 2 + ["B"] * 20,
            "section": ["S1"] * 22 + ["S2"] * 22,
        }
    )
    ad_insuff = ad.AnnData(X=sp.csr_matrix(X_z), obs=obs_z, var=pd.DataFrame(index=genes))
    ad_insuff.obsm["spatial"] = rng.uniform(0, 5, size=(44, 2))
    lr_insuff = stc.tl.communicate(
        ad_insuff,
        groupby="ct",
        resource=res,
        spatial_key="spatial",
        sample_key="section",
        min_cells=5,
        pathway_method=None,
        input="lognorm",
    )
    ab_in = lr_insuff[(lr_insuff["source"] == "A") & (lr_insuff["target"] == "B")].iloc[0]
    assert ab_in["n_samples_present"] == 0
    assert ab_in["spatial_status"] == "insufficient_samples"



import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctruechat as stc

LR = pd.DataFrame({"ligand": ["LIG"], "receptor": ["REC"], "pathway_name": ["PW"]})


def _adata(expr: np.ndarray, cell_type, **obs) -> ad.AnnData:
    """Fixed LIG / REC expression plus random background genes."""
    noise = np.random.default_rng(0).exponential(0.2, size=(len(expr), 50))
    genes = ["LIG", "REC", *(f"BG{i}" for i in range(50))]
    obs = pd.DataFrame({"ct": cell_type, **obs}, index=[f"c{i}" for i in range(len(expr))])
    return ad.AnnData(sp.csr_matrix(np.hstack([expr, noise])), obs, pd.DataFrame(index=genes))


def test_more_cells_do_not_look_like_more_signaling():
    rng = np.random.default_rng(3)
    n, n_pairs = 1500, 40
    genes = [f"{k}{i}" for i in range(n_pairs) for k in "LR"]
    X = rng.exponential(1.0, (n, 2 * n_pairs)) * (rng.random((n, 2 * n_pairs)) < 0.01)
    obs = pd.DataFrame(
        {"ct": rng.choice(list("ABC"), n), "cond": np.where(rng.random(n) < 0.15, "a", "b")},
        index=[f"c{i}" for i in range(n)],
    )
    adata = ad.AnnData(sp.csr_matrix(X), obs, pd.DataFrame(index=genes))
    resource = pd.DataFrame(
        {"ligand": genes[::2], "receptor": genes[1::2], "pathway_name": genes[::2]}
    )
    lr = stc.tl.compare_conditions(adata, "ct", "cond", "a", "b", resource)["lr"]
    assert 0.8 < lr["detection_b"].sum() / lr["detection_a"].sum() < 1.25
    assert 0.8 < lr["ortho_score_b"].sum() / lr["ortho_score_a"].sum() < 1.25


def test_sparse_receptor_is_kept_and_its_increase_detected():
    ct = np.tile(np.repeat(["A", "B"], 200), 2)
    cond = np.repeat(["a", "b"], 400)
    expr = np.zeros((800, 2))
    expr[ct == "A", 0] = 1.0
    expr[np.flatnonzero((ct == "B") & (cond == "a"))[:2], 1] = 2.0  # 1% of cells
    expr[np.flatnonzero((ct == "B") & (cond == "b"))[:8], 1] = 2.0  # 4% of cells
    lr = stc.tl.compare_conditions(_adata(expr, ct, cond=cond), "ct", "cond", "a", "b", LR)["lr"]
    row = lr.set_index(["source", "target"]).loc[("A", "B")]
    assert row["ortho_score_a"] > 0
    assert row["delta_ortho"] > 0 and row["delta_cdf"] > 0


def test_global_upregulation_is_not_ranked_away():
    ct = np.tile(np.repeat(["A", "B", "C"], 20), 2)
    cond = np.repeat(["a", "b"], 60)
    expr = np.column_stack(
        [np.where(cond == "b", 3.0, 1.0), pd.Series(ct).map({"A": 0.3, "B": 0.6, "C": 0.9})]
    )
    diff = stc.tl.compare_conditions(_adata(expr, ct, cond=cond), "ct", "cond", "a", "b", LR)
    assert (diff["lr"]["delta_ortho"] > 0).all()
    assert (diff["pathway"]["delta_pathway"] > 0).all()


@pytest.mark.parametrize("silent_gene", [0, 1])
def test_multi_condition_silent_edges_have_zero_ortho_score(silent_gene):
    ct = np.tile(np.repeat(["A", "B"], 10), 3)
    cond = np.repeat(["active", "silent", "partial"], 20)
    expr = np.tile([2.0, 3.0], (len(ct), 1))
    expr[cond == "silent", silent_gene] = 0.0
    expr[(cond == "partial") & (ct == "A"), silent_gene] = 0.0
    lr = stc.tl.compare_multi_conditions(
        _adata(expr, ct, cond=cond), "ct", "cond", resource=LR,
        input="lognorm", use_cofactors=False,
    )["lr"]
    silent = (lr["natmi_spec"] == 0) | (lr["scseq_cdf"] == 0)
    assert silent.any() and (~silent).any()
    assert (lr.loc[silent, "ortho_score"] == 0).all()
    assert (lr.loc[~silent, "ortho_score"] > 0).all()
    assert (lr.loc[lr["condition"] == "silent", "ortho_score"] == 0).all()


@pytest.fixture
def donor_adata():
    ct = np.tile(np.repeat(["A", "B", "C"], 10), 12)
    donor = np.repeat([f"d{i}" for i in range(12)], 30)
    cond = np.repeat(["a", "b"], 180)
    expr = np.random.default_rng(1).normal(1, 0.1, (360, 2)).clip(0)
    adata = _adata(expr, ct, cond=cond, donor=donor)
    lost = (adata.obs["ct"] == "C") & adata.obs["donor"].isin([f"d{i}" for i in range(6, 11)])
    return adata[~lost].copy()


def test_unmeasured_cell_types_are_missing_not_zero(donor_adata):
    diff = stc.tl.compare_conditions(donor_adata, "ct", "cond", "a", "b", LR, donor_key="donor")
    for table in diff.values():
        with_c = (table["source"] == "C") | (table["target"] == "C")
        assert table.loc[with_c, ["pvalue", "fdr"]].isna().all(axis=None)
        assert table.loc[~with_c, ["pvalue", "fdr"]].notna().all(axis=None)


def test_paired_donor_test_finds_consistent_change():
    ct = np.tile(np.repeat(["A", "B"], 10), 12)
    donor = np.tile(np.repeat([f"d{i}" for i in range(6)], 20), 2)
    cond = np.repeat(["a", "b"], 120)
    expr = np.random.default_rng(1).normal(1, 0.05, (240, 2)) + (cond == "b")[:, None]
    adata = _adata(expr, ct, cond=cond, donor=donor)
    lr = stc.tl.compare_conditions(adata, "ct", "cond", "a", "b", LR, donor_key="donor")["lr"]
    assert (lr["pvalue"] < 1e-4).all()
    assert (lr["fdr"] < 1e-4).all()


def test_few_cells_warn_and_pathway_method_none(donor_adata):
    drop = donor_adata.obs_names[
        ((donor_adata.obs["ct"] == "B") & (donor_adata.obs["cond"] == "a")).to_numpy()
    ][3:]
    adata = donor_adata[~donor_adata.obs_names.isin(drop)].copy()
    with pytest.warns(UserWarning, match=r"B \(3 vs\. 60\)"):
        diff = stc.tl.compare_conditions(adata, "ct", "cond", "a", "b", LR, pathway_method=None)
    assert set(diff) == {"lr"}


def test_spatial_weights_reach_pathways_and_cascades():
    rng = np.random.default_rng(0)
    ct = np.repeat(["A", "B", "C"], 30)
    adata = _adata(rng.uniform(0.5, 1.5, (90, 2)), ct)
    adata.obsm["spatial"] = rng.uniform(0, 10, (90, 2)) + 1000 * (ct == "C")[:, None]
    resource = pd.DataFrame({"ligand": ["LIG", "BG0"], "receptor": ["REC", "BG1"]})
    stc.tl.communicate(adata, "ct", resource, spatial_key="spatial")
    stored = adata.uns["sctruechat"]["pathway_res"].copy()
    pd.testing.assert_frame_equal(stc.tl.aggregate_pathways(adata), stored)

    prior = pd.DataFrame({"primary_ligand": ["LIG"], "relay_ligand": ["BG0"]})
    paths = stc.tl.infer_cascades(adata, relay_prior=prior, min_hop_score=0.01)["paths"]
    is_c = paths[["source", "mediator", "target"]] == "C"
    assert len(paths) and (is_c.all(axis=1) | ~is_c.any(axis=1)).all()


@pytest.mark.parametrize("species", ["human", "mouse"])
def test_resource_uses_the_named_genes(species):
    res = stc.db.load_resource(f"cellchat_{species}").set_index("interaction_name")
    calcrl = res[res["receptor"].str.upper().str.contains("CALCRL")]
    assert all("CALCRL" in {g.upper() for g in genes} for genes in calcrl["receptor_subunits"])
    if species == "human":
        assert res.loc["CXCL8_CXCR1", "ligand_subunits"] == ("CXCL8",)


def _tissue(n, seed):
    """Cell types A and B on opposite sides, C everywhere."""
    rng = np.random.default_rng(seed)
    ct = np.array(list("ABC"))[np.arange(n) % 3]
    adata = _adata(rng.uniform(0.5, 1.5, (n, 2)), ct)
    xy = rng.uniform(0, 100, (n, 2))
    xy[ct == "A", 0] *= 0.55
    xy[ct == "B", 0] = 100 - 0.55 * xy[ct == "B", 0]
    adata.obsm["spatial"] = xy
    return adata


def test_overlapping_sections_are_not_neighbors():
    one = _tissue(300, 0)
    two = ad.concat({"s1": one, "s2": one}, label="section", index_unique="-")

    def weights(adata, **kwargs):
        lr = stc.tl.communicate(
            adata, "ct", LR, spatial_key="spatial", spatial_range=8.0, key_added=None, **kwargs
        )
        return lr.set_index(["source", "target"])["spatial_weight"].sort_index()

    expected = weights(one)
    pd.testing.assert_series_equal(weights(two, sample_key="section"), expected)
    assert not np.allclose(weights(two), expected)

    kwargs = dict(resource=LR.assign(interaction_name="LIG_REC"), radius=8.0)
    local = stc.tl.spatial_local_scores(two, "LIG_REC", sample_key="section", **kwargs)
    single = stc.tl.spatial_local_scores(one, "LIG_REC", **kwargs)
    np.testing.assert_allclose(local["local_score"], np.tile(single["local_score"], 2))


def test_sections_with_different_cell_types_are_not_enriched():
    """Randomly mixed cells have weight 0.5, also if the sections differ in composition."""
    rng = np.random.default_rng(0)
    n = 4000
    section = np.repeat(["s1", "s2"], n // 2)
    ct = np.where(
        section == "s1", rng.choice(list("AB"), n), rng.choice(list("ACD"), n, p=[0.1, 0.45, 0.45])
    )
    adata = _adata(rng.uniform(0.5, 1.5, (n, 2)), ct, section=section)
    adata.obsm["spatial"] = rng.uniform(0, 100, (n, 2))
    lr = stc.tl.communicate(
        adata, "ct", LR, spatial_key="spatial", spatial_range=8.0, sample_key="section"
    )
    weight = lr.set_index(["source", "target"])["spatial_weight"]
    assert weight[("A", "B")] == pytest.approx(0.5, abs=0.03)
    assert weight[("C", "D")] == pytest.approx(0.5, abs=0.03)
    assert weight[("B", "C")] == 0


def test_local_scores_use_cofactors():
    resource = stc.db.load_resource("cellchat_human")
    cofactors = stc.db.load_cofactors("human")
    row = resource[resource["antagonist"].isin(list(cofactors))].iloc[0]
    antagonist = cofactors[row["antagonist"]][0]
    genes = sorted({*row["ligand_subunits"], *row["receptor_subunits"], antagonist})
    obs = pd.DataFrame(index=[f"c{i}" for i in range(20)])
    adata = ad.AnnData(np.ones((20, len(genes))), obs, pd.DataFrame(index=genes))
    adata.obsm["spatial"] = np.random.default_rng(0).uniform(0, 1, (20, 2))
    name = row["interaction_name"]
    kwargs = dict(resource="cellchat_human", radius=2.0)
    with_cofactors = stc.tl.spatial_local_scores(adata, name, **kwargs)
    without = stc.tl.spatial_local_scores(adata, name, use_cofactors=False, **kwargs)
    np.testing.assert_allclose(with_cofactors["ligand_expr"], without["ligand_expr"] / 2)


def test_data_driven_cascades_need_a_stronger_first_hop():
    lr = pd.DataFrame(
        {
            "source": ["S", "S", "M"],
            "target": ["M", "M", "T"],
            "ligand": ["L1", "L1b", "L2"],
            "pathway_name": ["P1", "P1b", "P2"],
            "natmi_spec": 0.4,
        }
    )
    diff = lr.assign(
        delta_spec=[0.2, -0.2, 0.0],
        log2fc_ligand=[0.0, 0.0, 2.0],
        delta_cdf=[0.1, 0.1, -0.1],
        composition=["shared", "shared", "shared"],
    )
    paths = stc.tl.infer_cascades(lr, diff_lr=diff)["paths"]
    assert paths[["primary_ligand", "relay_ligand"]].to_numpy().tolist() == [["L1", "L2"]]

    # Condition-specific (b_only) composition edges are excluded by default
    diff_comp = diff.assign(composition=["b_only", "shared", "shared"])
    assert stc.tl.infer_cascades(lr, diff_lr=diff_comp)["paths"].empty
    assert not stc.tl.infer_cascades(lr, diff_lr=diff_comp, include_condition_specific=True)["paths"].empty


def test_permutation_pvalues_match_a_direct_computation():
    rng = np.random.default_rng(0)
    ct = np.repeat(["A", "B", "C"], [30, 20, 10])
    expr = rng.exponential(1.0, (60, 2)) * (rng.random((60, 2)) < 0.5)
    adata = _adata(expr, ct)
    lr = stc.tl.communicate(adata, "ct", LR, n_perms=70, seed=4)
    draws = np.random.default_rng(4)
    codes = np.repeat([0, 1, 2], [30, 20, 10])
    count = np.zeros((3, 3))
    observed = np.array([expr[codes == c].mean(axis=0) for c in range(3)])
    for _ in range(70):
        perm = draws.permutation(codes)
        m = np.array([expr[perm == c].mean(axis=0) for c in range(3)])
        count += m[:, [0]] + m[:, 1] >= observed[:, [0]] + observed[:, 1] - 1e-9
    expected = (count + 1) / 71
    rows = lr["source"].map("ABC".index), lr["target"].map("ABC".index)
    np.testing.assert_allclose(lr["pvalue"], expected[rows])

def test_decoy_receptors_are_not_productive_receptors():
    """IL1R2, IL13RA2, the ACKRs and TNFRSF11B scavenge their ligand instead of signaling."""
    decoys = {"IL1R2", "IL13RA2", "ACKR1", "ACKR2", "ACKR3", "ACKR4", "TNFRSF11B"}
    resource = stc.db.load_resource("sctruechat_human")
    receptors = {s for r in resource["receptor"].astype(str) for s in r.split("_")}
    assert not (receptors & decoys)

    cofactors = stc.db.load_cofactors("human")
    groups = set(resource["co_I_receptor"].dropna().astype(str)) - {""}
    assert groups <= set(cofactors)
    assert "IL1R2" in cofactors["IL1 decoy receptor"]
    il1 = resource[resource["ligand"] == "IL1B"]
    assert (il1["co_I_receptor"] == "IL1 decoy receptor").all()


def test_decoy_receptor_lowers_the_score():
    """A cell type that carries the decoy is scored as receiving less of the ligand."""
    genes = ["IL1B", "IL1R1", "IL1RAP", "IL1R2"]
    counts = np.zeros((60, len(genes)), dtype=np.float32)
    counts[:, 0] = 3.0          # every cell makes the ligand
    counts[:, 1:3] = 3.0        # and carries the receptor
    counts[40:, 3] = 5.0        # one cell type also carries the decoy
    obs = pd.DataFrame({"ct": ["sender"] * 20 + ["plain"] * 20 + ["decoy"] * 20})
    adata = ad.AnnData(counts, obs, pd.DataFrame(index=genes))
    lr = stc.tl.communicate(adata, "ct", "sctruechat_human", key_added=None, pathway_method=None)
    il1 = lr[(lr["ligand"] == "IL1B") & (lr["source"] == "sender")].set_index("target")
    assert il1.loc["decoy", "natmi_spec"] < il1.loc["plain", "natmi_spec"]

@pytest.mark.parametrize("source", ["X", "counts", "layer", "raw"])
def test_duplicate_genes_rejected_in_selected_matrix(source):
    from sctruechat.tl._expression import resolve_expression_matrix

    adata = ad.AnnData(np.ones((10, 3)), var=pd.DataFrame(index=["L", "L", "R"]))
    kwargs = {}
    if source == "counts":
        adata.layers["counts"] = adata.X.copy()
    elif source == "layer":
        adata.layers["expression"] = adata.X.copy()
        kwargs["layer"] = "expression"
    elif source == "raw":
        adata.raw = adata.copy()
        adata.var_names = ["L1", "L2", "R"]
        kwargs["use_raw"] = True
    with pytest.raises(ValueError, match="duplicate gene names"):
        resolve_expression_matrix(adata, **kwargs)


def test_unique_raw_usable_when_x_has_duplicate_genes():
    from sctruechat.tl._expression import resolve_expression_matrix

    adata = ad.AnnData(np.ones((10, 3)), var=pd.DataFrame(index=["L1", "L2", "R"]))
    adata.raw = adata.copy()
    adata.var_names = ["L", "L", "R"]
    _, names, _ = resolve_expression_matrix(adata, use_raw=True)
    assert names.tolist() == ["L1", "L2", "R"]

@pytest.mark.parametrize("input_mode", ["counts", "lognorm", "auto"])
@pytest.mark.parametrize("use_counts_layer", [False, True])
def test_duplicate_sparse_coordinates_match_dense(input_mode, use_counts_layer):
    from sctruechat.tl._expression import resolve_expression_matrix

    matrix = sp.csr_matrix(
        (np.tile([1., 2., 3.], 10), np.tile([0, 0, 1], 10), np.arange(0, 31, 3)),
        shape=(10, 2),
    )
    sparse = ad.AnnData(matrix.copy())
    dense = ad.AnnData(matrix.toarray())
    if use_counts_layer:
        sparse.layers["counts"] = matrix.copy()
        dense.layers["counts"] = matrix.toarray()
    actual, _, _ = resolve_expression_matrix(sparse, input=input_mode)
    expected, _, _ = resolve_expression_matrix(dense, input=input_mode)
    np.testing.assert_allclose(actual.toarray(), expected)
    assert sparse.X.nnz == 30  # Analysis must not mutate the input representation.

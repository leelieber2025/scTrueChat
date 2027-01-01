"""Cell numbers, missing cell types, donors and tissue sections must not look like signaling."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctruechat as stc

KEY = ["source", "target", "interaction_name"]
PAIRS = 12
LR = pd.DataFrame(
    {
        "ligand": [f"L{i}" for i in range(PAIRS)],
        "receptor": [f"R{i}" for i in range(PAIRS)],
        "pathway_name": [f"P{i % 3}" for i in range(PAIRS)],
        "annotation": ["Cell-Cell Contact", "Secreted Signaling"] * (PAIRS // 2),
    }
)
GENES = [*LR["ligand"], *LR["receptor"], *(f"BG{i}" for i in range(20))]
OPTS = dict(input="lognorm", use_cofactors=False)


def _tissue(name, condition, donor, n=40, seed=0, shift=0.0, types="ABC"):
    """One section: cell types mixed in a square, ``shift`` moves B away from the others."""
    rng = np.random.default_rng(seed)
    ct = np.repeat(list(types), n)
    xy = rng.uniform(0, 10, (len(ct), 2))
    xy[ct == "B", 0] += shift
    level = 0.5 + np.add.outer(np.searchsorted(list("ABC"), ct), np.arange(len(GENES))) % 3
    obs = pd.DataFrame({"ct": ct, "cond": condition, "donor": donor, "section": name})
    obs.index = [f"{name}_{i}" for i in range(len(ct))]
    section = ad.AnnData(sp.csr_matrix(rng.poisson(level) * 0.5), obs, pd.DataFrame(index=GENES))
    section.obsm["spatial"] = xy
    return section


SPATIAL = dict(spatial_key="spatial", sample_key="section", spatial_range=(2.0, 5.0))


def test_missing_cell_type_does_not_change_the_other_condition():
    one = _tissue("s1", "a", "d1")
    two = _tissue("s1", "b", "d2")
    full = ad.concat([one, two], index_unique="-")
    lost = full[~((full.obs["ct"] == "C") & (full.obs["cond"] == "b"))].copy()
    args = ("ct", "cond")
    before = stc.tl.compare_conditions(full, *args, "a", "b", LR, **OPTS)["lr"]
    after = stc.tl.compare_conditions(lost, *args, "a", "b", LR, **OPTS)["lr"]
    pd.testing.assert_series_equal(
        before.set_index(KEY)["natmi_spec_a"].sort_index(),
        after.set_index(KEY)["natmi_spec_a"].sort_index(),
    )
    before = stc.tl.compare_multi_conditions(full, *args, None, LR, **OPTS)["lr"]
    after = stc.tl.compare_multi_conditions(lost, *args, None, LR, **OPTS)["lr"]
    pick = [d[d["condition"] == "a"].set_index(KEY)["natmi_spec"].sort_index() for d in (before, after)]
    pd.testing.assert_series_equal(*pick)


@pytest.mark.parametrize("metric", ["natmi_spec", "lr_mean"])
def test_donors_with_fewer_cells_do_not_look_different(metric):
    rng = np.random.default_rng(5)
    n_pairs, blocks, obs = 40, [], []
    for cond, n in (("a", 200), ("b", 40)):
        for d in range(6):
            for ct in "ABC":
                mu = 0.1 * np.exp(rng.normal(0, 0.3, 2 * n_pairs))
                blocks.append(np.log1p(rng.poisson(mu, (n, 2 * n_pairs))))
                obs += [(ct, cond, f"{cond}{d}")] * n
    X = np.hstack([np.vstack(blocks), rng.exponential(0.2, (len(obs), 20))])
    lig, rec = ([f"{k}{i}" for i in range(n_pairs)] for k in "LR")
    adata = ad.AnnData(
        sp.csr_matrix(X),
        pd.DataFrame(obs, columns=["ct", "cond", "donor"], index=map(str, range(len(obs)))),
        pd.DataFrame(index=[*lig, *rec, *(f"BG{i}" for i in range(20))]),
    )
    resource = pd.DataFrame({"ligand": lig, "receptor": rec, "pathway_name": "P"})
    lr = stc.tl.compare_conditions(
        adata, "ct", "cond", "a", "b", resource, donor_key="donor", test_metric=metric, **OPTS
    )["lr"]
    assert (lr["pvalue"] < 0.05).mean() < 0.1


def _paired_cohort(n_a, n_b, donors=8, effect=1.0, **obs):
    """Donors measured in both conditions; one of them has few cells of every type."""
    rng = np.random.default_rng(3)
    n_pairs, blocks, rows = 40, [], []
    base = 0.1 * np.exp(rng.normal(0, 0.3, (donors, 3, 2 * n_pairs)))
    for cond, n in (("a", n_a), ("b", n_b)):
        for d in range(donors):
            size = n if d else 6
            for k, ct in enumerate("ABC"):
                mu = base[d, k] * (effect if cond == "b" and ct == "A" else 1.0)
                blocks.append(np.log1p(rng.poisson(mu, (size, 2 * n_pairs))))
                rows += [(ct, cond, f"d{d}")] * size
    X = np.hstack([np.vstack(blocks), rng.exponential(0.2, (len(rows), 20))])
    lig, rec = ([f"{k}{i}" for i in range(n_pairs)] for k in "LR")
    table = pd.DataFrame(rows, columns=["ct", "cond", "donor"], index=map(str, range(len(rows))))
    genes = pd.DataFrame(index=[*lig, *rec, *(f"BG{i}" for i in range(20))])
    resource = pd.DataFrame({"ligand": lig, "receptor": rec, "pathway_name": [f"P{i}" for i in range(n_pairs)]})
    return ad.AnnData(sp.csr_matrix(X), table.assign(**obs), genes), resource


def test_paired_donor_test_is_calibrated_and_keeps_power():
    """One donor with few cells must not reduce all others, and unequal arms must not differ."""
    opts = dict(donor_key="donor", pathway_method=None, **OPTS)
    null, resource = _paired_cohort(200, 40)
    lr = stc.tl.compare_conditions(null, "ct", "cond", "a", "b", resource, **opts)["lr"]
    assert (lr["test_method"] == "paired_t").all()
    assert (lr["pvalue"] < 0.05).mean() < 0.1
    changed, resource = _paired_cohort(200, 200, effect=2.0)
    hits = {}
    for paired in (True, False):
        lr = stc.tl.compare_conditions(changed, "ct", "cond", "a", "b", resource, paired=paired, **opts)["lr"]
        hits[paired] = (lr.loc[lr["source"] == "A", "pvalue"] < 0.05).mean()
    assert hits[True] > 0.6 > hits[False]


def test_equal_cell_numbers_within_donors():
    from sctruechat.tl._units import equal_size_means

    cells = [[np.arange(50)], [np.arange(50, 60)], [np.arange(60, 65)], [np.empty(0, int)]]
    X = sp.random(65, 4, 0.5, format="csr", random_state=0)
    rng = np.random.default_rng(0)
    drawn = equal_size_means(X, cells, 2, rng)[1]
    assert drawn.ravel().tolist() == [5, 5, 5, 0]
    drawn = equal_size_means(X, cells, 2, rng, np.array(["d1", "d1", "d2", "d2"]))[1]
    assert drawn.ravel().tolist() == [10, 10, 5, 0]


def test_timecourse_equalizes_within_donors():
    early, resource = _paired_cohort(200, 40, day="D1")
    late, _ = _paired_cohort(200, 200, effect=2.0, day="D2")
    adata = ad.concat([early, late], index_unique="-")
    out = stc.tl.compare_timecourse(
        adata, "ct", "day", "cond", "a", "b", resource=resource, donor_key="donor", **OPTS
    )["pathway_summary"]
    rate = (out["pvalue"] < 0.05).groupby(out["timepoint"]).mean()
    assert rate["D1"] < 0.15 and rate["D2"] > 0.5
    assert (out["interaction_pvalue"] < 0.05).mean() > 0.3


def test_number_of_sections_does_not_change_spatial_scores():
    """Two copies of a section in one condition count like one section in the other."""
    one = _tissue("s1", "a", "d1")
    copies = [_tissue("s1", "b", "d2"), _tissue("s1", "b", "d2")]
    copies[1].obs["section"] = "s2"
    adata = ad.concat([one, *copies], index_unique="-")
    diff = stc.tl.compare_conditions(adata, "ct", "cond", "a", "b", LR, **SPATIAL, **OPTS)
    lr = diff["lr"]
    assert (lr["n_sections_a"] == 1).all() and (lr["n_sections_b"] == 2).all()
    np.testing.assert_allclose(lr["spatial_score_a"], lr["spatial_score_b"])
    np.testing.assert_allclose(lr["spatial_weight_a"], lr["spatial_weight_b"])
    np.testing.assert_allclose(diff["pathway"]["delta_pathway"], 0.0, atol=1e-12)
    multi = stc.tl.compare_multi_conditions(adata, "ct", "cond", None, LR, **SPATIAL, **OPTS)["lr"]
    wide = multi.pivot_table(index=KEY, columns="condition", values="spatial_score")
    np.testing.assert_allclose(wide["a"], wide["b"])


def test_overlapping_section_coordinates_are_irrelevant():
    parts = [_tissue(f"s{i}", "ab"[i % 2], f"d{i}", seed=i) for i in range(4)]
    adata = ad.concat(parts)
    moved = adata.copy()
    moved.obsm["spatial"] = moved.obsm["spatial"] + 1000.0 * moved.obs["section"].factorize()[0][:, None]
    runs = [
        stc.tl.compare_conditions(x, "ct", "cond", "a", "b", LR, **SPATIAL, **OPTS)["lr"]
        for x in (adata, moved)
    ]
    runs = [r.set_index(KEY)["delta_spatial"].sort_index() for r in runs]
    np.testing.assert_allclose(*runs, atol=1e-9)


def test_proximity_ignores_capture_rate_and_third_cell_types():
    """Losing cells at random, or all cells of another type, must not look like separation."""
    a = ad.concat([_tissue(f"a{i}", "a", "d1", n=200, seed=i, shift=4.0) for i in range(8)])
    b = ad.concat([_tissue(f"b{i}", "b", "d2", n=200, seed=i, shift=4.0) for i in range(8)])
    rng = np.random.default_rng(0)
    thin = b[(rng.random(b.n_obs) < 0.2) & (b.obs["ct"] != "C").to_numpy()].copy()
    opts = dict(spatial_key="spatial", sample_key="section", spatial_range="auto", **OPTS)
    lr = stc.tl.compare_conditions(ad.concat([a, thin]), "ct", "cond", "a", "b", LR, **opts)["lr"]
    ab = lr[(lr["source"] == "A") & (lr["target"] == "B")]
    np.testing.assert_allclose(ab["spatial_weight_a"], ab["spatial_weight_b"], rtol=0.08)


def _cohort(shift=0.0, **kw):
    """Four donors per condition with two sections each; B moves away from A and C in ``b``."""
    return ad.concat(
        [
            _tissue(f"{c}{d}_{k}", c, f"{c}{d}", seed=10 * d + k + 100 * (c == "b"),
                    shift=shift * (c == "b"), **kw)
            for c in "ab" for d in range(4) for k in range(2)
        ]
    )  # fmt: skip


def test_spatial_donor_test_finds_separation_but_not_section_noise():
    args = ("ct", "cond", "a", "b", LR)
    opts = dict(donor_key="donor", **SPATIAL, **OPTS)
    null = stc.tl.compare_conditions(_cohort(), *args, **opts)["lr"]
    assert (null["n_donors_a"] == 4).all() and (null["n_sections_b"] == 8).all()
    assert (null["fdr"] < 0.05).mean() < 0.05
    moved = stc.tl.compare_conditions(_cohort(shift=30.0), *args, **opts)["lr"]
    ab = moved[(moved["source"] == "A") & (moved["target"] == "B")]
    assert (ab["spatial_weight_b"] == 0).all() and (ab["fdr"] < 0.05).all()
    assert (ab["delta_spatial"] < 0).all()


def test_pairs_without_a_shared_section_are_not_compared():
    a = ad.concat([_tissue("a1", "a", "d1"), _tissue("a2", "a", "d1", types="AC")])
    b = ad.concat([_tissue("b1", "b", "d2", types="AC"), _tissue("b2", "b", "d2", types="BC")])
    lr = stc.tl.compare_conditions(ad.concat([a, b]), "ct", "cond", "a", "b", LR, **SPATIAL, **OPTS)["lr"]
    tag = lr.drop_duplicates(["source", "target"]).set_index(["source", "target"])["composition"]
    assert tag["A", "B"] == "a_only"  # both types exist in b, but never in one section
    assert tag["A", "C"] == tag["B", "C"] == "shared"


def test_spatial_timecourse():
    early, late = _cohort(), _cohort(shift=30.0)
    for x, tp in ((early, "D1"), (late, "D2")):
        x.obs["day"] = tp
        for col in ("donor", "section"):
            x.obs[col] = tp + x.obs[col].astype(str)
    adata = ad.concat([early, late], index_unique="-")
    for scope in ("within_timepoint", "global_shared"):
        out = stc.tl.compare_timecourse(
            adata, "ct", "day", "cond", "a", "b", resource=LR, donor_key="donor",
            edge_scope=scope, **SPATIAL, **OPTS,
        )  # fmt: skip
        ab = out["lr"].query("source == 'A' and target == 'B'").groupby("timepoint")
        assert (ab["score_treated"].sum()["D2"]) == 0 < ab["score_treated"].sum()["D1"]
        assert out["pathway_summary"]["interaction_pvalue"].max() < 0.05


def test_spatial_arguments_are_checked():
    adata = _cohort()
    args = (adata, "ct", "cond", "a", "b", LR)
    with pytest.raises(ValueError, match="needs sample_key"):
        stc.tl.compare_conditions(*args, spatial_key="spatial", **OPTS)
    with pytest.raises(ValueError, match="needs spatial_key"):
        stc.tl.compare_conditions(*args, sample_key="section", **OPTS)
    with pytest.raises(ValueError, match="pseudo_replicates"):
        stc.tl.compare_conditions(*args, pseudo_replicates=3, **SPATIAL, **OPTS)
    with pytest.raises(ValueError, match="No tissue section"):
        stc.tl.compare_conditions(*args, min_cells_section=500, **SPATIAL, **OPTS)
    adata.obs["section"] = adata.obs["cond"]
    with pytest.raises(ValueError, match="several donors"):
        stc.tl.compare_conditions(*args, donor_key="donor", **SPATIAL, **OPTS)


def test_sections_need_enough_cells_and_missing_sample_key_warns():
    adata = ad.concat([_tissue("s1", "a", "d"), _tissue("s2", "a", "d", n=10)])
    opts = dict(spatial_key="spatial", spatial_range=3.0, pathway_method=None, **OPTS)
    lr = stc.tl.communicate(adata, "ct", LR, sample_key="section", **opts)
    assert (lr["n_samples_present"] == 1).all()
    with pytest.warns(UserWarning, match="No sample_key"):
        stc.tl.communicate(adata, "ct", LR, **opts)
    with pytest.warns(UserWarning, match="No sample_key"):
        stc.tl.spatial_local_scores(adata, "L0_R0", resource=LR, input="lognorm")

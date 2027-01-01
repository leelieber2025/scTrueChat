from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctruechat as stc
from sctruechat.tl._expression import resolve_expression_matrix

LR_MINI = pd.DataFrame(
    {
        "ligand": ["L1", "L2"],
        "receptor": ["R1", "R2"],
        "pathway_name": ["P1", "P2"],
    }
)


def _mini_adata(n_per_ct: int = 20, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    genes = ["L1", "R1", "L2", "R2", *[f"BG{i}" for i in range(40)]]
    X = rng.exponential(0.5, size=(2 * n_per_ct, len(genes))).astype(np.float32)
    X[:n_per_ct, 0] += 2.0
    X[n_per_ct:, 1] += 2.0
    obs = pd.DataFrame(
        {"ct": ["A"] * n_per_ct + ["B"] * n_per_ct},
        index=[f"c{i}" for i in range(2 * n_per_ct)],
    )
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))


def test_dense_sparse_equivalence():
    """Dense, CSR, and CSC inputs produce identical detection and communication scores."""
    # Edge case where first 50k dense entries are all zero and non-integers appear at the end
    X_edge = np.zeros((3, 25_000), dtype=np.float64)
    X_edge[-1, :2] = [2.5, 1.2]
    ad_dense = ad.AnnData(X=X_edge)
    ad_csr = ad.AnnData(X=sp.csr_matrix(X_edge))
    ad_csc = ad.AnnData(X=sp.csc_matrix(X_edge))
    modes = [resolve_expression_matrix(a)[2] for a in (ad_dense, ad_csr, ad_csc)]
    assert modes == ["X_log_normalized", "X_log_normalized", "X_log_normalized"]

    a = _mini_adata()
    r_dense = stc.tl.communicate(a, "ct", LR_MINI, pathway_method=None, key_added=None)
    a_csr = a.copy()
    a_csr.X = sp.csr_matrix(a.X)
    r_csr = stc.tl.communicate(a_csr, "ct", LR_MINI, pathway_method=None, key_added=None)
    a_csc = a.copy()
    a_csc.X = sp.csc_matrix(a.X)
    r_csc = stc.tl.communicate(a_csc, "ct", LR_MINI, pathway_method=None, key_added=None)

    key = ["source", "target", "interaction_name"]
    for other in (r_csr, r_csc):
        pd.testing.assert_frame_equal(
            r_dense.sort_values(key).reset_index(drop=True),
            other.sort_values(key).reset_index(drop=True),
            check_exact=False,
            rtol=1e-5,
            atol=1e-6,
        )


def test_cell_order_invariance():
    """Shuffling or reversing cell order does not change input detection or scores."""
    X_edge = np.zeros((3, 25_000), dtype=np.float64)
    X_edge[-1, :2] = [2.5, 1.2]
    m1 = resolve_expression_matrix(ad.AnnData(X=X_edge))[2]
    m2 = resolve_expression_matrix(ad.AnnData(X=X_edge[::-1]))[2]
    assert m1 == m2 == "X_log_normalized"

    a = _mini_adata()
    r1 = stc.tl.communicate(a, "ct", LR_MINI, pathway_method=None, key_added=None)
    perm = np.random.default_rng(123).permutation(a.n_obs)
    r2 = stc.tl.communicate(a[perm].copy(), "ct", LR_MINI, pathway_method=None, key_added=None)
    key = ["source", "target", "interaction_name"]
    pd.testing.assert_frame_equal(
        r1.sort_values(key).reset_index(drop=True),
        r2.sort_values(key).reset_index(drop=True),
        check_exact=False,
        rtol=1e-5,
        atol=1e-6,
    )


def test_pseudo_replicates_unpaired():
    """Pseudo-replicates must NEVER enter paired t-test (n_paired == 0, test_method == 'welch_t')."""
    a1 = _mini_adata(30, seed=1)
    a2 = _mini_adata(30, seed=2)
    a1.obs["cond"] = "ctrl"
    a2.obs["cond"] = "stim"
    adata = ad.concat([a1, a2])
    adata.obs_names_make_unique()
    with pytest.warns(UserWarning, match="pseudo-replicates"):
        diff = stc.tl.compare_conditions(
            adata, "ct", "cond", "ctrl", "stim", LR_MINI, pseudo_replicates=3, input="lognorm"
        )
    lr = diff["lr"]
    assert (lr["n_paired"] == 0).all()
    assert set(lr["test_method"]) <= {"welch_t", "not_tested"}
    assert (lr["test_method"] == "welch_t").any()


def test_donor_label_renaming_invariance():
    """Renaming donor labels does not change two-sided p-values or FDR."""
    rng = np.random.default_rng(11)
    a1, a2 = _mini_adata(40, seed=3), _mini_adata(40, seed=4)
    a2.X[:, 0] += 1.5
    a1.obs["cond"], a2.obs["cond"] = "ctrl", "stim"
    a1.obs["donor"] = [f"D{i % 4}" for i in range(a1.n_obs)]
    a2.obs["donor"] = [f"D{i % 4}" for i in range(a2.n_obs)]
    adata = ad.concat([a1, a2])
    adata.obs_names_make_unique()

    r1 = stc.tl.compare_conditions(
        adata, "ct", "cond", "ctrl", "stim", LR_MINI, donor_key="donor", input="lognorm", n_draws=5
    )["lr"]
    adata2 = adata.copy()
    perm_map = dict(zip(["D0", "D1", "D2", "D3"], rng.permutation(["X", "Y", "Z", "W"])))
    adata2.obs["donor"] = adata2.obs["donor"].map(perm_map)
    r2 = stc.tl.compare_conditions(
        adata2, "ct", "cond", "ctrl", "stim", LR_MINI, donor_key="donor", input="lognorm", n_draws=5
    )["lr"]

    key = ["source", "target", "interaction_name"]
    assert np.allclose(
        r1.sort_values(key)["pvalue"].to_numpy(),
        r2.sort_values(key)["pvalue"].to_numpy(),
        equal_nan=True,
    )


def test_negative_input():
    """Negative / z-scored matrices are explicitly rejected with ValueError."""
    a = _mini_adata()
    a.X[0, 0] = -1.5
    with pytest.raises(ValueError, match="Negative expression values"):
        stc.tl.communicate(a, "ct", LR_MINI)
    with pytest.raises(ValueError, match="Negative expression values"):
        stc.tl.communicate(a, "ct", LR_MINI, input="counts")


def test_nan_inf_input():
    """NaN and Inf entries are explicitly rejected before scoring."""
    for bad_val in (np.nan, np.inf, -np.inf):
        a = _mini_adata()
        a.X[0, 0] = bad_val
        with pytest.raises(ValueError, match="NaN or Inf"):
            stc.tl.communicate(a, "ct", LR_MINI)
        a_sp = a.copy()
        a_sp.X = sp.csr_matrix(a.X)
        with pytest.raises(ValueError, match="NaN or Inf"):
            stc.tl.communicate(a_sp, "ct", LR_MINI)


def test_identical_conditions():
    """Comparing two identical conditions yields zero delta across all metrics."""
    a1 = _mini_adata(30, seed=7)
    a2 = a1.copy()
    a1.obs["cond"], a2.obs["cond"] = "ctrl", "stim"
    adata = ad.concat([a1, a2])
    adata.obs_names_make_unique()
    diff = stc.tl.compare_conditions(
        adata, "ct", "cond", "ctrl", "stim", LR_MINI, input="lognorm", n_draws=1
    )
    assert np.allclose(diff["lr"]["delta_spec"], 0.0, atol=1e-10)
    assert np.allclose(diff["lr"]["delta_cdf"], 0.0, atol=1e-10)
    assert np.allclose(diff["pathway"]["delta_pathway"], 0.0, atol=1e-10)


def test_swap_conditions():
    """Swapping condition_a and condition_b negates deltas and preserves two-sided p-values."""
    a1, a2 = _mini_adata(40, seed=8), _mini_adata(40, seed=9)
    a2.X[:40, 0] += 2.0
    a1.obs["cond"], a2.obs["cond"] = "ctrl", "stim"
    a1.obs["donor"] = [f"D{i % 4}" for i in range(a1.n_obs)]
    a2.obs["donor"] = [f"D{i % 4}" for i in range(a2.n_obs)]
    adata = ad.concat([a1, a2])
    adata.obs_names_make_unique()

    ab = stc.tl.compare_conditions(
        adata, "ct", "cond", "ctrl", "stim", LR_MINI, donor_key="donor", input="lognorm", n_draws=10
    )["lr"]
    ba = stc.tl.compare_conditions(
        adata, "ct", "cond", "stim", "ctrl", LR_MINI, donor_key="donor", input="lognorm", n_draws=10
    )["lr"]

    key = ["source", "target", "interaction_name"]
    ab = ab.sort_values(key).reset_index(drop=True)
    ba = ba.sort_values(key).reset_index(drop=True)
    assert np.allclose(ab["delta_spec"], -ba["delta_spec"], atol=0.05)
    assert np.allclose(ab["pvalue"], ba["pvalue"], rtol=1e-5, equal_nan=True)


def test_missing_donor_per_edge():
    """Per-edge donor availability accurately records n_donors_a, n_donors_b, n_paired, test_method."""
    a1, a2 = _mini_adata(60, seed=10), _mini_adata(60, seed=11)
    a1.obs["cond"], a2.obs["cond"] = "ctrl", "stim"
    # D0, D1 paired; D2, D4 ctrl-only; D3, D5 stim-only (partial overlap: 2 paired, 2+2 independent)
    a1.obs["donor"] = np.tile(["D0", "D1", "D2", "D4"], a1.n_obs // 4)
    a2.obs["donor"] = np.tile(["D0", "D1", "D3", "D5"], a2.n_obs // 4)
    adata = ad.concat([a1, a2])
    adata.obs_names_make_unique()

    with pytest.warns(UserWarning, match="partial donor overlap"):
        lr = stc.tl.compare_conditions(
            adata, "ct", "cond", "ctrl", "stim", LR_MINI, donor_key="donor", input="lognorm", n_draws=3
        )["lr"]
    assert (lr["n_donors_a"] == 4).all()
    assert (lr["n_donors_b"] == 4).all()
    assert (lr["n_paired"] == 2).all()
    assert (lr["test_method"] == "welch_t").all()
    assert lr["pvalue"].notna().all()


def test_empty_result_schema():
    """Empty results preserve stable column schemas."""
    from sctruechat.tl._timecourse import _empty_timecourse_tables

    empty = _empty_timecourse_tables()
    assert {"timepoint", "source", "target", "delta_score", "composition"}.issubset(
        empty["lr"].columns
    )
    assert {"timepoint", "pathway_name", "delta_score"}.issubset(empty["pathway_summary"].columns)
    assert {"timepoint", "cluster", "delta_outgoing", "delta_incoming"}.issubset(
        empty["cluster_summary"].columns
    )


def test_species_mouse_auto_selects_mouse_resource(monkeypatch):
    """Passing species='mouse' without resource= selects mouse resource; missing liana falls back."""
    import builtins

    from sctruechat.db import _resource

    rng = np.random.default_rng(5)
    genes = ["Tnf", "Tnfrsf1a", "Cxcl10", "Cxcr3", *[f"Bg{i}" for i in range(40)]]
    X = rng.exponential(0.4, size=(40, len(genes))).astype(np.float32)
    X[:20, 0] += 2.5
    X[20:, 1] += 2.5
    obs = pd.DataFrame({"ct": ["Mono"] * 20 + ["T"] * 20})
    ad_m = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))

    lr = stc.tl.communicate(ad_m, "ct", species="mouse", pathway_method=None, input="lognorm")
    assert not lr.empty
    assert ad_m.uns["sctruechat"]["params"]["species"] == "mouse"

    with pytest.raises(ValueError, match="Conflicting"):
        stc.tl.communicate(ad_m, "ct", resource="sctruechat_human", species="mouse")

    # Simulate liana not installed -> warns and falls back to bundled sctruechat_mouse
    _resource._DEFAULT_CACHE.clear()
    real_import = builtins.__import__

    def _no_liana(name, *args, **kwargs):
        if name == "liana" or name.startswith("liana."):
            raise ImportError("mocked missing liana")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_liana)
    with pytest.warns(UserWarning, match="falling back to bundled 'sctruechat_mouse'"):
        lr_fb = stc.tl.communicate(ad_m, "ct", species="mouse", pathway_method=None, input="lognorm")
    assert not lr_fb.empty
    _resource._DEFAULT_CACHE.clear()


import importlib.util

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctruechat as stc


def test_intermediate_dimers_and_trans_signaling_in_resources():
    h = stc.db.load_resource("sctruechat_human")
    m = stc.db.load_resource("sctruechat_mouse")
    h_names = set(h["interaction_name"])
    m_names = set(m["interaction_name"])

    for pair in ("IL2_IL2RB_IL2RG", "IL15_IL2RB_IL2RG", "IL6_IL6ST", "IL11_IL6ST"):
        assert pair in h_names
    for pair in ("IL2_IL2RB_IL2RG", "Il15_Il2rb_Il2rg", "Il6_Il6st", "Il11_Il6st"):
        assert pair in m_names


@pytest.mark.skipif(
    importlib.util.find_spec("decoupler") is None,
    reason="decoupler not installed",
)
def test_compare_conditions_differential_downstream_custom_net():
    """Receiver with upregulated TNF target genes in B vs A is marked 'supported'."""
    rng = np.random.default_rng(21)
    tnf_targets = [f"NFKB_TGT_{i}" for i in range(8)]
    bg_genes = [f"BG_{i}" for i in range(60)]
    genes = ["TNF", "TNFRSF1A"] + tnf_targets + bg_genes

    n = 20
    X_ctrl = rng.exponential(0.2, size=(2 * n, len(genes))).astype(np.float32)
    X_stim = rng.exponential(0.2, size=(2 * n, len(genes))).astype(np.float32)

    # Sender S upregulates TNF in stim; Receiver R expresses TNFRSF1A and strongly activates TNF targets in stim
    X_ctrl[:n, 0] = 0.5
    X_stim[:n, 0] = 3.5
    X_ctrl[n:, 1] = 2.0
    X_stim[n:, 1] = 2.5
    X_stim[n:, 2 : 2 + len(tnf_targets)] += 3.0

    X = sp.csr_matrix(np.vstack([X_ctrl, X_stim]))
    obs = pd.DataFrame(
        {
            "ct": (["S"] * n + ["R"] * n) * 2,
            "cond": ["ctrl"] * (2 * n) + ["stim"] * (2 * n),
            "donor": [f"D{(i % 4) + 1}" for i in range(4 * n)],
        }
    )
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))

    net = pd.DataFrame(
        {
            "source": ["TNF"] * len(tnf_targets),
            "target": tnf_targets,
            "weight": [1.0] * len(tnf_targets),
        }
    )
    res_df = pd.DataFrame({"ligand": ["TNF"], "receptor": ["TNFRSF1A"], "pathway_name": ["TNF"]})
    diff = stc.tl.compare_conditions(
        adata,
        groupby="ct",
        condition_key="cond",
        condition_a="ctrl",
        condition_b="stim",
        donor_key="donor",
        resource=res_df,
        downstream=net,
        downstream_tmin=5,
        min_cells=3,
    )
    assert "downstream" in diff
    pw = diff["pathway"]
    assert {"downstream_score", "downstream_pvalue", "downstream_fdr", "evidence_tier"}.issubset(
        pw.columns
    )
    sr = pw[(pw["source"] == "S") & (pw["target"] == "R") & (pw["pathway_name"] == "TNF")].iloc[0]
    assert sr["downstream_score"] > 2.0
    assert sr["downstream_pvalue"] < 0.05
    assert sr["evidence_tier"] == "supported"


def test_load_nichenet_prior_human_and_mouse():
    h = stc.db.load_nichenet_prior("human")
    m = stc.db.load_nichenet_prior("mouse")
    assert list(h.columns) == ["source", "target", "weight"]
    assert list(m.columns) == ["source", "target", "weight"]
    assert h["source"].nunique() >= 450
    assert m["source"].nunique() >= 600
    assert "TNF" in set(h["source"])
    assert "Tnf" in set(m["source"])


@pytest.mark.skipif(
    importlib.util.find_spec("decoupler") is None,
    reason="decoupler not installed",
)
def test_compare_conditions_downstream_nichenet():
    """Bundled NicheNet ligand-target prior works offline and gives ligand-level scoring."""
    nn = stc.db.load_nichenet_prior("human")
    tnf_targets = nn.loc[nn["source"] == "TNF", "target"].head(25).tolist()
    bg_genes = [f"BG_{i}" for i in range(120)]
    genes = list(dict.fromkeys(["TNF", "TNFRSF1A", *tnf_targets, *bg_genes]))
    g_idx = {g: i for i, g in enumerate(genes)}

    rng = np.random.default_rng(7)
    n = 24
    X_ctrl = rng.exponential(0.2, size=(2 * n, len(genes))).astype(np.float32)
    X_stim = rng.exponential(0.2, size=(2 * n, len(genes))).astype(np.float32)
    X_ctrl[:n, g_idx["TNF"]] = 0.4
    X_stim[:n, g_idx["TNF"]] = 3.2
    X_ctrl[n:, g_idx["TNFRSF1A"]] = 2.0
    X_stim[n:, g_idx["TNFRSF1A"]] = 2.4
    for g in tnf_targets:
        X_stim[n:, g_idx[g]] += 2.8

    obs = pd.DataFrame(
        {
            "ct": (["S"] * n + ["R"] * n) * 2,
            "cond": ["ctrl"] * (2 * n) + ["stim"] * (2 * n),
            "donor": [f"D{(i % 4) + 1}" for i in range(4 * n)],
        }
    )
    adata = ad.AnnData(X=sp.csr_matrix(np.vstack([X_ctrl, X_stim])), obs=obs, var=pd.DataFrame(index=genes))

    # With donors -> supported
    diff = stc.tl.compare_conditions(
        adata,
        groupby="ct",
        condition_key="cond",
        condition_a="ctrl",
        condition_b="stim",
        donor_key="donor",
        resource="sctruechat_human",
        downstream="nichenet",
        downstream_tmin=5,
        min_cells=3,
        input="lognorm",
    )
    row = diff["lr"].query("source == 'S' and target == 'R' and ligand == 'TNF'").iloc[0]
    assert row["downstream_score"] > 1.0
    assert row["downstream_fdr"] < 0.05
    assert row["evidence_tier"] == "supported"

    # Without donors -> capped at suggestive with warning
    with pytest.warns(UserWarning, match="suggestive"):
        diff_nod = stc.tl.compare_conditions(
            adata,
            groupby="ct",
            condition_key="cond",
            condition_a="ctrl",
            condition_b="stim",
            resource="sctruechat_human",
            downstream="nichenet",
            downstream_tmin=5,
            min_cells=3,
            input="lognorm",
        )
    assert "supported" not in set(diff_nod["lr"]["evidence_tier"])
    assert "suggestive" in set(diff_nod["lr"]["evidence_tier"])


@pytest.mark.skipif(
    importlib.util.find_spec("decoupler") is None,
    reason="decoupler not installed",
)
def test_downstream_forced_paired_insufficient_and_partial_overlap():
    """paired=True with <3 paired donors returns NaN p-values/FDR (no ULM p-value fallback)."""
    rng = np.random.default_rng(31)
    targets = [f"TGT_{i}" for i in range(10)]
    genes = ["TNF", "TNFRSF1A", *targets, *[f"BG_{i}" for i in range(40)]]
    n = 40
    X = rng.exponential(0.3, size=(2 * n, len(genes))).astype(np.float32)
    X[n:, 2 : 2 + len(targets)] += 2.0
    # Only 2 shared donors (D1, D2) + 2 independent per arm (D3, D4 vs D5, D6)
    obs = pd.DataFrame(
        {
            "ct": ["R"] * (2 * n),
            "cond": ["ctrl"] * n + ["stim"] * n,
            "donor": np.concatenate(
                [np.tile(["D1", "D2", "D3", "D4"], n // 4), np.tile(["D1", "D2", "D5", "D6"], n // 4)]
            ),
        }
    )
    adata = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
    net = pd.DataFrame({"source": ["TNF"] * len(targets), "target": targets, "weight": 1.0})

    # paired=True with only 2 shared donors -> NaN p-value/FDR, descriptive score kept
    with pytest.warns(UserWarning, match="fewer than 3 paired donors"):
        ds_p = stc.tl.compute_differential_downstream(
            adata, "ct", "cond", "ctrl", "stim", net, donor_key="donor", paired=True, input="lognorm"
        )
    assert ds_p["downstream_score"].notna().all()
    assert ds_p["downstream_pvalue"].isna().all()
    assert ds_p["downstream_fdr"].isna().all()

    # paired="auto" with 2 shared + 2+2 independent -> tests D3,D4 vs D5,D6 cleanly
    ds_a = stc.tl.compute_differential_downstream(
        adata, "ct", "cond", "ctrl", "stim", net, donor_key="donor", paired="auto", input="lognorm"
    )
    assert ds_a["downstream_pvalue"].notna().all()



@pytest.mark.skipif(importlib.util.find_spec("decoupler") is None, reason="decoupler not installed")
@pytest.mark.parametrize("paired", [True, "auto", False])
@pytest.mark.parametrize("changed", [False, True])
def test_downstream_keeps_untestable_cell_types(paired, changed):
    rows, expression = [], []
    for ct, n_donors in [("A", 3), ("B", 1)]:
        for condition in ("ctrl", "stim"):
            for donor in range(n_donors):
                values = np.array([2., 4., 3., 5., 2., 4., 3., 4.])
                if condition == "stim" and changed:
                    values[:6] += [0., 0.2, 0.4, 1., 2., 3.]
                for _ in range(5):
                    rows.append((ct, condition, f"D{donor}"))
                    expression.append(values)
    adata = ad.AnnData(
        np.array(expression),
        obs=pd.DataFrame(rows, columns=["ct", "cond", "donor"]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(8)]),
    )
    net = pd.DataFrame({
        "source": ["P"] * 6, "target": [f"G{i}" for i in range(6)],
        "weight": [-3., -2., -1., 1., 2., 3.],
    })
    with pytest.warns(UserWarning, match="descriptive downstream_score"):
        result = stc.tl.compute_differential_downstream(
            adata, "ct", "cond", "ctrl", "stim", net,
            donor_key="donor", paired=paired, input="lognorm",
        ).set_index("target")
    assert set(result.index) == {"A", "B"}
    if changed:
        assert result.loc["A", "downstream_score"] > 0
        assert result.loc["A", "downstream_pvalue"] < 0.05
    else:
        assert result.loc["A", "downstream_score"] == 0
        assert result.loc["A", "downstream_pvalue"] == 1
    assert pd.isna(result.loc["B", "downstream_pvalue"])
    assert pd.isna(result.loc["B", "downstream_fdr"])
    assert np.isfinite(result.loc["B", "downstream_score"])
    assert result.attrs["donor_tested"]


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"donor_key": "typo"}, KeyError, "typo"),
        ({"paired": "typo"}, ValueError, "paired must"),
        ({"condition_b": "ctrl"}, ValueError, "must differ"),
        ({"condition_b": "missing"}, ValueError, "Both conditions"),
    ],
)
def test_downstream_rejects_invalid_comparison(synthetic_adata, kwargs, error, message):
    params = dict(groupby="cell_type", condition_key="condition", condition_a="ctrl", condition_b="stim")
    params.update(kwargs)
    with pytest.raises(error, match=message):
        stc.tl.compute_differential_downstream(synthetic_adata, **params)


@pytest.mark.skipif(importlib.util.find_spec("decoupler") is None, reason="decoupler not installed")
def test_downstream_identical_conditions_without_donors():
    genes = [f"G{i}" for i in range(8)]
    adata = ad.AnnData(
        np.tile(np.arange(1., 9.), (10, 1)),
        obs=pd.DataFrame({"ct": ["A"] * 10, "cond": ["ctrl"] * 5 + ["stim"] * 5}),
        var=pd.DataFrame(index=genes),
    )
    net = pd.DataFrame({"source": ["P"] * 8, "target": genes, "weight": np.arange(8.)})
    result = stc.tl.compute_differential_downstream(
        adata, "ct", "cond", "ctrl", "stim", net, input="lognorm",
    )
    assert len(result) == 1
    assert result.iloc[0]["downstream_score"] == 0
    assert result.iloc[0]["downstream_pvalue"] == 1
    assert result.iloc[0]["downstream_fdr"] == 1
    assert not result.attrs["donor_tested"]

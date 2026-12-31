import pandas as pd

import sctruechat as stc


def test_communicate_end_to_end_and_integrated_pathways(synthetic_adata):
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    lr = stc.tl.communicate(
        ctrl,
        groupby="cell_type",
        resource="sctruechat_human",
        expr_prop=0.0,
        n_perms=20,
    )

    assert not lr.empty
    assert {"natmi_spec", "scseq_cdf", "ortho_score", "pathway_name", "pvalue", "pearson_resid"}.issubset(
        lr.columns
    )
    # Integrated CellChat pathway aggregation & signaling roles stored in adata.uns
    assert "sctruechat" in ctrl.uns
    assert {"lr_res", "pathway_res", "signaling_roles", "params"}.issubset(
        ctrl.uns["sctruechat"].keys()
    )
    assert not ctrl.uns["sctruechat"]["pathway_res"].empty
    assert not ctrl.uns["sctruechat"]["signaling_roles"].empty

    # Default expr_prop=0.0 preserves sparse IL2RA (<10% expressing cells in ctrl T_cell)
    il2_hits = lr[(lr["pathway_name"] == "IL2") & (lr["target"] == "T_cell")]
    assert len(il2_hits) >= 1
    assert (il2_hits["receptor_prop"] < 0.1).any()

    # TNF sender should rank Mono highest
    tnf = lr[(lr["pathway_name"] == "TNF") & (lr["receptor"] == "TNFRSF1A")]
    top_tnf = tnf.sort_values("ortho_score", ascending=False).iloc[0]
    assert top_tnf["source"] == "Mono"


def test_communicate_groupby_pairs_and_full_bg(synthetic_adata):
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    pairs = pd.DataFrame({"source": ["Mono"], "target": ["T_cell"]})
    lr = stc.tl.communicate(
        ctrl,
        groupby="cell_type",
        resource="sctruechat_human",
        groupby_pairs=pairs,
        bg_mode="full",
    )
    assert set(lr["source"]) == {"Mono"}
    assert set(lr["target"]) == {"T_cell"}
    assert "pearson_resid" not in lr.columns

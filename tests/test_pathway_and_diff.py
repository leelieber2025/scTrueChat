import sctruechat as stc


def test_pathway_aggregation_and_signaling_roles(synthetic_adata):
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    stc.tl.communicate(ctrl, groupby="cell_type", resource="sctruechat_human")

    pw = stc.tl.aggregate_pathways(ctrl, method="noisy_or")
    assert not pw.empty
    assert (pw["pathway_score"] >= 0.0).all() and (pw["pathway_score"] <= 1.0).all()
    assert "TNF" in set(pw["pathway_name"])

    pw_sum = stc.tl.aggregate_pathways(ctrl, method="cellchat_sum")
    assert not pw_sum.empty

    roles = stc.tl.signaling_roles(ctrl)
    assert {"pathway_name", "cell_type", "sender", "receiver", "mediator", "influencer"}.issubset(
        roles.columns
    )
    tnf_roles = roles[roles["pathway_name"] == "TNF"].set_index("cell_type")
    assert tnf_roles.loc["Mono", "sender"] >= tnf_roles.loc["B_cell", "sender"]


def test_compare_conditions_pooled_and_donor_pseudobulk(synthetic_adata):
    diff = stc.tl.compare_conditions(
        synthetic_adata,
        groupby="cell_type",
        condition_key="condition",
        condition_a="ctrl",
        condition_b="stim",
        donor_key="donor",
        pooled_reference=True,
        min_cells=3,
        resource="sctruechat_human",
    )
    assert set(diff.keys()) == {"lr", "pathway"}
    df_lr = diff["lr"]
    df_pw = diff["pathway"]

    # IFNB1 was strongly upregulated in stim Mono -> log2fc_mean must be strongly positive
    ifn_edges = df_lr[(df_lr["ligand"] == "IFNB1") & (df_lr["source"] == "Mono")]
    assert not ifn_edges.empty
    assert (ifn_edges["log2fc_mean"] > 1.0).all()

    assert {"delta_pathway", "delta_cdf", "delta_spec", "pvalue", "fdr"}.issubset(df_pw.columns)
    assert {"pvalue", "fdr"}.issubset(df_lr.columns)

# Quickstart

```python
import sctruechat as stc

# adata.X should contain log-normalized expression (e.g. normalize_total + log1p)
lr_res = stc.tl.communicate(adata, groupby="cell_type", resource="sctruechat_human")
pw_res = adata.uns["sctruechat"]["pathway_res"]

# Two-condition comparison with pooled reference & optional donor-level pseudobulk FDR
diff = stc.tl.compare_conditions(
    adata,
    groupby="cell_type",
    condition_key="condition",
    condition_a="control",
    condition_b="treated",
    donor_key="donor",
)

# 2-hop paracrine cascades (Mode A: data-driven via diff_lr; Mode B: relay_prior="human")
cascades = stc.tl.infer_cascades(adata, diff_lr=diff["lr"])

# Publication-grade CellChat-style visualizations
stc.pl.circle_plot(adata, pathway="TNF")
stc.pl.hierarchy_plot(adata, pathway="TNF", receivers=["CD4 T", "CD8 T"])
stc.pl.chord_plot(adata, pathway="TNF")
stc.pl.chord_gene_plot(adata, pathways=["TNF", "CCL"])
stc.pl.network_heatmap(adata, pathway="TNF")
stc.pl.dotplot(adata, top_n=20)
stc.pl.contribution(adata, pathway="TNF")
stc.pl.signaling_roles_network(adata, pathway="TNF")
stc.pl.signaling_roles_heatmap(adata, pattern="outgoing")
stc.pl.signaling_roles_scatter(adata)

labels = dict(condition_a_label="Control", condition_b_label="Treated")
stc.pl.compare_interactions(diff["lr"], **labels)
stc.pl.info_flow(diff["pathway"], **labels)
stc.pl.diff_circle_plot(diff["pathway"], pathway="TNF")
stc.pl.diff_heatmap(diff["pathway"], pathway="TNF")
stc.pl.diff_dotplot(diff["lr"], direction="up", **labels)
stc.pl.signaling_changes_scatter(diff["pathway"], cell_type="CD4 T", **labels)
stc.pl.rewiring_scatter(diff["pathway"])
stc.pl.cascade_sankey(cascades, top_n=15)
```

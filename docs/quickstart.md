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
stc.pl.dotplot(adata, top_n=20)
stc.pl.circle_plot(adata, pathway="TNF")
stc.pl.chord_plot(adata, pathway="TNF")
stc.pl.signaling_roles_heatmap(adata, pattern="outgoing")
stc.pl.info_flow(diff["pathway"], condition_a_label="Control", condition_b_label="Treated")
stc.pl.diff_heatmap(diff["pathway"], pathway="TNF")
stc.pl.rewiring_scatter(diff["pathway"])
stc.pl.cascade_sankey(cascades, top_n=15)
```

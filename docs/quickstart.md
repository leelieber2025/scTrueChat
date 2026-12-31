# Quickstart

`scTrueChat` expects log-normalized expression (for example, `sc.pp.normalize_total`
followed by `sc.pp.log1p`) in `adata.X` or in a named layer (`layer=...`).

## Single condition

```python
import sctruechat as stc

lr = stc.tl.communicate(adata, groupby="cell_type", resource="sctruechat_human")
pw = adata.uns["sctruechat"]["pathway_res"]
roles = adata.uns["sctruechat"]["signaling_roles"]

# Optional color palette: "cellchat" (default), "nature", "science", or "cell"
stc.pl.set_style("nature")
stc.pl.circle_plot(adata, pathway="TNF")
stc.pl.hierarchy_plot(adata, pathway="TNF", receivers=["CD4 T", "CD8 T"])
stc.pl.chord_plot(adata, pathway="TNF")
stc.pl.network_heatmap(adata, pathway="TNF")
stc.pl.dotplot(adata, top_n=20)
stc.pl.signaling_roles_heatmap(adata, pattern="outgoing")
```

## Two conditions

```python
diff = stc.tl.compare_conditions(
    adata,
    groupby="cell_type",
    condition_key="condition",
    condition_a="control",
    condition_b="treated",
    donor_key="donor",
    downstream="progeny",  # optional; requires sctruechat[downstream]
)

labels = dict(condition_a_label="Control", condition_b_label="Treated")
stc.pl.compare_interactions(diff["lr"], **labels)
stc.pl.info_flow(diff["pathway"], **labels)
stc.pl.compare_networks(diff["pathway"], pathway="TNF", **labels)
stc.pl.diff_circle_plot(diff["pathway"], pathway="TNF")
stc.pl.diff_dotplot(diff["lr"], direction="up", **labels)
stc.pl.rewiring_scatter(diff["pathway"])

# Two-hop paracrine cascades (Mode A: data-driven; Mode B: relay_prior="human")
cascades = stc.tl.infer_cascades(adata, diff_lr=diff["lr"])
stc.pl.cascade_sankey(cascades, top_n=15)
```

## Spatial data

Pass 2D or 3D coordinates via `spatial_key`, and pass `sample_key` when the
`AnnData` object contains multiple tissue sections:

```python
stc.tl.communicate(adata, groupby="cell_type", spatial_key="spatial", sample_key="section")
stc.pl.spatial_cells(adata, "cell_type")
stc.pl.spatial_network(adata, pathway="CXCL")
stc.pl.spatial_feature(adata, ["CXCL12", "CXCR4"])
stc.pl.spatial_signal(adata, "CXCL12_CXCR4", groupby="cell_type")
```

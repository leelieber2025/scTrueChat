# API Reference

## Resources (`sctruechat.db`)

```{eval-rst}
.. autofunction:: sctruechat.db.list_resources
.. autofunction:: sctruechat.db.load_resource
.. autofunction:: sctruechat.db.load_cofactors
.. autofunction:: sctruechat.db.load_relay_prior
```

## Tools (`sctruechat.tl`)

```{eval-rst}
.. autofunction:: sctruechat.tl.communicate
.. autofunction:: sctruechat.tl.aggregate_pathways
.. autofunction:: sctruechat.tl.signaling_roles
.. autofunction:: sctruechat.tl.identify_patterns
.. autofunction:: sctruechat.tl.compare_conditions
.. autofunction:: sctruechat.tl.compare_multi_conditions
.. autofunction:: sctruechat.tl.infer_cascades
.. autofunction:: sctruechat.tl.spatial_local_scores
```

## Plotting (`sctruechat.pl`)

Plots with one panel take `ax` and return the `Axes`; plots with several panels, margins or a
polar layout return the `Figure`.

```{eval-rst}
.. autofunction:: sctruechat.pl.set_style
.. autofunction:: sctruechat.pl.circle_plot
.. autofunction:: sctruechat.pl.hierarchy_plot
.. autofunction:: sctruechat.pl.chord_plot
.. autofunction:: sctruechat.pl.chord_gene_plot
.. autofunction:: sctruechat.pl.network_heatmap
.. autofunction:: sctruechat.pl.dotplot
.. autofunction:: sctruechat.pl.gene_expression
.. autofunction:: sctruechat.pl.contribution
.. autofunction:: sctruechat.pl.signaling_roles_network
.. autofunction:: sctruechat.pl.signaling_roles_heatmap
.. autofunction:: sctruechat.pl.signaling_roles_scatter
.. autofunction:: sctruechat.pl.river_plot
.. autofunction:: sctruechat.pl.pattern_dotplot
.. autofunction:: sctruechat.pl.compare_interactions
.. autofunction:: sctruechat.pl.info_flow
.. autofunction:: sctruechat.pl.multi_info_flow
.. autofunction:: sctruechat.pl.rank_similarity
.. autofunction:: sctruechat.pl.compare_networks
.. autofunction:: sctruechat.pl.diff_circle_plot
.. autofunction:: sctruechat.pl.diff_heatmap
.. autofunction:: sctruechat.pl.diff_dotplot
.. autofunction:: sctruechat.pl.signaling_changes_scatter
.. autofunction:: sctruechat.pl.rewiring_scatter
.. autofunction:: sctruechat.pl.cascade_sankey
.. autofunction:: sctruechat.pl.spatial_cells
.. autofunction:: sctruechat.pl.spatial_coexpression
.. autofunction:: sctruechat.pl.spatial_feature
.. autofunction:: sctruechat.pl.spatial_network
.. autofunction:: sctruechat.pl.spatial_signal
```

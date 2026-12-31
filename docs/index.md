# scTrueChat

**scTrueChat** is a pure-Python package for cell-cell communication (CCC)
analysis in single-cell and spatial transcriptomics.

- **Ligand-receptor scoring (`stc.tl.communicate`)**: scores pairs with
  square-root-stabilized, soft-complex NATMI specificity (`natmi_spec`,
  default) at `expr_prop=0.0`, with CellChatDB v2 cofactors (decoy receptors
  modeled as inhibitors) and cell-count-invariant column diagnostics
  (`scseq_cdf`).
- **Pathways, signaling roles, and patterns (`stc.tl.aggregate_pathways`, `signaling_roles`, `identify_patterns`)**:
  uses bundled human and mouse resources (`sctruechat_human` and
  `sctruechat_mouse`) for `noisy_or` or `sum` pathway pooling, network
  centrality roles, and NMF signaling patterns.
- **Differential, multi-condition, and timecourse analysis (`stc.tl.compare_conditions`, `compare_multi_conditions`, `compare_timecourse`)**:
  scores conditions on a shared pooled reference with equal cell counts per
  cell type, optional donor-level pseudobulk FDR (`donor_key`), two-way
  `time × treatment` interaction tests, and optional receiver downstream target
  validation (`downstream="nichenet"`, `"progeny"`, or `"cytosig"` via
  `decoupler`).
- **Spatial proximity and two-hop cascades (`spatial_key`, `stc.tl.infer_cascades`)**:
  `cKDTree` spatial proximity weighting (2D or 3D, with `sample_key` for
  multi-section data), local hotspot mapping, two-hop paracrine cascade
  inference, CellChat-style plots (`stc.pl`), and editable Arial PDF/SVG export
  (`stc.pl.save_fig`).

```{toctree}
:maxdepth: 3
:hidden:

installation
quickstart
tutorials/01_single_dataset
tutorials/02_compare_conditions
tutorials/03_different_compositions
tutorials/04_spatial
tutorials/05_timecourse
user_guide/index
api/index
faq
changelog
citation
license
```

# scTrueChat

**scTrueChat** is a pure-Python package for cell-cell communication (CCC)
analysis in single-cell and spatial transcriptomics.

- **Ligand-receptor scoring (`stc.tl.communicate`)**: scores pairs with
  square-root-stabilized, soft-complex NATMI specificity (`natmi_spec`,
  default) at `expr_prop=0.0`, with CellChatDB v2 cofactors (decoy receptors
  modeled as inhibitors), automatic whole-transcriptome protein-abundance
  modulation (`use_protein=True`), and cell-count-invariant column diagnostics
  (`scseq_cdf`).
- **Pathways, signaling roles, and patterns (`stc.tl.aggregate_pathways`, `signaling_roles`, `identify_patterns`)**:
  uses bundled human and mouse resources (`sctruechat_human` and
  `sctruechat_mouse`) for `noisy_or` or `sum` pathway pooling, network
  centrality roles, and NMF signaling patterns.
- **Differential and multi-condition analysis (`stc.tl.compare_conditions`, `compare_multi_conditions`)**:
  scores conditions on a shared pooled reference with equal cell counts per
  cell type, optional donor-level pseudobulk FDR (`donor_key`), and optional
  receiver downstream activity (`downstream="progeny"` or `"cytosig"` via
  `decoupler`).
- **Spatial proximity and two-hop cascades (`spatial_key`, `stc.tl.infer_cascades`)**:
  `cKDTree` spatial proximity weighting (2D or 3D, with `sample_key` for
  multi-section data), local hotspot mapping, two-hop paracrine cascade
  inference, and CellChat-style plots (`stc.pl`).

```{toctree}
:maxdepth: 2
:hidden:

installation
quickstart
tutorials/01_single_dataset
tutorials/02_compare_conditions
tutorials/03_different_compositions
tutorials/04_spatial
user_guide/index
api/index
faq
changelog
citation
license
```

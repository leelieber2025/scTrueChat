# scTrueChat

**scTrueChat** is a pure-Python **cell–cell communication (CCC)** framework for
single-cell and spatial transcriptomics.

- **Dropout-resilient specificity scoring (`stc.tl.communicate`)**: scores
  ligand–receptor pairs with sqrt-stabilized, soft-complex NATMI specificity
  (`natmi_spec`, default) at `expr_prop=0.0` with CellChatDB v2 cofactors
  (decoy receptors act as inhibitors) and cell-count-invariant column
  diagnostics (`scseq_cdf`).
- **Pathway, role & pattern layers (`stc.tl.aggregate_pathways`, `signaling_roles`, `identify_patterns`)**:
  bundled human and mouse resources (`sctruechat_human` / `sctruechat_mouse`)
  with `noisy_or` / `sum` pathway pooling, centrality roles, and NMF patterns.
- **Differential & multi-condition comparison (`stc.tl.compare_conditions`, `compare_multi_conditions`)**:
  pooled-reference scoring at equal cell numbers, optional donor-level
  pseudobulk FDR (`donor_key`), and optional receiver downstream activity
  (`downstream="progeny"` / `"cytosig"` via `decoupler`).
- **Spatial & 2-hop cascades (`spatial_key`, `stc.tl.infer_cascades`)**:
  `cKDTree` spatial proximity weighting (2D/3D, multi-section `sample_key`),
  local hotspot mapping, 2-hop paracrine cascades, and CellChat-style plots
  (`stc.pl`).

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

# scTrueChat

**scTrueChat** is a pure-Python, perturbation-calibrated **cell–cell communication
(CCC)** framework for single-cell RNA-seq.

- **Orthogonal scoring (`stc.tl.communicate`)**: combines NATMI-style row
  specificity (*which cell types carry the receptor?*) with scSeqComm-style
  full-transcriptome column CDF normalization (*how strongly expressed relative
  to that cell type's background?*) via a parameter-free rank product.
- **Size-invariant pathway aggregation (`stc.tl.aggregate_pathways`)**: uses
  bundled human and mouse `CellChatDB v2` pathway definitions with `noisy_or`
  aggregation so pathways with many redundant LR pairs are not inflated.
- **Two-condition comparison (`stc.tl.compare_conditions`)**: separates
  overall **magnitude shift** from **specificity rewiring** across conditions.
- **CellChat-style visualizations (`stc.pl`)**: dual-channel bubble plots,
  information-flow bars, differential heatmaps, and circular networks.

```{toctree}
:maxdepth: 2
:hidden:

installation
quickstart
tutorials/01_single_dataset
tutorials/02_compare_conditions
user_guide/index
api/index
faq
changelog
citation
license
```

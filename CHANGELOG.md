# Changelog

All notable changes to **scTrueChat** are documented in this file.

## [0.2.2] - 2026-12-31

### Added
- `measure="count"` mode in `stc.pl.circle_plot` and `stc.pl.network_heatmap` (alongside default `measure="weight"`).
- `stc.pl.pattern_dotplot` (CellChat `netAnalysis_dot`) and `stc.pl.rank_similarity` (CellChat `rankSimilarity`).
- Expandable per-function API Reference in Read the Docs (`db`, `tl`, `pl`) and full CellChat plot coverage in Tutorials 1 and 2.

## [0.2.1] - 2026-12-31

### Added
- Optional self-supervised whole-transcriptome Empirical-Bayes denoising (`denoise=True`, default `False`) in `stc.tl.communicate`, shrinking sparse ligand/receptor `sqrt(mean)` profiles toward leave-gene-out metacell SVD predictions weighted by out-of-fold `R^2`.
- Zenodo concept DOI (`10.5281/zenodo.25843082`) badge and citation metadata in `README.md`, `CITATION.cff`, and `docs/citation.md`.

## [0.1.3] - 2026-12-31

### Changed
- **Square-root-stabilized, soft-complex NATMI specificity (V3b) is now the default `natmi_spec` scorer**
  across `communicate`, `compare_conditions`, and `compare_multi_conditions`. Each subunit is
  normalized across cell types via `sqrt(mean)` NATMI specificity, combined across heteromeric
  subunits via a soft geometric mean (`eps = 0.01 / n_ct`, rescuing single-subunit scRNA-seq
  dropout while keeping all-zero complexes strictly 0), modulated by CellChatDB v2 cofactors, and
  row-normalized (with shared pooled references in differential and multi-condition comparisons).
- **Documentation and tutorials** streamlined for Read the Docs and aligned with current defaults.

### Added
- **Differential receiver downstream signaling (`downstream="progeny"` / `"cytosig"` / custom DataFrame)**
  in `compare_conditions` via `decoupler` (`sctruechat[downstream]`), adding `downstream_score`,
  `downstream_pvalue`, `downstream_fdr`, and `evidence_tier`.
- **Productive intermediate-affinity and trans-signaling receptor dimers** (`IL15_IL2RB_IL2RG`,
  `IL6_IL6ST`, `IL11_IL6ST`, and mouse orthologs) in `sctruechat_human` and `sctruechat_mouse`.
- **PyPI Trusted Publishing workflow** (`.github/workflows/publish.yml`) and `MANIFEST.in` for clean source distributions.

### Fixed
- **Decoy receptors are no longer scored as productive receptors.** CellChatDB lists `IL1R2`,
  `IL13RA2`, `ACKR1`/`ACKR2`/`ACKR3`/`ACKR4`, and `TNFRSF11B` as receptors of their ligands.
  Those 50 human and 41 mouse interactions are removed, and the decoys now act as inhibitors via
  `co_I_receptor` on the productive interactions (alongside `IL18BP`, `IL22RA2`, and
  `TNFRSF10C`/`TNFRSF10D`).

## [0.1.2] - 2026-12-31

### Changed
- **Default primary score switched to `natmi_spec`** (and `spatial_score = natmi_spec * spatial_weight` in spatial mode) across `communicate`, `aggregate_pathways`, `compare_conditions`, `compare_multi_conditions`, `infer_cascades`, and plotting helpers, after human Parse 10M benchmarks showed `natmi_spec` outperformed `ortho_score` (p ≤ 0.023) without cell-count confounding or rank-amplification noise. `ortho_score` and `scseq_cdf` remain available as output columns and optional `score_col` values.
- **`infer_cascades`** now scales `min_hop_score` automatically as `1 / n_cell_types**2` when `None` (default), and Mode A excludes condition-specific (`a_only` / `b_only`) composition edges by default (`include_condition_specific=False`).
- **`pl.spatial_signal`** now accepts `sample_key` and automatically inherits `sample_key` from `adata.uns[key]["params"]`.

### Added
- `stc.pl.gene_expression`, `stc.tl.identify_patterns` + `stc.pl.river_plot`, `stc.tl.compare_multi_conditions` + `stc.pl.multi_info_flow`, 3D spatial support in `spatial_network` / `spatial_signal`, and unified `sources`/`targets` subsetting across plots.
- CellChat plot types in `sctruechat.pl`: `hierarchy_plot`, `chord_gene_plot`, `network_heatmap`, `contribution`, `signaling_roles_network`, `signaling_roles_scatter`, `compare_interactions`, `diff_circle_plot`, `diff_dotplot`, `signaling_changes_scatter`.
- Conditions with different cell types (CellChat `liftCellChat`): `compare_conditions` adds `composition`, `compare_networks` draws both conditions on one scale and marks missing cell types, `chord_plot` gains `groups`.
- Tutorials 3 (different cell type compositions) and 4 (spatial, Visium human lymph node).
- Color styles for all plots: `pl.set_style("nature")`, `"science"`, `"cell"` or `"cellchat"`.
- `sample_key` for several tissue sections in `communicate` and `spatial_local_scores`.
- Log messages for ignored cell types and matched interactions (`logging`).
- `adjustText` dependency for non-overlapping scatter labels.
- Spatial plots: `spatial_cells`, `spatial_network`, `spatial_feature`, `spatial_coexpression`; `spatial_signal` gains `score=` (`local`, `sending`, `receiving`) and automatic spot sizes.

### Fixed
- Cell types with equal expression no longer get different `ortho_score` because of rounding errors in their means.
- `spatial_local_scores` applies cofactors like `communicate`.
- `infer_cascades` with `diff_lr` no longer links an upregulated relay ligand to every primary ligand: the first hop must be stronger too. The relay is selected on `log2fc_ligand` only.
- Benchmark numbers in the documentation: 0.750 and +0.103 AUROC did not describe the current scores and were inflated by cell numbers (see Method).
- `compare_conditions` no longer reports more signaling for the condition with more cells, and no longer cancels global up- or down-regulation. No detected pair is filtered out.
- Donor tests treat unmeasured cell types as missing (`NaN`) instead of zero expression.
- `aggregate_pathways` and `infer_cascades` use `spatial_ortho_score` for spatial results.
- CellChatDB gene symbols: `CXCL8_CXCR1` used CXCL1, and `CALCRL_RAMP1/2/3` receptors used CALCR.

### Removed
- `pooled_reference` in `compare_conditions` (separate scoring is not comparable) and `min_score` in `compare_interactions`.

### Changed
- Permutation tests run on sparse matrices in batches.
- `compare_conditions` gains `n_draws`, `seed`, `detection_a/b` and `pathway_method=None`.
- `dotplot`, `contribution` and `chord_gene_plot` use `spatial_ortho_score` for spatial results.
- Spatial plots put the y origin at the top, as in tissue images (`invert_y=True`).
- All plots redrawn in CellChat's visual style, with cell-type colors that stay the same across plots and pathway subsets.
- `info_flow` always returns a `Figure` and no longer takes `ax`.

## [0.0.1] - 2026-12-31

### Added
- **Curated LR & Cofactor Resources (`sctruechat.db`)**:
  - Built-in official `CellChatDB v2` human (3,233 interactions / 290 pathways) and mouse (3,379 interactions / 293 pathways) plus cofactor tables (`load_cofactors`).
  - `sctruechat_human` / `sctruechat_mouse` resources enriched with 2019–2025 perturbation- and literature-validated pairs missing from CellChatDB v2 (IFN-λ1/2/3/4, IL-35, IL-17D–CD93, IL-1Ra, IL-36Ra, FGL1–LAG3, CD24–SIGLEC10, VISTA–PSGL-1, GDF15–GFRAL/RET, Decorin, Noggin).
  - Bundled perturbation-calibrated `primary_ligand -> relay_ligand` prior tables (`load_relay_prior`, 382 pairs) and optional `liana:<name>` resource loader.
- **Orthogonal Row–Column Scoring & Integrated Pathways (`sctruechat.tl`)**:
  - `communicate`: LIANA-aligned pipeline with `expr_prop=0.0` default (no upper-tail truncation), `O(nnz)` exact sparse full-transcriptome `scseq_cdf`, automatic contingency-table Pearson residual fallback on targeted gene panels (`< 500` genes), CellChatDB v2 cofactor modulation, optional permutation p-values, and integrated pathway aggregation + signaling role centrality stored in `adata.uns`.
  - `aggregate_pathways` & `signaling_roles`: vectorized `noisy_or` (default), `cellchat_sum`, `max`, `mean` pathway pooling and `networkx`-based Sender/Receiver/Mediator/Influencer centrality.
  - `compare_conditions`: pooled-reference (`A + B`) normalization separating magnitude shift from specificity rewiring, plus `donor_key` pseudobulk statistical testing (paired Wilcoxon / Mann-Whitney U + Benjamini-Hochberg FDR).
  - `infer_cascades`: explicit 2-hop paracrine cascade inference supporting data-driven two-condition mode (`diff_lr`) and perturbation-calibrated single-condition mode (`relay_prior`), decomposing `direct_score`, `indirect_score`, and `top_mediator`.
- **Publication-Grade CellChat-Style Visualizations (`sctruechat.pl`)**:
  - `dotplot`, `circle_plot`, `chord_plot` (via `pycirclize`), dual-panel `info_flow`, `diff_heatmap` and `signaling_roles_heatmap` with marginal barplots, `rewiring_scatter`, and 3-column `cascade_sankey`.
- **Executed Tutorials (`docs/tutorials/`)** on CellChat's Human Skin (`NL` vs `LS`) dataset.

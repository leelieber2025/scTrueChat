# Changelog

All notable changes to **scTrueChat** are documented in this file.

## [0.3.1] - 2027-01-01

### Changed
- Added `liana>=1.4` to core dependencies in `pyproject.toml` so `pip install sctruechat` includes the default LIANA consensus + CellChatDB v2 cofactor resource out of the box without falling back to the bundled resource.

## [0.3.0] - 2027-01-01

### Added
- **Tissue sections in comparisons**: `compare_conditions`, `compare_multi_conditions` and `compare_timecourse` take `spatial_key`, `sample_key`, `spatial_range`, `min_cells_section` and `include_self`. Every section is scored separately on the shared reference, weighted by proximity within the section, and averaged with equal weight, per donor for donor tests. Adds `spatial_weight`, `spatial_score`, section counts and `delta_spatial`; pathways and donor tests then use `spatial_score`.
- `min_cells_section` (default `20`) in `communicate`: a section counts for a cell-type pair only if it holds enough cells of both types. Previously `min_cells` (`5`) was used.
- Warning when spatial data are scored without `sample_key`.

### Fixed
- **Donor tests are no longer confounded by cells per donor**: donors are scored at equal cell numbers per cell type in `compare_conditions` and `compare_timecourse`, within each donor for paired and repeated-measures tests and across all donors otherwise. Square-root scores of sparse genes are biased towards 0 in small samples, so conditions with fewer cells per donor produced false positives.
- **Missing cell types no longer shift the shared reference**: a cell type absent from a condition is left out of the reference mean for that condition instead of entering as zero expression, which inflated the scores of the conditions that have it.
- **Proximity weights no longer depend on capture rate or on third cell types**: neighbors are counted per possible cell pair, and the random-mixing baseline uses one reference composition for all sections. Previously, cells without any neighbor pulled the weights of sparsely sampled tissue towards 0, and the gain or loss of another cell type changed the baseline. Spatial scores differ from 0.2.3.
- With `pseudo_replicates`, the `compare_timecourse` tests use the same reference as the scores.

## [0.2.3] - 2026-12-31

### Changed
- **Default resource**: `resource=None` now loads LIANA consensus (`liana:consensus` for human, `liana:mouseconsensus` for mouse) at runtime and overlays CellChatDB v2 cofactor and pathway annotations from `sctruechat_{species}`. Falls back to bundled `sctruechat_{species}` with a warning when `liana` is not installed.

### Fixed
- **`species="mouse"` resource selection**: `resource` now defaults to `None` across `communicate`, `compare_conditions`, `compare_multi_conditions`, `compare_timecourse`, and `spatial_local_scores`, automatically selecting the mouse resource when `species="mouse"` is passed and raising `ValueError` on conflicting `resource` and `species`.
- **Spatial, multi-condition, downstream, and input hardening**: fixed per-sample spatial scoring under `rank_scope="interaction"`, zeroed absent-signal `ortho_score` in `compare_multi_conditions`, rejected duplicate gene names and canonicalized non-canonical sparse matrices in `resolve_expression_matrix`, validated inputs and preserved descriptive scores for under-replicated cell types in `compute_differential_downstream`, and raised a clear error on empty positive scores in `signaling_roles_scatter`.

## [0.2.2] - 2026-12-31

### Added
- **Multi-timepoint factorial comparison (`stc.tl.compare_timecourse`)**: scores all `timepoint × group` arms on a single shared pooled reference with equal-cell-count subsampling, subtracts matched controls (`Δ(t) = Treated(t) − Control(t)`), tags asymmetric cell types (`composition`), supports `edge_scope="within_timepoint" | "global_shared"`, computes full-cell donor-level SEM/p-values/BH-FDR (supporting all pathway methods, autocrine single-cell-type donors, and excluding rare under-replicated cell types with a warning), and runs a two-way `time × treatment` interaction F-test (`interaction_pvalue`, `interaction_fdr`, with donor fixed effects for repeated-measures cohorts).
- **Per-sample multi-section spatial scoring (`spatial_aggregation="per_sample"`)**: prevents cross-section expression leakage, adapts `spatial_range="auto"` per section in both `communicate` and `spatial_local_scores`, records actual `spatial_ranges` in `adata.uns[key]["params"]`, and reports `n_samples_present`, `n_samples_detected`, and `spatial_status`.
- **Timecourse visualizations (`stc.pl`)**: `timepoint_diff_heatmap` (global, single-pathway, or single-cluster), `pathway_trajectory` (`mode="groups"` or `"delta"` with `overlay=True`), `cluster_trajectory`, and `timepoint_diff_network` (`kind="circle"` or `"heatmap"`, masking absent clusters and handling empty timepoints).
- **Tutorial 5 (`docs/tutorials/05_timecourse.ipynb`)**: real multi-timepoint mouse prefrontal cortex cocaine vs. saline withdrawal dataset (`GSE124952`, 24,822 cells).
- **Bundled offline NicheNet ligand-target priors (`stc.db.load_nichenet_prior`, `downstream="nichenet"`)**: 481 human ligands and 614 mouse ligands (top-100 targets per ligand) for ligand-level receiver downstream target validation in `compare_conditions`, showcased in Tutorial 2 Part VII.
- **Editable Arial vector figure export (`stc.pl.save_fig`)**: defaults to Arial with `pdf.fonttype=42`, `ps.fonttype=42`, and `svg.fonttype="none"` for PDF/SVG/EPS/PNG output.
- **Optional `pseudo_replicates`** parameter in `compare_conditions` and `compare_timecourse` for pooled or single-sample cohorts without `donor_key` (with a clear within-sample variability warning).
- `measure="count"` mode in `stc.pl.circle_plot` and `stc.pl.network_heatmap`, `stc.pl.pattern_dotplot` (`netAnalysis_dot`), and `stc.pl.rank_similarity` (`rankSimilarity`).
- Explicit `input="auto" | "counts" | "lognorm"` expression matrix handling wired consistently across `communicate`, `compare_conditions`, `compare_multi_conditions`, `compute_differential_downstream`, `spatial_local_scores`, `gene_expression`, and spatial feature/signal plots.
- Expandable per-function API Reference in Read the Docs (`db`, `tl`, `pl`) and Python 3.13 + `downstream` CI coverage.

### Changed
- **Noise & co-expression filtering**: added `min_expr_cells=5` (global per-subunit floor plus adaptive per-cluster floor `min(min_expr_cells, max(2, ceil(0.05 * n_c)))`) and multi-subunit co-expression check (`complex_coexpr_ok`), eliminating single-cell noise spikes and non-coexpressed heteromer artifacts while preserving low-proportion receptors in small clusters.
- **Unified per-edge donor testing**: `compare_conditions` (`paired="auto"|True|False`, `test_metric="natmi_spec"|"lr_mean"`), `compare_timecourse`, and `compute_differential_downstream` use paired `ttest_rel` (when `>= 3` paired donors) and Welch `ttest_ind` (excluding partially overlapping donors in auto mode), align donor pathway aggregation with `pathway_method`, report `n_donors_a`/`n_donors_b`/`n_paired`/`test_method`, and cap `evidence_tier` at `"suggestive"` without biological replicates.
- **Strict input validation**: chunked dense/sparse/order-invariant integrality and finiteness checks explicitly reject negative (scaled/z-scored) matrices and `NaN`/`Inf` values with `ValueError`.
- **`compare_multi_conditions`** now uses equal-cell-count subsampling (`n_draws=20`) matching `compare_conditions`, and both default to `pathway_method="cellchat_sum"`.
- **`infer_cascades`** defaults `relay_prior="auto"` (species auto-detection) and uses monotonic total scoring `1 - (1 - direct) * (1 - alpha * indirect)`.

### Fixed
- Deduplicated built-in LR resources on `(ligand_subunits, receptor_subunits, pathway_name)` (fixing mouse `IFN-III` and `POMC` double-counting), fixed `IFN-lII` typo in `cellchatdb_mouse.csv`, preserved `*_subunits` and `species` metadata on DataFrame round-trip (warning when custom DataFrames omit `species`), and restored provenance columns in human/mouse relay priors.
- Fixed CytoSig column mapping for `decoupler >= 2.2`, PROGENy `EGFR`/`Estrogen`/`Androgen` pathway mappings, `diff_dotplot` FDR ring and legend label, `NaN` handling in `groupby`, integer cell-type labels, `np.float32` `spatial_range`, and self-proximity expectation under random mixing.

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

# Changelog

All notable changes to **scTrueChat** are documented in this file.

## [Unreleased]

### Added
- CellChat plot types in `sctruechat.pl`: `hierarchy_plot`, `chord_gene_plot`, `network_heatmap`, `contribution`, `signaling_roles_network`, `signaling_roles_scatter`, `compare_interactions`, `diff_circle_plot`, `diff_dotplot`, `signaling_changes_scatter`.
- `adjustText` dependency for non-overlapping scatter labels.

### Changed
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
  - `aggregate_pathways` & `signaling_roles`: vectorized size-invariant `noisy_or` (default), `cellchat_sum`, `max`, `mean` pathway pooling (+0.103 AUROC over native R `CellChat v2` `triMean` on Parse 10M, $p = 5.35 \times 10^{-6}$) and `networkx`-based Sender/Receiver/Mediator/Influencer centrality.
  - `compare_conditions`: pooled-reference (`A + B`) normalization separating magnitude shift from specificity rewiring, plus `donor_key` pseudobulk statistical testing (paired Wilcoxon / Mann-Whitney U + Benjamini-Hochberg FDR).
  - `infer_cascades`: explicit 2-hop paracrine cascade inference supporting data-driven two-condition mode (`diff_lr`) and perturbation-calibrated single-condition mode (`relay_prior`), decomposing `direct_score`, `indirect_score`, and `top_mediator`.
- **Publication-Grade CellChat-Style Visualizations (`sctruechat.pl`)**:
  - `dotplot`, `circle_plot`, `chord_plot` (via `pycirclize`), dual-panel `info_flow`, `diff_heatmap` and `signaling_roles_heatmap` with marginal barplots, `rewiring_scatter`, and 3-column `cascade_sankey`.
- **Executed Tutorials (`docs/tutorials/`)** on CellChat's Human Skin (`NL` vs `LS`) dataset.

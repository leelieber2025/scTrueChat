# Parameters

## `stc.tl.communicate`

- `groupby`: column in `adata.obs` with cell-type labels.
- `resource`: `None` (default: loads `liana:consensus` / `liana:mouseconsensus` at runtime with CellChatDB v2 cofactor & pathway annotations overlaid, falling back with a warning to bundled `"sctruechat_human"` / `"sctruechat_mouse"` if `liana` is not installed), `"sctruechat_human"`, `"sctruechat_mouse"`, `"cellchat_human"`, `"cellchat_mouse"`, `"liana:<name>"`, or a custom DataFrame.
- `species`: `"human"` or `"mouse"` (optional; when `resource=None`, passing `species="mouse"` automatically selects the mouse resource and cofactors).
- `input`: expression matrix mode: `"auto"` (default: auto-detect raw integer counts vs. log-normalized), `"counts"`, or `"lognorm"`.
- `expr_prop`: minimum fraction of expressing cells per subunit (default `0.0`, no upper-tail truncation).
- `min_expr_cells`: global per-subunit expressing-cell floor and cap on the adaptive per-cluster floor `min(min_expr_cells, max(2, ceil(0.05 * n_c)))` (default `5`), rejecting single-cell noise while preserving low-proportion receptors in small clusters.
- `min_cells`: minimum cells per cell type (default `5`).
- `complex_policy`: multi-subunit aggregation: `"min"` (default), `"gmean"`, or `"mean"`.
- `use_cofactors`: whether to apply CellChatDB v2 agonist/antagonist/co-receptor modulation (default `True`).
- `denoise`: if `True`, applies self-supervised whole-transcriptome Empirical-Bayes shrinkage (EB-Tx) on metacell shards to denoise sparse ligand/receptor profiles before V3b specificity scoring (default `False`).
- `bg_mode`: column background estimator: `"auto"` (default: full-transcriptome SD-scaled CDF when `n_vars >= 500`, else Pearson standardized residuals), `"full"`, or `"pearson"`.
- `rank_scope`: scope for `ortho_score` percentile ranks: `"interaction"` (default) or `"global"`.
- `spatial_key`: optional key in `adata.obsm` (e.g. `"spatial"`) to enable spatial proximity weighting.
- `spatial_range`: `"auto"` (default: per-section `1.8 * d_nn` for contact and `6.0 * d_nn` for secreted when `sample_key` is set), a float radius, or `(contact_r, secreted_r)`.
- `spatial_aggregation`: `"per_sample"` (default when `sample_key` is provided: scores each section independently to prevent cross-section expression leakage) or `"pooled"`.
- `min_cells_section`: with `sample_key`, minimum cells of both types for a section to count for a cell-type pair (default `20`). Counted sections have equal weight.
- `include_self`: if `True`, include within-spot self-weight (recommended for multicellular Visium spots; default `False`).
- `n_perms`: number of cell-label permutations for empirical p-values + BH FDR (default `0`, disabled).
- `pathway_method`: integrated pathway aggregation method (`"noisy_or"` default, `"cellchat_sum"`, `"max"`, `"mean"`, or `None`).
- `annotation`: optional CellChatDB annotation filter (e.g. `"Secreted Signaling"`).

## `stc.tl.aggregate_pathways`

- `method`: `"noisy_or"` (default), `"cellchat_sum"`, `"sum"`, `"max"`, or `"mean"`.
- `score_col`: primary LR score column to aggregate (default: `"spatial_score"` for spatial results, else `"natmi_spec"`).

## `stc.tl.compare_conditions`

- `donor_key`: optional donor column for per-edge pseudobulk tests (`ttest_rel` when $\ge 3$ paired donors, else Welch `ttest_ind`) + BH FDR.
- `paired`: `"auto"` (default), `True`, or `False` for donor pairing (also forwarded to `downstream`). Paired tests equalize cell numbers within each donor, unpaired tests across all donors.
- `test_metric`: `"natmi_spec"` (default: tests pooled-reference donor `natmi_spec` and aggregates pathways with `pathway_method`) or `"lr_mean"`.
- `pseudo_replicates`: optional integer (e.g. `3`) for pooled or single-sample cohorts without `donor_key`; randomly partitions each condition × cell type into arm-prefixed unpaired splits for within-sample pseudobulk testing (with a warning).
- `downstream`: optional receiver-side differential signaling activity via `decoupler` (`"nichenet"` for bundled 481-human / 614-mouse ligand-level NicheNet targets, `"progeny"`, `"cytosig"`, or a custom `source`/`target`/`weight` DataFrame). Adds `downstream_score`, `downstream_pvalue`, `downstream_fdr`, and `evidence_tier` (`"supported"` requires donor-level downstream testing; capped at `"suggestive"` without biological replicates).
- `downstream_tmin`: minimum target genes per pathway for `decoupler` (default `5`).
- `expr_prop`: minimum fraction of expressing cells, to be met in at least one condition (default `0.0`).
- `min_cells`: minimum cells per cell type and condition (default `5`); below it, the cell type counts as absent in that condition and a warning names it.
- `spatial_key`, `sample_key`, `spatial_range`, `min_cells_section`, `include_self`: compare tissue sections (see [Spatial data](#spatial-data)); also in `compare_multi_conditions` and `compare_timecourse`. `sample_key` is required with `spatial_key`, and `spatial_range="auto"` uses one range for all sections (their median), so coordinates must share one unit.
- `n_draws`, `seed`: number of equal-size cell subsets to average over (default `20`) and random seed.

## `stc.tl.compare_multi_conditions`

- `conditions`: ordered list of `>= 2` condition labels in `adata.obs[condition_key]` (defaults to all sorted unique labels). Scores every condition against one shared pooled reference.

## `stc.tl.compare_timecourse`

- `time_key`, `group_key`, `control`, `treated`: factorial timecourse columns and arm labels.
- `timepoints`: ordered timepoint labels (defaults to Categorical order or natural sort such as `D1, D2, D10`).
- `donor_key` / `pseudo_replicates`: computes replicate pathway scores on the shared pooled reference at equal cell numbers, within each donor for paired and repeated-measures tests and across replicates otherwise (missing cell types are `NaN`), per-timepoint SEM/p-value/BH-FDR, and a two-way `time × treatment` interaction F-test (`interaction_pvalue`, `interaction_fdr`, with donor fixed effects for repeated-measures cohorts).
- `edge_scope`: `"within_timepoint"` (default: shared cell types at each timepoint) or `"global_shared"` (cell types shared across all timepoints and both arms).

## Spatial data

- `spatial_key`: coordinates in `adata.obsm`.
- `spatial_range`: `"auto"`, one range, or `(contact, secreted)` in coordinate units.
- `sample_key`: column in `adata.obs` with the tissue section; needed for data with several sections. Without it, all cells are treated as one section and a warning is raised.

# Outputs

## Ligand-receptor table (`stc.tl.communicate`)

Key columns returned and stored in `adata.uns["sctruechat"]["lr_res"]`:

- `source`, `target`, `interaction_name`, `pathway_name`, `ligand`, `receptor`, `annotation`
- `natmi_spec`: default primary score; square-root-stabilized, soft-complex NATMI specificity (product of `ligand_spec` and `receptor_spec`)
- `scseq_cdf`: cell-count-invariant transcriptome-wide column CDF (or `pearson_resid` on targeted gene panels with fewer than 500 genes)
- `ortho_score`: product of percentile ranks of `natmi_spec` and `scseq_cdf` (within each interaction by default, or globally with `rank_scope="global"`)
- `lr_means`, `ligand_mean`, `receptor_mean`, `ligand_prop`, `receptor_prop`: raw mean expression and detection proportions
- `spatial_weight`, `spatial_score`: added when `spatial_key` is provided (`spatial_score = natmi_spec * spatial_weight`). With `sample_key` and `spatial_aggregation="per_sample"`, also adds `n_samples_present`, `n_samples_detected`, and `spatial_status` (`detected`, `not_detected`, `insufficient_samples`).
- `pvalue`, `fdr`: added when `n_perms > 0`

## Pathway table (`stc.tl.aggregate_pathways`)

- `source`, `target`, `pathway_name`, `pathway_score`, `natmi_spec`, `scseq_cdf`, `n_interactions`

## Differential comparison (`stc.tl.compare_conditions`)

Returns `{"lr": df_lr, "pathway": df_pathway}` (and `"downstream"` when `downstream` is set) with `*_a`, `*_b`, `log2fc_mean`, `log2fc_ligand`, `delta_cdf` (magnitude shift), `delta_spec` (specificity rewiring), and `delta_ortho` / `delta_pathway`.

- `*_mean_a/b` and `lr_means_a/b` are computed from all cells; communication scores use equal cell numbers per cell type averaged across `n_draws` subsamples.
- `detection_a/b` is the fraction of equal-size subsamples in which a pair is detected.
- `composition` is `"shared"` when both cell types are present in both conditions, and `"a_only"` or `"b_only"` otherwise.
- With `spatial_key`, adds `spatial_weight_a/b`, `spatial_score_a/b`, `delta_spatial` and `n_sections_a/b`. Pathway scores and donor tests use `spatial_score`. `composition` then tells whether any section of a condition holds both cell types, and pairs measured in neither condition are left out.
- `scseq_cdf_a/b` is rescaled so that zero expression maps to `0`.
- With `donor_key` (or `pseudo_replicates`), adds per-edge `pvalue`, `fdr`, `n_donors_a`, `n_donors_b`, `n_paired`, and `test_method` (`paired_t`, `welch_t`, `not_tested`); pairs with too few donors get `NaN`.
- With `downstream`, `downstream_score`, `downstream_pvalue`, `downstream_fdr`, and `evidence_tier` (`supported`, `suggestive`, `receptor_only`, `downstream_only`, `unmapped`, `none`) are joined to `lr` and `pathway`.

## Multi-timepoint factorial comparison (`stc.tl.compare_timecourse`)

Returns a dictionary with:

- `lr`, `pathway`: per-timepoint paired `score_control`, `score_treated`, `delta_score`, `log2fc_score`, and `composition` (`shared`, `control_only`, `treated_only`, `absent`). With `spatial_key` and `sample_key`, sections are scored separately on the shared reference, weighted by proximity, and averaged with equal weight, so `score_control`, `score_treated`, pathways, and donor tests use `spatial_score` (likewise in `compare_multi_conditions`).
- `pathway_summary`: per-timepoint pathway totals over `shared` pairs, including `n_edges`, `mean_edge_control`, `mean_edge_treated`, and `delta_mean_edge`; with `donor_key` (or `pseudo_replicates`), adds `sem_control`, `sem_treated`, `pvalue`, `fdr`, `interaction_pvalue`, and `interaction_fdr`.
- `cluster_summary`, `cluster_pathway`: per-timepoint outgoing, incoming, and total signaling changes per cluster (and per cluster × pathway).
- `summary`, `meta`: per-`(timepoint, group)` counts/strengths and ordered timepoint, cell-type, `replicate_type`, and `edge_scope` metadata.

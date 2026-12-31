# Outputs

## Ligand-receptor table (`stc.tl.communicate`)

Key columns returned and stored in `adata.uns["sctruechat"]["lr_res"]`:

- `source`, `target`, `interaction_name`, `pathway_name`, `ligand`, `receptor`, `annotation`
- `natmi_spec`: default primary score; square-root-stabilized, soft-complex NATMI specificity (product of `ligand_spec` and `receptor_spec`)
- `scseq_cdf`: cell-count-invariant transcriptome-wide column CDF (or `pearson_resid` on targeted gene panels with fewer than 500 genes)
- `ortho_score`: product of percentile ranks of `natmi_spec` and `scseq_cdf` (within each interaction by default, or globally with `rank_scope="global"`)
- `lr_means`, `ligand_mean`, `receptor_mean`, `ligand_prop`, `receptor_prop`: raw mean expression and detection proportions
- `spatial_weight`, `spatial_score`: added when `spatial_key` is provided (`spatial_score = natmi_spec * spatial_weight`)
- `pvalue`, `fdr`: added when `n_perms > 0`

## Pathway table (`stc.tl.aggregate_pathways`)

- `source`, `target`, `pathway_name`, `pathway_score`, `natmi_spec`, `scseq_cdf`, `n_interactions`

## Differential comparison (`stc.tl.compare_conditions`)

Returns `{"lr": df_lr, "pathway": df_pathway}` (and `"downstream"` when `downstream` is set) with `*_a`, `*_b`, `log2fc_mean`, `log2fc_ligand`, `delta_cdf` (magnitude shift), `delta_spec` (specificity rewiring), and `delta_ortho` / `delta_pathway`.

- `*_mean_a/b` and `lr_means_a/b` are computed from all cells; communication scores use equal cell numbers per cell type averaged across `n_draws` subsamples.
- `detection_a/b` is the fraction of equal-size subsamples in which a pair is detected.
- `composition` is `"shared"` when both cell types are present in both conditions, and `"a_only"` or `"b_only"` otherwise.
- `scseq_cdf_a/b` is rescaled so that zero expression maps to `0`.
- With `donor_key`, `pvalue` and `fdr` are `NaN` for pairs where too few donors contain both cell types.
- With `downstream`, `downstream_score`, `downstream_pvalue`, `downstream_fdr`, and `evidence_tier` (`supported`, `receptor_only`, `downstream_only`, `unmapped`, `none`) are joined to `lr` and `pathway`.

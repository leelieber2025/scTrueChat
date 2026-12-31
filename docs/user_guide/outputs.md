# Outputs

## LR table (`stc.tl.communicate`)

Key columns returned (and stored in `adata.uns["sctruechat"]["lr_res"]`):

- `source`, `target`, `interaction_name`, `pathway_name`, `ligand`, `receptor`
- `natmi_spec`: row-normalized specificity (answers *"which cell types?"*)
- `scseq_cdf`: transcriptome-wide column CDF (answers *"how strong?"*)
- `ortho_score`: product of the percentile ranks of `natmi_spec` and `scseq_cdf`, by default within each interaction
- `lr_means`, `ligand_prop`, `receptor_prop`: raw mean and detection proportions

## Pathway table (`stc.tl.aggregate_pathways`)

- `source`, `target`, `pathway_name`, `pathway_score`, `natmi_spec`, `scseq_cdf`, `n_interactions`

## Differential comparison (`stc.tl.compare_conditions`)

Returns `{"lr": df_lr, "pathway": df_pathway}` with `_a`, `_b`, `log2fc_mean`,
`delta_cdf` (magnitude shift), `delta_spec` (specificity rewiring), and
`delta_ortho` / `delta_pathway`. `*_mean_a/b` and `lr_means_a/b` use all cells; scores use
equal cell numbers per cell type. `detection_a/b` is the fraction of equal-size subsets in
which a pair is detected. `composition` is `"shared"` if both cell types
are present in both conditions, else `"a_only"` or `"b_only"`. `scseq_cdf_a/b` is rescaled so that no expression gives 0. With
`donor_key`, `pvalue` / `fdr` are `NaN` where too few donors have both cell types.

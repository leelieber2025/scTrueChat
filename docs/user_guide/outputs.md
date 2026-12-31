# Outputs

## LR table (`stc.tl.communicate`)

Key columns returned (and stored in `adata.uns["sctruechat"]["lr_res"]`):

- `source`, `target`, `interaction_name`, `pathway_name`, `ligand`, `receptor`
- `natmi_spec`: row-normalized specificity (answers *"which cell types?"*)
- `scseq_cdf`: transcriptome-wide column CDF (answers *"how strong?"*)
- `ortho_score`: parameter-free orthogonal rank product (`natmi_spec × scseq_cdf`)
- `lr_means`, `ligand_prop`, `receptor_prop`: raw mean and detection proportions

## Pathway table (`stc.tl.aggregate_pathways`)

- `source`, `target`, `pathway_name`, `pathway_score`, `natmi_spec`, `scseq_cdf`, `n_interactions`

## Differential comparison (`stc.tl.compare_conditions`)

Returns `{"lr": df_lr, "pathway": df_pathway}` with `_a`, `_b`, `log2fc_mean`,
`delta_cdf` (magnitude shift), `delta_spec` (specificity rewiring), and
`delta_ortho` / `delta_pathway`.

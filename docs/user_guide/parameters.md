# Parameters

## `stc.tl.communicate`

- `groupby`: column in `adata.obs` with cell-type labels.
- `resource`: `"sctruechat_human"` (default), `"sctruechat_mouse"`, `"cellchat_human"`, `"cellchat_mouse"`, `"liana:<name>"`, or a custom DataFrame.
- `expr_prop`: minimum fraction of expressing cells per subunit (default `0.0`, no upper-tail truncation).
- `min_cells`: minimum cells per cell type (default `5`).
- `complex_policy`: multi-subunit aggregation: `"min"` (default), `"gmean"`, or `"mean"`.
- `use_cofactors`: whether to apply CellChatDB v2 agonist/antagonist/co-receptor modulation (default `True`).
- `bg_mode`: column background estimator: `"auto"` (default: full-transcriptome SD-scaled CDF when `n_vars >= 500`, else Pearson standardized residuals), `"full"`, or `"pearson"`.
- `rank_scope`: scope for `ortho_score` percentile ranks: `"interaction"` (default) or `"global"`.
- `spatial_key`: optional key in `adata.obsm` (e.g. `"spatial"`) to enable spatial proximity weighting.
- `spatial_range`: `"auto"` (default: `1.8 * d_nn` for contact, `6.0 * d_nn` for secreted), a float radius, or `(contact_r, secreted_r)`.
- `include_self`: if `True`, include within-spot self-weight (recommended for multicellular Visium spots; default `False`).
- `n_perms`: number of cell-label permutations for empirical p-values + BH FDR (default `0`, disabled).
- `pathway_method`: integrated pathway aggregation method (`"noisy_or"` default, `"cellchat_sum"`, `"max"`, `"mean"`, or `None`).
- `annotation`: optional CellChatDB annotation filter (e.g. `"Secreted Signaling"`).

## `stc.tl.aggregate_pathways`

- `method`: `"noisy_or"` (default), `"cellchat_sum"`, `"sum"`, `"max"`, or `"mean"`.
- `score_col`: primary LR score column to aggregate (default `"ortho_score"`).

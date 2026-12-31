# Parameters

## `stc.tl.communicate`

- `groupby`: column in `adata.obs` with cell-type labels.
- `resource`: `"sctruechat_human"` (default), `"sctruechat_mouse"`, `"cellchat_human"`, `"cellchat_mouse"`, `"liana:<name>"`, or a custom DataFrame.
- `expr_prop`: minimum fraction of expressing cells per subunit (default `0.0`, no upper-tail truncation).
- `min_cells`: minimum cells per cell type (default `5`).
- `complex_policy`: multi-subunit aggregation: `"min"` (default), `"gmean"`, or `"mean"`.
- `use_cofactors`: whether to apply CellChatDB v2 agonist/antagonist/co-receptor modulation (default `True`).
- `use_protein`: whether to automatically modulate covered ligand/receptor subunits with whole-transcriptome predicted protein abundance when a bundled species model is available and `>= 50%` of its transcriptome genes are measured (default `True`; uncovered genes, targeted panels, and species without a model fall back to exact mRNA scoring).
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
- `score_col`: primary LR score column to aggregate (default: `"spatial_score"` for spatial results, else `"natmi_spec"`).

## `stc.tl.compare_conditions`

- `donor_key`: optional donor column for pseudobulk tests + BH FDR.
- `downstream`: optional receiver-side differential pathway activity via `decoupler` (`"progeny"`, `"cytosig"`, or a custom `source`/`target`/`weight` DataFrame). Adds `downstream_score`, `downstream_pvalue`, `downstream_fdr`, and `evidence_tier`.
- `downstream_tmin`: minimum target genes per pathway for `decoupler` (default `5`).
- `expr_prop`: minimum fraction of expressing cells, to be met in at least one condition (default `0.0`).
- `min_cells`: minimum cells per cell type and condition (default `5`); below it, the cell type counts as absent in that condition and a warning names it.
- `n_draws`, `seed`: number of equal-size cell subsets to average over (default `20`) and random seed.

## `stc.tl.compare_multi_conditions`

- `conditions`: ordered list of `>= 2` condition labels in `adata.obs[condition_key]` (defaults to all sorted unique labels). Scores every condition against one shared pooled reference.

## Spatial data

- `spatial_key`: coordinates in `adata.obsm`.
- `spatial_range`: `"auto"`, one range, or `(contact, secreted)` in coordinate units.
- `sample_key`: column in `adata.obs` with the tissue section; needed for data with several sections.

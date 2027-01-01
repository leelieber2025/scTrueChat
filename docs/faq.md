# FAQ

## What input normalization does `scTrueChat` expect?

`scTrueChat` accepts either raw counts or log-normalized expression:

- If `adata.layers["counts"]` contains non-negative integer counts (or if
  `adata.X` contains raw integer counts with `max >= 2` or `max_row_sum > 10`),
  `scTrueChat` automatically applies library-size normalization (`1e4`) and
  `log1p`. You can override auto-detection explicitly with
  `input="counts"` or `input="lognorm"`.
- If `adata.X` (or the specified `layer` / `adata.raw`) is already
  log-normalized, it is detected and used directly without double-logging.
- A `ValueError` is raised if the matrix contains negative (scaled/z-scored)
  values or `NaN`/`Inf` entries; a warning is emitted if `adata.X` has fewer
  genes than `adata.raw` (for example, after subsetting to HVGs).

## Why is `expr_prop=0.0` the default?

In cytokine perturbation benchmarks (Parse 10M), requiring at least 10%
expressing cells (`expr_prop=0.1`) removes roughly half of true
cytokine-target responses, because functional cytokine receptors are often
detected in fewer than 10% of responding cells in scRNA-seq.

## When should I use `pathway_method="cellchat_sum"` instead of `"noisy_or"`?

`noisy_or` stays bounded in $[0, 1]$, which is convenient for single-condition
analysis. In strong perturbation experiments where `natmi_spec` exceeds `1.0`
in the stimulated condition, `noisy_or` clips individual terms at `1.0` and
can saturate; use `pathway_method="cellchat_sum"` (or `"sum"`) in that setting.

## How do I analyze multi-section spatial data?

Pass `sample_key="<section_column>"` alongside `spatial_key` to
`stc.tl.communicate`, `stc.tl.spatial_local_scores`,
`stc.tl.compare_conditions`, `stc.tl.compare_multi_conditions`, or
`stc.tl.compare_timecourse` (omitting `sample_key` on spatial data treats all
cells as one section and emits a warning; `sample_key` is required when
comparing spatial conditions). Neighbors are counted per possible cell pair
within each section and compared against a single fixed reference composition,
so proximity weights do not depend on capture rate or on the gain/loss of third
cell types. Each section with at least `min_cells_section` (default `20`) cells
of both types receives equal weight.

## When should I pass `donor_key` or `downstream` to `compare_conditions`?

Pass `donor_key` whenever you have biological replicates ($\ge 3$ paired donors
or $\ge 2$ donors per group) to obtain equal-cell-count donor-level pseudobulk
p-values and BH FDR (equalizing cell numbers within each donor for paired tests
and across donors for unpaired tests prevents sparse-gene small-sample bias).
Pass `downstream="nichenet"` (bundled offline human/mouse ligand-target prior),
`"progeny"`, or `"cytosig"` (requires `sctruechat[downstream]`) when you also
want to check whether receiver cell types show matching transcriptional
responses between conditions.

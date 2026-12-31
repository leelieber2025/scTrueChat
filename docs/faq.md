# FAQ

## What input normalization does `scTrueChat` expect?

Standard log-normalized expression (`sc.pp.normalize_total` followed by
`sc.pp.log1p`) in `adata.X`, or in a named layer passed via `layer=...`.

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

Pass `sample_key="<section_column>"` to `stc.tl.communicate` and
`stc.tl.spatial_local_scores`. Neighbor graphs and random-mixing baselines are
then computed within each section so overlapping coordinates from different
sections are never treated as neighbors.

## When should I pass `donor_key` or `downstream` to `compare_conditions`?

Pass `donor_key` whenever you have biological replicates ($\ge 3$ paired donors
or $\ge 2$ donors per group) to obtain donor-level pseudobulk p-values and BH
FDR. Pass `downstream="progeny"` or `"cytosig"` (requires
`sctruechat[downstream]`) when you also want to check whether receiver cell
types show matching transcriptional pathway responses between conditions.

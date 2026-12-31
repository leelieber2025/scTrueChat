# FAQ

## Why is `expr_prop=0.0` the default?

In perturbation benchmarks (Parse 10M), filtering at `expr_prop=0.1` removes
~50% of true cytokine–target responses because functional cytokine receptors
frequently have detection rates below 10% in scRNA-seq.

## What input normalization does `scTrueChat` expect?

Standard log-normalized expression (`sc.pp.normalize_total` + `sc.pp.log1p`) in
`adata.X` (or passed via `layer=...`).

# Method

## Why orthogonal row–column normalization?

Systematic perturbation benchmarks on **Parse 10M Human PBMC Cytokines**
(*ex vivo*, 85 cytokines × 22 `AIFI_L2` cell types) and **Mouse Immune
Dictionary** (*in vivo* lymph nodes, 71 cytokines × 17 cell types) established
three empirical principles:

1. **Row specificity (`natmi_spec`) answers *"who has the receptor?"***:
   normalizing a receptor's mean expression across cell types removes
   gene-level detection bias and consistently maximizes responder vs.
   non-responder AUROC across species.
2. **Transcriptome-wide column CDF (`scseq_cdf`) answers *"how strong is it?"***:
   evaluating each gene's mean against the full-transcriptome background
   distribution $\mathcal{N}(\mu_c, \sigma_c / \sqrt{n_c})$ of cell type $c$
   removes cell-type RNA-content and sample-size bias, maximizing Spearman
   response-magnitude ranking.
3. **Orthogonal rank product (`ortho_score`) combines both**:
   $$\text{ortho\_score} = \text{rank\_pct}(\text{natmi\_spec}) \times \text{rank\_pct}(\text{scseq\_cdf})$$
   Because both marginals are strongly skewed, parameter-free rank products
   outperform z-score sums and push Parse 10M per-cytokine AUROC from `0.720`
   (`scSeqComm`) / `0.697` (`NATMI`) to **`0.750`** (AUPRC `+0.074`).

## Why not `triMean`, `truncatedMean`, or `expr_prop = 0.1`?

Cytokine receptors are heavily zero-inflated in scRNA-seq (often expressed in
only 1%–15% of responder cells). Any symmetric right-tail trimming
(`triMean`, `truncatedMean(trim=0.1/0.05)`) or hard `expr_prop = 0.1` filter
cuts off the exact expressing subpopulation, dropping ~50% of true responses.
`scTrueChat` defaults to `expr_prop = 0.0` and retains full mean statistics.

## Size-invariant pathway aggregation & two-condition decomposition

- **Pathway aggregation**: `aggregate_pathways` uses `noisy_or`
  ($1 - \prod_{k \in P}(1 - s_k)$) by default instead of raw summation so
  pathways with many redundant LR pairs are not artificially inflated.
- **Two-condition comparison**: `compare_conditions` reports both
  **magnitude shift** (`log2fc_mean`, `delta_cdf`) and **specificity rewiring**
  (`delta_spec`) so global expression shifts are never cancelled by row
  normalization.

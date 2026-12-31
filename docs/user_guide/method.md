# Method

## Why orthogonal row–column normalization?

Two properties of the raw means blur cell-cell communication scores, and each
normalization removes one:

1. **Row specificity (`natmi_spec`) answers *"who has the receptor?"***:
   a gene's mean divided by its sum over cell types, which removes differences in
   detection between genes.
2. **Transcriptome-wide column CDF (`scseq_cdf`) answers *"how strong is it?"***:
   the gene's mean relative to the distribution $\mathcal{N}(\mu_c, \sigma_c)$ of all
   expression values in cell type $c$, which removes differences in RNA content.
   It is scaled by the standard deviation $\sigma_c$, not the standard error
   $\sigma_c / \sqrt{n_c}$, so it does not depend on the number of cells.
3. **Rank product (`ortho_score`) combines both**:
   $$\text{ortho\_score} = \text{rank\_pct}(\text{natmi\_spec}) \times \text{rank\_pct}(\text{scseq\_cdf})$$
   Values are rounded to 10 significant digits first, so that cell types with equal
   expression get equal ranks.

## Decoy receptors

Some receptors bind their ligand without passing a signal on: `IL1R2`, `IL13RA2`, the four
`ACKR` chemokine scavengers and `TNFRSF11B` (osteoprotegerin). Resources list them as receptors,
which scores a cell as *receiving* a ligand precisely because it carries what blocks that ligand.
In the bundled resources they are not receptors; they divide the productive interaction's receptor
expression through `co_I_receptor`, together with `IL18BP`, `IL22RA2` and the TRAIL decoys.
`use_cofactors=False` turns this off.

## Benchmark

Predicting which of 22 PBMC cell types respond to a cytokine (≥ 20 differentially
expressed genes, Parse 10M) from unstimulated cells. Mean AUROC per cytokine, current code:

| Scenario | `natmi_spec` | `ortho_score` | `scseq_cdf` |
|---|---|---|---|
| Cytokine added from outside (80 cytokines) | **0.694** | 0.660 | 0.655 |
| Produced by the cells themselves (71) | **0.690** | 0.667 | 0.612 |
| Same, `expr_prop=0.1` (29) | **0.707** | 0.664 | 0.616 |

Mouse Immune Dictionary (Cui et al. 2024), cytokine injected into a mouse, PBS lymph node cells
from GSE202186, 11 cell types annotated here from markers:

| Scenario | `natmi_spec` | `ortho_score` | `scseq_cdf` |
|---|---|---|---|
| Whole transcriptome, 17 cytokines evaluated | **0.613** | 0.552 | 0.541 |
| SuppTable9 cell-type means, 25 cytokines | **0.651** | 0.642 | 0.598 |

- `natmi_spec` alone predicts responders better than `ortho_score` in every scenario of both
  species (paired Wilcoxon p = 0.0003, 0.013 and 0.023 in human; p = 0.06 in mouse cells, where
  only 17 cytokines can be evaluated; no difference on the mouse panel).
- The second normalization adds nothing on its own evidence: on the human data a rank product of
  NATMI with the standard-deviation CDF reaches 0.693, against 0.697 for NATMI alone.
- Earlier versions of this page reported 0.750. That value combined NATMI with LIANA's
  scSeqComm score, which uses the standard error and therefore favors abundant cell types.
  Abundant cell types also have more detectable differentially expressed genes: the number
  of cells alone, without any expression, reaches 0.711, and NATMI × number of cells 0.786.
- Pathway level (75 cytokines): `noisy_or` 0.709 and `cellchat_sum` 0.709, compared with 0.611
  for CellChat v2 with `triMean` and 0.624 with `trim = 0.1`: +0.098 AUROC (paired Wilcoxon
  p = 2.8e-5, 48 of 70 cytokines) and +0.085 against `trim = 0.1` (p = 3.5e-4). Aggregating a
  pathway's pairs is also what lifts the LR level: the same scores read pair by pair give 0.694.

## Why not `triMean`, `truncatedMean`, or `expr_prop = 0.1`?

Cytokine receptors are heavily zero-inflated in scRNA-seq (often expressed in
only 1%–15% of responder cells). Any symmetric right-tail trimming
(`triMean`, `truncatedMean(trim=0.1/0.05)`) or hard `expr_prop = 0.1` filter
cuts off the exact expressing subpopulation, dropping ~50% of true responses.
`scTrueChat` defaults to `expr_prop = 0.0` and retains full mean statistics.

## Pathway aggregation & two-condition decomposition

- **Pathway aggregation**: `aggregate_pathways` uses `noisy_or`
  ($1 - \prod_{k \in P}(1 - s_k)$) by default, which stays in $[0, 1]$. It still grows with
  the number of LR pairs and approaches 1 for pathways with many pairs, so compare the same
  pathway between cell types or conditions rather than different pathways.
- **Two-condition comparison**: `compare_conditions` reports both
  **magnitude shift** (`log2fc_mean`, `delta_cdf`) and **specificity rewiring**
  (`delta_spec`) so global expression shifts are not cancelled by row
  normalization. To keep sparse receptors without an expression cutoff, every pair
  detected in either condition is scored in both, on percentiles of a shared pooled
  (A + B) reference that reach 0 continuously as expression does. Scores are averaged
  over random subsets with equal cell numbers per cell type (`n_draws`), because more
  cells alone detect more sparse genes.
- **Donor tests**: a donor with too few cells of a cell type is missing for its pairs,
  not zero. Pairs with too few measured donors get `NaN`.
- **Spatial data**: a pair's weight compares how often the two cell types are neighbors with
  random mixing: 0 never, 0.5 as in random mixing, towards 1 when enriched. With several
  tissue sections, pass `sample_key`; neighbors and random mixing are then evaluated within
  sections.
- **Data-driven cascades**: with `diff_lr`, `infer_cascades` keeps `S -L1-> Y -L2-> X` if the
  first hop is stronger in condition B and `Y` upregulates `L2`. Both changes occur together;
  this does not show that `L1` induces `L2`.

# Method

## Default scoring: sqrt-stabilized soft-complex NATMI (`natmi_spec`)

`natmi_spec` is the default primary score across `communicate`, pathway
aggregation, differential comparison, spatial scoring, and cascade inference:

1. **Per-subunit `sqrt(mean)` NATMI specificity**: for each ligand or receptor
   subunit $g$, take $\sqrt{\max(\bar{x}_{c,g}, 0)}$ and divide by its sum
   across cell types. The square root stabilizes extreme expression outliers
   while removing gene-specific capture differences.
2. **Soft geometric mean across heteromeric subunits**: for multi-subunit
   complexes, combine subunit specificities with
   $\exp(\text{mean}(\log(s + \varepsilon))) - \varepsilon$ where
   $\varepsilon = 0.01 / n_{\text{ct}}$ (and strictly $0$ when all subunits are
   unexpressed). This rescues single-subunit scRNA-seq dropout instead of
   zeroing out the entire complex.
3. **Cofactor modulation & row normalization**: multiply by CellChat v2
   cofactor factors $(1 + \text{agonist}) / (1 + \text{antagonist})$ and
   row-normalize across cell types (or against the shared pooled reference in
   `compare_conditions` / `compare_multi_conditions`).

Alongside `natmi_spec`, `communicate` also reports two cell-count-invariant
diagnostics:

- **Transcriptome-wide column CDF (`scseq_cdf`)**: normal CDF of the gene mean
  relative to $\mathcal{N}(\mu_c, \sigma_c)$ of all expression values in cell
  type $c$ (scaled by the standard deviation $\sigma_c$, not the standard error
  $\sigma_c / \sqrt{n_c}$, so it does not depend on cell count).
- **Rank product (`ortho_score`)**:
  $$\text{ortho\_score} = \text{rank\_pct}(\text{natmi\_spec}) \times \text{rank\_pct}(\text{scseq\_cdf})$$
  rounded to 10 significant digits first so equal expression ties cleanly.

## Decoy receptors

Some receptors bind their ligand without passing a signal on: `IL1R2`, `IL13RA2`, the four
`ACKR` chemokine scavengers and `TNFRSF11B` (osteoprotegerin). Resources list them as receptors,
which scores a cell as *receiving* a ligand precisely because it carries what blocks that ligand.
In the bundled resources they are not receptors; they divide the productive interaction's receptor
expression through `co_I_receptor`, together with `IL18BP`, `IL22RA2` and the TRAIL decoys.
`use_cofactors=False` turns this off.

## Benchmark

Predicting which of 22 PBMC cell types respond to a cytokine (≥ 20 differentially
expressed genes, Parse 10M) from unstimulated cells (`min_expr_cells=5` with
adaptive small-cluster floor and multi-subunit co-expression filtering).

To isolate the **scoring algorithm** from ligand-receptor database coverage, the
controlled head-to-head benchmark below evaluates all methods on the exact same
`liana:consensus` resource (339 cytokine LR pairs). Mean AUROC per cytokine,
current code:

| Scenario (`resource="liana:consensus"`) | `natmi_spec` | `ortho_score` | `scseq_cdf` |
|---|---|---|---|
| Cytokine added from outside (76 detected cytokines) | **0.726** | 0.687 | 0.669 |
| Produced by the cells themselves (47) | **0.751** | 0.715 | 0.659 |
| Same, `expr_prop=0.1` (26) | **0.716** | 0.677 | 0.621 |

On the exact matched 80-cytokine exogenous set (`resource="liana:consensus"`,
`expr_prop=0.0`), `scTrueChat` (`natmi_spec`) reaches **0.715 AUROC** and
**0.666 AUPRC** (highest AUPRC among all 10 methods; **0.721 AUROC / 0.674
AUPRC** with `denoise=True`), matching `scSeqComm` in AUROC (0.720 vs. 0.715,
paired Wilcoxon p = 0.994, without `scSeqComm`'s cell-count bias) and
significantly outperforming the other 8 baseline methods (`NATMI` 0.697, p = 0.041;
`CellPhoneDB` / `SingleCellSignalR` / `GeometricMean` / `Connectome` 0.679,
p = 0.015; `Connectome scaled` 0.678, p = 0.003; `log2FC` 0.631, p < 1e-4;
`CellChat` 0.587, p < 1e-4).

**Default resource (`resource=None`):** when `liana` is installed, `scTrueChat`
loads `liana:consensus` (human, 4,624 pairs) or `liana:mouseconsensus` (mouse,
3,989 pairs) at runtime and transfers CellChatDB v2 cofactor, pathway, and
annotation metadata from `sctruechat_{species}` via exact name match then full
subunit-set match (603 human / 566 mouse LIANA pairs receive cofactor
annotations). Out-of-the-box `stc.tl.communicate(adata, groupby)` reaches
**0.714 AUROC / 0.666 AUPRC** on Parse 10M (80 cytokines) and **0.721 AUROC /
0.729 AUPRC** on Mouse Immune Dictionary (`GSE202186`, DEG ≥ 20, with
`species="mouse"`). If `liana` is not installed, `scTrueChat` warns and falls
back automatically to the bundled offline `sctruechat_human` / `sctruechat_mouse`
resource (CellChatDB v2 + supplement; 0.676 AUROC on 67 detected Parse 10M
cytokines, 0.647 across all 80).

Mouse Immune Dictionary (Cui et al. 2024), cytokine injected into a mouse, PBS
lymph node cells from GSE202186 (11 cell types annotated from markers, DEG ≥ 20,
evaluated on `liana:mouseconsensus`):

| Scenario (`resource="liana:mouseconsensus"`) | `natmi_spec` | `ortho_score` | `scseq_cdf` |
|---|---|---|---|
| Whole transcriptome, 17 cytokines evaluated | **0.721** | 0.592 | 0.549 |
| SuppTable9 cell-type means, 25 cytokines | **0.643** | 0.644 | 0.598 |

- `natmi_spec` predicts responders significantly better than `ortho_score` in
  human Parse 10M (paired Wilcoxon p = 0.0001 exogenous, p = 0.005 endogenous)
  and mouse whole-transcriptome cells (p = 0.0029; +0.137 AUROC over receptor
  mean), with no significant difference on the 186-gene mouse panel (p = 0.837).
- Earlier versions of this page reported 0.750 on exogenous Parse 10M by fusing
  NATMI with LIANA's `scSeqComm` score, which uses standard error and therefore
  favors abundant cell types (cell count alone without expression reaches 0.711).
- Pathway level (75 cytokines): `noisy_or` 0.709 and `cellchat_sum` 0.709,
  compared with 0.611 for CellChat v2 with `triMean` (+0.098 AUROC, paired
  Wilcoxon p = 2.8e-5) and 0.624 with `trim = 0.1` (+0.085, p = 3.5e-4).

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
  (A + B) reference that reach 0 continuously as expression does. A cell type missing in one
  condition enters the reference with its expression in the other, so its absence does not
  rescale the remaining scores. Scores are averaged
  over random subsets with equal cell numbers per cell type (`n_draws`), because more
  cells alone detect more sparse genes.
- **Donor tests**: `sqrt(mean)` of a sparse gene is biased towards 0 in small samples, so
  samples with fewer cells would otherwise look less active. Donors are therefore scored at
  equal cell numbers per cell type. Paired tests equalize the samples of each donor only, which
  keeps most cells. Unpaired tests draw all donors down to the one with the fewest cells above
  `min_cells`, so a few small donors limit their power; raise `min_cells` to leave such donors
  out. A donor with too few cells of a cell type is missing for its pairs, not zero. Pairs with too few measured donors get `NaN`.
- **Spatial data**: a pair's weight compares how often the two cell types are neighbors with
  random mixing: 0 never, 0.5 as in random mixing, towards 1 when enriched. Neighbors are
  counted per possible pair of cells and compared with a tissue of fixed reference composition,
  so the weight does not depend on how many cells were captured or on which other cell types a
  section holds. With several
  tissue sections, pass `sample_key`; neighbors and random mixing are then evaluated within
  sections. Each section with at least `min_cells_section` cells of both types has equal weight,
  because sections, like donors, are replicates. Comparisons between conditions combine this
  with the shared reference, equal cell numbers and donor tests.
- **Data-driven cascades**: with `diff_lr`, `infer_cascades` keeps `S -L1-> Y -L2-> X` if the
  first hop is stronger in condition B and `Y` upregulates `L2`. Both changes occur together;
  this does not show that `L1` induces `L2`.

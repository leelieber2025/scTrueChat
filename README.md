# scTrueChat

[![Python versions](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://github.com/leelieber2025/scTrueChat)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**scTrueChat** is a pure-Python **cell–cell communication (CCC)** framework for dissociated single-cell RNA-seq. It combines cell-count-invariant orthogonal row–column normalization, CellChatDB v2 cofactors and pathway aggregation, donor-level differential testing, 2-hop paracrine cascade inference, and CellChat-style visualizations without any R dependency.

> **Scope note:** `scTrueChat` is designed for **dissociated scRNA-seq** (`AnnData`). It does **not** currently incorporate spatial coordinates or physical diffusion distances (for spatial CCC, see COMMOT or SpatialCellChat).

## Key Capabilities

1. **Orthogonal Row–Column Scoring (`stc.tl.communicate`)**:
   - Pairs **NATMI row specificity** (`natmi_spec`: fraction of a ligand/receptor's expression carried by each cell type) with **scSeqComm transcriptome-wide column CDF** (`scseq_cdf`: normal CDF scaled by each cell type's full-transcriptome **standard deviation**, invariant to cell-type abundance) via a rank product (`ortho_score`, supporting `rank_scope="interaction"` or `"global"`).
   - Defaults to `expr_prop=0.0` with no upper-tail trimming (`triMean` / `truncatedMean`), preserving sparse cytokine receptors; automatically uses contingency-table **Pearson standardized residuals** on targeted panels (`< 500` genes).
   - Applies **CellChatDB v2 cofactor modulation** (`agonist`, `antagonist`, `co_A_receptor`, `co_I_receptor`), optional cofactor-consistent permutation p-values + BH FDR (`n_perms > 0`, off by default), and automatically stores pathway networks and signaling role centrality in `adata.uns`.
2. **Curated LR, Cofactor & Relay Resources (`stc.db`)**:
   - Default `sctruechat_human` / `sctruechat_mouse`: official **CellChatDB v2** (3,233 human / 3,379 mouse interactions + cofactor tables) enriched with 2019–2025 literature- and perturbation-validated pairs (IFN-λ1/2/3/4, IL-35, IL-17D–CD93, IL-1Ra, IL-36Ra, FGL1–LAG3, CD24–SIGLEC10, VISTA–PSGL-1, GDF15–GFRAL/RET, Decorin, Noggin).
   - Also supports `cellchat_human`, `cellchat_mouse`, `liana:<name>`, custom DataFrames, and bundled perturbation-derived relay priors (`load_relay_prior`, 382 pairs).
3. **Pathway Aggregation & Two-Condition Differential CCC (`stc.tl.aggregate_pathways`, `stc.tl.compare_conditions`)**:
   - Vectorized `noisy_or` (default, bounded in `[0, 1]`), `cellchat_sum`, `max`, and `mean` pathway pooling, plus `networkx`-based `signaling_roles` (Sender, Receiver, Mediator, Influencer).
   - **Pooled-reference (`A + B`) normalization** handling condition-specific cell types safely and separating **Magnitude Shift** (`delta_cdf`, `log2fc_mean`, `log2fc_ligand`) from **Specificity Rewiring** (`delta_spec`), with optional **`donor_key` pseudobulk statistical testing** on `log1p(lr_means)` + BH FDR.
4. **2-Hop Paracrine Cascade Inference (`stc.tl.infer_cascades`)**:
   - Decomposes signaling into `direct_score` (1-hop), `indirect_score` (2-hop), and `top_mediator` via **Mode A** (two-condition data-driven using pure ligand upregulation `log2fc_ligand`) or **Mode B** (single-condition perturbation relay prior).
5. **CellChat-Style Visualizations (`stc.pl`)**:
   - `dotplot`, `circle_plot`, `chord_plot` (`pycirclize`), dual-panel `info_flow`, `diff_heatmap` & `signaling_roles_heatmap` with marginal barplots, `rewiring_scatter`, and 3-column `cascade_sankey`.

## Positioning vs. Existing CCC Frameworks

| Framework | Language | Default Cutoff / Trimming | Pathway Layer | Donor-Level Diff Testing | 2-Hop Cascades | Spatial Support |
|---|---|---|---|---|---|---|
| **scTrueChat** | Pure Python | `expr_prop=0.0`, no upper-tail trim | Built-in CellChatDB v2 (`noisy_or`/`sum`) | Pooled ref + `donor_key` pseudobulk FDR | Built-in (`infer_cascades`) | No |
| **CellChat v2** | R | `triMean` / `truncatedMean` | Built-in CellChatDB v2 (`sum`) | Multi-object comparison (cell-level) | No | Yes (v2/v3) |
| **LIANA** | Python / R | `expr_prop=0.1` | External | Via `liana.multi` / decoupler | No | Yes (LIANA+) |
| **CellPhoneDB** | Python | `threshold=0.1` + permutation | Limited | Separate runs | No | Microenvironments |
| **NicheNet** | R | DE-based receiver targets | Prior ligand–target | Condition DE-driven | Prior intracellular | No |
| **COMMOT** | Python | Optimal transport | CellChatDB | Spatial comparison | No | Yes (core) |

## Install

```bash
# Install directly from GitHub:
pip install "git+https://github.com/leelieber2025/scTrueChat.git"

# With chord diagram support (pycirclize):
pip install "sctruechat[plot] @ git+https://github.com/leelieber2025/scTrueChat.git"

# Local editable install for development:
git clone https://github.com/leelieber2025/scTrueChat.git
cd scTrueChat
pip install -e ".[dev,plot]"
```

## Quickstart

```python
import sctruechat as stc

# 1. Single-condition CCC + integrated pathway & signaling-role layers
lr_res = stc.tl.communicate(adata, groupby="cell_type", resource="sctruechat_human")
pw_res = adata.uns["sctruechat"]["pathway_res"]
roles = adata.uns["sctruechat"]["signaling_roles"]

# 2. Two-condition differential communication (pooled reference + donor pseudobulk FDR)
diff = stc.tl.compare_conditions(
    adata,
    groupby="cell_type",
    condition_key="condition",
    condition_a="control",
    condition_b="treated",
    donor_key="donor",
)

# 3. 2-hop paracrine cascades (Mode A: data-driven; Mode B: relay_prior="human")
cascades = stc.tl.infer_cascades(adata, diff_lr=diff["lr"])

# 4. Publication-grade CellChat-style visualizations
stc.pl.dotplot(adata, top_n=20)
stc.pl.circle_plot(adata, pathway="TNF")
stc.pl.chord_plot(adata, pathway="TNF")
stc.pl.signaling_roles_heatmap(adata, pattern="outgoing")
stc.pl.info_flow(diff["pathway"], condition_a_label="Control", condition_b_label="Treated")
stc.pl.diff_heatmap(diff["pathway"], pathway="TNF")
stc.pl.rewiring_scatter(diff["pathway"])
stc.pl.cascade_sankey(cascades, top_n=15)
```

## Output Columns Summary

- **`lr_res`** (`stc.tl.communicate`): `source`, `target`, `interaction_name`, `pathway_name`, `ligand`, `receptor`, `annotation`, `ligand_mean`, `receptor_mean`, `ligand_prop`, `receptor_prop`, `ligand_spec`, `receptor_spec`, `ligand_cdf`, `receptor_cdf`, `lr_means`, `natmi_spec`, `scseq_cdf`, `ortho_score` (plus `pearson_resid` on `<500`-gene panels, and `pvalue`/`fdr` when `n_perms > 0`).
- **`pathway_res`** (`stc.tl.aggregate_pathways`): `source`, `target`, `pathway_name`, `pathway_score`, `natmi_spec`, `scseq_cdf`, `n_interactions`.
- **`signaling_roles`** (`stc.tl.signaling_roles`): `pathway_name`, `cell_type`, `sender`, `receiver`, `mediator`, `influencer` (and `*_norm`).
- **`compare_conditions`**: `{"lr", "pathway"}` with `*_a`, `*_b`, `log2fc_mean`, `log2fc_ligand`, `delta_cdf`, `delta_spec`, `delta_ortho`/`delta_pathway` (plus `pvalue`, `fdr` when `donor_key` is provided).
- **`infer_cascades`**: `{"paths", "summary"}` with `direct_score`, `indirect_score`, `total_score`, `indirect_fraction`, `top_mediator`.

## Tutorials

Executed notebooks on CellChat's official Human Skin Atopic Dermatitis (`NL` vs. `LS`) dataset:
- [Tutorial 1: Single-Dataset Analysis (`LS`)](docs/tutorials/01_single_dataset.ipynb)
- [Tutorial 2: Two-Condition Comparison (`NL` vs. `LS`)](docs/tutorials/02_compare_conditions.ipynb)

## Status

**0.0.1.** Import as `import sctruechat as stc`. Core namespaces: `stc.db`, `stc.tl`, `stc.pl`.

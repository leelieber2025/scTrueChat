# scTrueChat

[![Python versions](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://github.com/leelieber2025/scTrueChat)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**scTrueChat** is a pure-Python **cell–cell communication (CCC)** framework for single-cell and spatial transcriptomics. It combines cell-count-invariant orthogonal row–column normalization, CellChatDB v2 cofactors and pathway aggregation, spatial proximity weighting & local hotspot mapping, donor-level differential testing, 2-hop paracrine cascade inference, and CellChat-style visualizations without any R dependency.

## Key Capabilities

1. **Row-Specificity Primary Scoring + Column Diagnostics (`stc.tl.communicate`)**:
   - Uses **NATMI row specificity** (`natmi_spec`: fraction of a ligand/receptor's expression carried by each cell type) as the default primary score, alongside **scSeqComm transcriptome-wide column CDF** (`scseq_cdf`: normal CDF scaled by each cell type's full-transcriptome standard deviation) and optional rank product (`ortho_score`, supporting `rank_scope="interaction"` or `"global"`).
   - Defaults to `expr_prop=0.0` with no upper-tail trimming (`triMean` / `truncatedMean`), preserving sparse cytokine receptors; automatically uses contingency-table **Pearson standardized residuals** on targeted panels (`< 500` genes).
   - Applies **CellChatDB v2 cofactor modulation** (`agonist`, `antagonist`, `co_A_receptor`, `co_I_receptor`), optional cofactor-consistent permutation p-values + BH FDR (`n_perms > 0`, off by default), and automatically stores pathway networks and signaling role centrality in `adata.uns`.
2. **Curated LR, Cofactor & Relay Resources (`stc.db`)**:
   - Default `sctruechat_human` / `sctruechat_mouse`: official **CellChatDB v2** (3,183 human / 3,338 mouse interactions + cofactor tables; decoy receptors such as `IL1R2`, `IL13RA2` and the `ACKR` scavengers act as inhibitors instead of receptors) enriched with 2019–2025 literature- and perturbation-validated pairs (IFN-λ1/2/3/4, IL-35, IL-17D–CD93, IL-1Ra, IL-36Ra, FGL1–LAG3, CD24–SIGLEC10, VISTA–PSGL-1, GDF15–GFRAL/RET, Decorin, Noggin).
   - Also supports `cellchat_human`, `cellchat_mouse`, `liana:<name>`, custom DataFrames, and bundled perturbation-derived relay priors (`load_relay_prior`, 382 pairs).
3. **Pathway Aggregation & Two-Condition Differential CCC (`stc.tl.aggregate_pathways`, `stc.tl.compare_conditions`)**:
   - Vectorized `noisy_or` (default, bounded in `[0, 1]`), `cellchat_sum` / `sum` (recommended when comparing strongly upregulated conditions where `noisy_or` can saturate at `1.0`), `max`, and `mean` pathway pooling, plus `networkx`-based `signaling_roles` (Sender, Receiver, Mediator, Influencer).
   - **Pooled-reference (`A + B`) scoring at equal cell numbers**: sparse receptors are kept, and sequencing more cells does not look like more signaling. Separates **Magnitude Shift** (`delta_cdf`, `log2fc_mean`, `log2fc_ligand`) from **Specificity Rewiring** (`delta_spec`), with optional **`donor_key` pseudobulk statistical testing** on `log1p(lr_means)` + BH FDR.
4. **Spatial Transcriptomics Support (`spatial_key="spatial"`, `stc.tl.spatial_local_scores`, `stc.pl.spatial_signal`)**:
   - $O(N \log N)$ truncated Gaussian spatial kernel via `scipy.spatial.cKDTree` with coordinate-scale-invariant auto ranges (`1.8×` 1-NN for `Cell-Cell Contact`/`ECM-Receptor`, `6.0×` 1-NN for `Secreted Signaling`) and contact enrichment weights (`spatial_weight`, `spatial_score`).
   - Per-spot/cell local LR coupling scores and 2-panel tissue hotspot plots (`pl.spatial_signal`).
5. **2-Hop Paracrine Cascade Inference (`stc.tl.infer_cascades`)**:
   - Decomposes signaling into `direct_score` (1-hop), `indirect_score` (2-hop), and `top_mediator` via **Mode A** (two-condition data-driven using pure ligand upregulation `log2fc_ligand`) or **Mode B** (single-condition perturbation relay prior).
6. **CellChat-Style Visualizations (`stc.pl`)**:
   - Color styles: `pl.set_style("nature" | "science" | "cell" | "cellchat")`.
   - Networks: `circle_plot`, `hierarchy_plot`, `chord_plot`, `chord_gene_plot`, `network_heatmap`; L-R pairs: `dotplot`, `contribution`.
   - Signaling roles: `signaling_roles_network`, `signaling_roles_heatmap`, `signaling_roles_scatter`.
   - Two conditions: `compare_interactions`, `info_flow`, `compare_networks`, `diff_circle_plot`, `diff_heatmap`, `diff_dotplot`, `signaling_changes_scatter`.
   - scTrueChat-specific: `rewiring_scatter`, `cascade_sankey`.
   - Spatial: `spatial_cells`, `spatial_network`, `spatial_feature`, `spatial_coexpression`, `spatial_signal`.

## Positioning vs. Existing CCC Frameworks

| Framework | Language | Default Cutoff / Trimming | Pathway Layer | Donor-Level Diff Testing | 2-Hop Cascades | Spatial Support |
|---|---|---|---|---|---|---|
| **scTrueChat** | Pure Python | `expr_prop=0.0`, no upper-tail trim | Built-in CellChatDB v2 (`noisy_or`/`sum`) | Pooled ref + `donor_key` pseudobulk FDR | Built-in (`infer_cascades`) | Yes (`cKDTree` proximity + local hotspots) |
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

# 2. Two-condition differential communication (pooled reference, equal cell numbers, donor pseudobulk FDR)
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
stc.pl.circle_plot(adata, pathway="TNF")
stc.pl.hierarchy_plot(adata, pathway="TNF", receivers=["CD4 T", "CD8 T"])
stc.pl.chord_plot(adata, pathway="TNF")
stc.pl.chord_gene_plot(adata, pathways=["TNF", "CCL"])
stc.pl.network_heatmap(adata, pathway="TNF")
stc.pl.dotplot(adata, top_n=20)
stc.pl.contribution(adata, pathway="TNF")
stc.pl.signaling_roles_network(adata, pathway="TNF")
stc.pl.signaling_roles_heatmap(adata, pattern="outgoing")
stc.pl.signaling_roles_scatter(adata)

labels = dict(condition_a_label="Control", condition_b_label="Treated")
stc.pl.compare_interactions(diff["lr"], **labels)
stc.pl.info_flow(diff["pathway"], **labels)
stc.pl.diff_circle_plot(diff["pathway"], pathway="TNF")
stc.pl.diff_heatmap(diff["pathway"], pathway="TNF")
stc.pl.diff_dotplot(diff["lr"], direction="up", **labels)
stc.pl.signaling_changes_scatter(diff["pathway"], cell_type="CD4 T", **labels)
stc.pl.rewiring_scatter(diff["pathway"])
stc.pl.cascade_sankey(cascades, top_n=15)

# Spatial data: coordinates in adata.obsm["spatial"]
stc.tl.communicate(adata, groupby="cell_type", spatial_key="spatial")
stc.pl.spatial_cells(adata, "cell_type")
stc.pl.spatial_network(adata, pathway="CXCL")
stc.pl.spatial_feature(adata, ["CXCL12", "CXCR4"])
stc.pl.spatial_coexpression(adata, "CXCL12_CXCR4")
stc.pl.spatial_signal(adata, "CXCL12_CXCR4", groupby="cell_type")
```

## Output Columns Summary

- **`lr_res`** (`stc.tl.communicate`): `source`, `target`, `interaction_name`, `pathway_name`, `ligand`, `receptor`, `annotation`, `ligand_mean`, `receptor_mean`, `ligand_prop`, `receptor_prop`, `ligand_spec`, `receptor_spec`, `ligand_cdf`, `receptor_cdf`, `lr_means`, `natmi_spec`, `scseq_cdf`, `ortho_score` (plus `pearson_resid` on `<500`-gene panels, and `pvalue`/`fdr` when `n_perms > 0`).
- **`pathway_res`** (`stc.tl.aggregate_pathways`): `source`, `target`, `pathway_name`, `pathway_score`, `natmi_spec`, `scseq_cdf`, `n_interactions`.
- **`signaling_roles`** (`stc.tl.signaling_roles`): `pathway_name`, `cell_type`, `sender`, `receiver`, `mediator`, `influencer` (and `*_norm`).
- **`compare_conditions`**: `{"lr", "pathway"}` with `*_a`, `*_b`, `log2fc_mean`, `log2fc_ligand`, `delta_cdf`, `delta_spec`, `delta_ortho`/`delta_pathway`, `detection_a/b`, `composition` (plus `pvalue`, `fdr` when `donor_key` is provided).
- **`infer_cascades`**: `{"paths", "summary"}` with `direct_score`, `indirect_score`, `total_score`, `indirect_fraction`, `top_mediator`.

## Tutorials

Executed notebooks on CellChat's official Human Skin Atopic Dermatitis (`NL` vs. `LS`) dataset:
- [Tutorial 1: Single-Dataset Analysis (`LS`)](docs/tutorials/01_single_dataset.ipynb)
- [Tutorial 2: Two-Condition Comparison (`NL` vs. `LS`)](docs/tutorials/02_compare_conditions.ipynb)

## Status

**0.1.2.** Import as `import sctruechat as stc`. Core namespaces: `stc.db`, `stc.tl`, `stc.pl`.

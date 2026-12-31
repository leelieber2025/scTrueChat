# scTrueChat

[![Python versions](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://github.com/leelieber2025/scTrueChat)
[![Documentation Status](https://readthedocs.org/projects/sctruechat/badge/?version=latest)](https://sctruechat.readthedocs.io/en/latest/?badge=latest)
[![CI](https://github.com/leelieber2025/scTrueChat/actions/workflows/tests.yml/badge.svg)](https://github.com/leelieber2025/scTrueChat/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**scTrueChat** is a pure-Python package for cell-cell communication (CCC)
analysis in single-cell and spatial transcriptomics:

1. **Ligand-receptor scoring (`stc.tl.communicate`)**: scores pairs with
   square-root-stabilized, soft-complex NATMI specificity (`natmi_spec`,
   default) at `expr_prop=0.0` without upper-tail trimming, preserving sparse
   cytokine receptors and retaining signal when one subunit of a complex drops
   out. CellChatDB v2 cofactors (with decoy receptors modeled as inhibitors)
   and cell-count-invariant column diagnostics (`scseq_cdf`) are included.
2. **Pathways, signaling roles, and patterns (`stc.tl.aggregate_pathways`, `signaling_roles`, `identify_patterns`)**:
   uses bundled human and mouse resources (`sctruechat_human` and
   `sctruechat_mouse`: CellChatDB v2 with curated additions) for `noisy_or` or
   `sum` pathway pooling, network centrality roles, and NMF signaling patterns.
3. **Differential and multi-condition analysis (`stc.tl.compare_conditions`, `compare_multi_conditions`)**:
   scores conditions on a shared pooled reference with equal cell counts per
   cell type, optional donor-level pseudobulk FDR (`donor_key`), and optional
   receiver downstream activity (`downstream="progeny"` or `"cytosig"` via
   `decoupler`).
4. **Spatial proximity and two-hop cascades (`spatial_key`, `stc.tl.infer_cascades`)**:
   weights communication by $O(N \log N)$ `cKDTree` proximity (2D or 3D, with
   `sample_key` for multi-section data), maps local interaction hotspots,
   infers two-hop paracrine cascades, and provides CellChat-style plots
   (`stc.pl`).

Docs: [Read the Docs](https://sctruechat.readthedocs.io/en/latest/).

## Requirements

- Python 3.10+ (tested on 3.10–3.12)
- An `AnnData` object with log-normalized expression in `.X` (or a `layer`) and
  cell-type labels in `adata.obs[groupby]`
- Optional: 2D or 3D spatial coordinates in `adata.obsm["spatial"]`

## Install

```bash
pip install "git+https://github.com/leelieber2025/scTrueChat.git"
# Optional extras: [plot] (pycirclize chord diagrams), [downstream] (decoupler)
```

Details: [installation guide](https://sctruechat.readthedocs.io/en/latest/installation.html).

## First run

```python
import sctruechat as stc

# Single-condition CCC with pathway and signaling-role summaries
lr = stc.tl.communicate(adata, groupby="cell_type", resource="sctruechat_human")
pw = adata.uns["sctruechat"]["pathway_res"]
roles = adata.uns["sctruechat"]["signaling_roles"]

stc.pl.circle_plot(adata, pathway="TNF")
stc.pl.dotplot(adata, top_n=20)
```

Two-condition comparison with a pooled reference, donor-level pseudobulk FDR,
and optional receiver downstream activity:

```python
diff = stc.tl.compare_conditions(
    adata,
    groupby="cell_type",
    condition_key="condition",
    condition_a="control",
    condition_b="treated",
    donor_key="donor",
    downstream="progeny",  # optional; requires sctruechat[downstream]
)
stc.pl.info_flow(diff["pathway"])
```

Spatial transcriptomics (2D or 3D coordinates in `adata.obsm["spatial"]`):

```python
stc.tl.communicate(adata, groupby="cell_type", spatial_key="spatial", sample_key="section")
stc.pl.spatial_signal(adata, "CXCL12_CXCR4", groupby="cell_type")
```

Two-hop paracrine cascades:

```python
cascades = stc.tl.infer_cascades(adata, diff_lr=diff["lr"])  # or relay_prior="human"
stc.pl.cascade_sankey(cascades, top_n=15)
```

## Status

**0.1.2.** Import as `import sctruechat as stc` and use `stc.db`, `stc.tl`, and
`stc.pl`. See the
[API reference](https://sctruechat.readthedocs.io/en/latest/api/index.html).

## Next steps

1. [Installation](https://sctruechat.readthedocs.io/en/latest/installation.html)
2. [Quickstart](https://sctruechat.readthedocs.io/en/latest/quickstart.html)
3. [Tutorials](https://sctruechat.readthedocs.io/en/latest/tutorials/01_single_dataset.html)
4. [FAQ](https://sctruechat.readthedocs.io/en/latest/faq.html) if something looks unexpected

## License

Software: [Apache License 2.0](LICENSE).

## Author

**Zhao Li (李钊)**  
Email: [leelieber@gmail.com](mailto:leelieber@gmail.com)

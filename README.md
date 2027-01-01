# scTrueChat

[![PyPI version](https://img.shields.io/pypi/v/sctruechat.svg)](https://pypi.org/project/sctruechat/)
[![PyPI downloads](https://img.shields.io/pepy/dt/sctruechat.svg?label=PyPI%20downloads)](https://pepy.tech/project/sctruechat)
[![Python versions](https://img.shields.io/pypi/pyversions/sctruechat.svg)](https://pypi.org/project/sctruechat/)
[![Documentation Status](https://readthedocs.org/projects/sctruechat/badge/?version=latest)](https://sctruechat.readthedocs.io/en/latest/?badge=latest)
[![CI](https://github.com/leelieber2025/scTrueChat/actions/workflows/tests.yml/badge.svg)](https://github.com/leelieber2025/scTrueChat/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25843082.svg)](https://doi.org/10.5281/zenodo.25843082)

Pure-Python cell-cell communication (CCC) analysis for single-cell and spatial
transcriptomics.

- **Ligand-receptor scoring (`stc.tl.communicate`)**: square-root-stabilized,
  soft-complex NATMI specificity at `expr_prop=0.0` using LIANA consensus +
  CellChatDB v2 cofactors by default (with automatic offline fallback to
  bundled `sctruechat_human` / `sctruechat_mouse`).
- **Pathways, roles, and patterns**: `noisy_or` / `sum` pathway pooling,
  network centrality roles, and NMF signaling patterns.
- **Differential, multi-condition, and timecourse analysis**: pooled-reference
  scoring at equal cell counts (unaffected by missing cell types), equal-cell
  donor-level pseudobulk FDR, two-way `time × treatment` interaction tests
  (`stc.tl.compare_timecourse`), multi-section spatial comparisons
  (`spatial_key`, `sample_key`, `min_cells_section`), and optional receiver
  downstream target validation (`downstream="nichenet"`, `"progeny"`, or
  `"cytosig"` via `decoupler`).
- **Spatial and two-hop cascades**: 2D/3D `cKDTree` proximity weighting
  invariant to capture rate and third cell types, local hotspots, two-hop
  paracrine cascades, CellChat-style plots (`stc.pl`), and editable Arial
  PDF/SVG export (`stc.pl.save_fig`).

Full documentation: **[sctruechat.readthedocs.io](https://sctruechat.readthedocs.io/en/latest/)**.

## Install

Requires Python 3.10+ and an `AnnData` object with raw counts (in
`adata.layers["counts"]` or `adata.X`, auto-normalized internally) or
log-normalized expression in `adata.X`.

```bash
pip install sctruechat
# Optional extras: pip install "sctruechat[plot,downstream]"
```

## Quickstart

```python
import sctruechat as stc

# Single condition (uses LIANA consensus + cofactors by default; pass species="mouse" for mouse)
lr = stc.tl.communicate(adata, groupby="cell_type")
stc.pl.circle_plot(adata, pathway="TNF")

# Two conditions (+ optional donor_key, spatial_key + sample_key, downstream="nichenet")
diff = stc.tl.compare_conditions(
    adata, groupby="cell_type", condition_key="condition",
    condition_a="control", condition_b="treated",
)
stc.pl.info_flow(diff["pathway"])
```

## Documentation

- [Installation](https://sctruechat.readthedocs.io/en/latest/installation.html)
- [Quickstart](https://sctruechat.readthedocs.io/en/latest/quickstart.html)
- [Tutorials](https://sctruechat.readthedocs.io/en/latest/tutorials/01_single_dataset.html)
- [User Guide (Method, Parameters, Outputs)](https://sctruechat.readthedocs.io/en/latest/user_guide/index.html)
- [API Reference](https://sctruechat.readthedocs.io/en/latest/api/index.html)
- [FAQ](https://sctruechat.readthedocs.io/en/latest/faq.html)

## Citation

Cite all versions using the [Zenodo DOI](https://doi.org/10.5281/zenodo.25843082)
(`10.5281/zenodo.25843082`); see `CITATION.cff` or the
[citation page](https://sctruechat.readthedocs.io/en/latest/citation.html).

## License

[Apache License 2.0](LICENSE)

## Author

**Zhao Li (李钊)** · [leelieber@gmail.com](mailto:leelieber@gmail.com)

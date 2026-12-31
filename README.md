# scTrueChat

[![PyPI version](https://img.shields.io/pypi/v/sctruechat.svg)](https://pypi.org/project/sctruechat/)
[![PyPI downloads](https://img.shields.io/pepy/dt/sctruechat.svg?label=PyPI%20downloads)](https://pepy.tech/project/sctruechat)
[![Python versions](https://img.shields.io/pypi/pyversions/sctruechat.svg)](https://pypi.org/project/sctruechat/)
[![Documentation Status](https://readthedocs.org/projects/sctruechat/badge/?version=latest)](https://sctruechat.readthedocs.io/en/latest/?badge=latest)
[![CI](https://github.com/leelieber2025/scTrueChat/actions/workflows/tests.yml/badge.svg)](https://github.com/leelieber2025/scTrueChat/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25843082.svg)](https://doi.org/10.5281/zenodo.25843082)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25843082.svg)](https://doi.org/10.5281/zenodo.25843082)

Pure-Python cell-cell communication (CCC) analysis for single-cell and spatial
transcriptomics.

- **Ligand-receptor scoring (`stc.tl.communicate`)**: square-root-stabilized,
  soft-complex NATMI specificity at `expr_prop=0.0` with CellChatDB v2
  cofactors.
- **Pathways, roles, and patterns**: `noisy_or` / `sum` pathway pooling,
  network centrality roles, and NMF signaling patterns.
- **Differential and multi-condition analysis**: pooled-reference scoring at
  equal cell counts, donor-level pseudobulk FDR, and optional `decoupler`
  downstream activity.
- **Spatial and two-hop cascades**: 2D/3D `cKDTree` proximity weighting,
  local hotspots, two-hop paracrine cascades, and CellChat-style plots
  (`stc.pl`).

Full documentation: **[sctruechat.readthedocs.io](https://sctruechat.readthedocs.io/en/latest/)**.

## Install

Requires Python 3.10+ and log-normalized expression in `adata.X` (or a `layer`).

```bash
pip install sctruechat
# Optional extras: pip install "sctruechat[plot,downstream]"
```

## Quickstart

```python
import sctruechat as stc

# Single condition (+ optional spatial_key="spatial", sample_key="section")
lr = stc.tl.communicate(adata, groupby="cell_type", resource="sctruechat_human")
stc.pl.circle_plot(adata, pathway="TNF")

# Two conditions (+ optional donor_key="donor", downstream="progeny")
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

To cite all versions of scTrueChat, use the concept DOI
[10.5281/zenodo.25843082](https://doi.org/10.5281/zenodo.25843082). It represents every
version and always resolves to the latest one.

```bibtex
@software{li_sctruechat,
  author  = {Li, Zhao},
  title   = {scTrueChat: Perturbation-calibrated cell-cell communication via orthogonal row-column normalization},
  url     = {https://github.com/leelieber2025/scTrueChat},
  doi     = {10.5281/zenodo.25843082}
}
```

To cite the exact version you ran, use its version-specific DOI from the
[Zenodo record](https://doi.org/10.5281/zenodo.25843082) instead. See `CITATION.cff` for
machine-readable metadata.

## Citation

Cite all versions using the [Zenodo DOI](https://doi.org/10.5281/zenodo.25843082)
(`10.5281/zenodo.25843082`); see `CITATION.cff` or the
[citation page](https://sctruechat.readthedocs.io/en/latest/citation.html).

## License

[Apache License 2.0](LICENSE)

## Author

**Zhao Li (李钊)** · [leelieber@gmail.com](mailto:leelieber@gmail.com)

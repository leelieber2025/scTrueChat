# Installation

## Requirements

- Python 3.10+ (tested on 3.10–3.12)
- `anndata >= 0.10`, `numpy >= 1.24`, `pandas >= 2.0`, `scipy >= 1.11`, `matplotlib >= 3.7`, `networkx >= 3.0`, `adjustText >= 1.0`

## Install from GitHub

```bash
pip install "git+https://github.com/leelieber2025/scTrueChat.git"
```

With optional extras (`plot` adds `pycirclize` for chord diagrams; `downstream` adds `decoupler` for PROGENy/CytoSig receiver activity):

```bash
pip install "sctruechat[plot,downstream] @ git+https://github.com/leelieber2025/scTrueChat.git"
```

## Install from source (development)

```bash
git clone https://github.com/leelieber2025/scTrueChat.git
cd scTrueChat
pip install -e ".[dev,plot,downstream]"
```

# Installation

## Requirements

- Python 3.10+ (tested on 3.10–3.12)
- `anndata >= 0.10`, `numpy >= 1.24`, `pandas >= 2.0`, `scipy >= 1.10`, `matplotlib >= 3.7`, `networkx >= 3.0`, `adjustText >= 1.0`

## Install from source

```bash
git clone https://github.com/leelieber2025/scTrueChat.git
cd scTrueChat
pip install -e ".[plot]"  # `plot` adds pycirclize for chord diagrams
```

For development (pytest + ruff):

```bash
pip install -e ".[dev,plot]"
```

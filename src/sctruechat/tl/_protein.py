from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from importlib import resources

import numpy as np

DEFAULT_PROTEIN_GAMMA = 0.5


@lru_cache(maxsize=4)
def load_protein_model(species: str) -> dict[str, np.ndarray] | None:
    """Load a bundled species protein-abundance model (``protein_<species>.npz``) if present."""
    fname = f"protein_{species}.npz"
    data_dir = resources.files("sctruechat.db").joinpath("data")
    target = data_dir.joinpath(fname)
    if not target.is_file():
        return None
    with target.open("rb") as fh:
        with np.load(fh, allow_pickle=False) as d:
            pca_genes = d["pca_genes"].astype(str)
            genes = d["genes"].astype(str)
            pca_pos = {g: i for i, g in enumerate(pca_genes)}
            gene_pca_idx = np.array([pca_pos[g] for g in genes], dtype=np.int64)
            return {
                "pca_genes": pca_genes,
                "genes": genes,
                "gene_pca_idx": gene_pca_idx,
                "rna_mean": d["rna_mean"].astype(np.float64),
                "rna_std": d["rna_std"].astype(np.float64),
                "program_weights": d["program_weights"].astype(np.float64),
                "alpha": d["alpha"].astype(np.float64),
                "intercept": d["intercept"].astype(np.float64),
                "loadings": d["loadings"].astype(np.float64),
                "loading_scale": d["loading_scale"].astype(np.float64),
            }


def predict_protein_zscores(
    gene_means: np.ndarray,
    var_names: Sequence[str],
    species: str | None,
    *,
    ref_stats: tuple[np.ndarray, np.ndarray] | None = None,
    min_overlap: float = 0.5,
    clip_z: float = 3.0,
) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray] | None]:
    """Predict cell-type protein z-scores for covered LR genes from whole-transcriptome means.

    Automatically returns ``({}, None)`` when no bundled model exists for ``species`` or when
    fewer than ``min_overlap`` of the model's transcriptome genes are measured (e.g., targeted
    gene panels). When ``ref_stats=(mu, sd)`` is provided from a pooled reference, standardizes
    against that shared scale so global condition shifts are preserved.
    """
    if species is None or gene_means.shape[0] < 2:
        return {}, None
    model = load_protein_model(species)
    if model is None:
        return {}, None

    pca_genes = model["pca_genes"]
    vpos = {str(g): i for i, g in enumerate(var_names)}
    present_src = []
    present_dst = []
    for j, g in enumerate(pca_genes):
        idx = vpos.get(g)
        if idx is not None:
            present_src.append(idx)
            present_dst.append(j)
    if len(present_src) < min_overlap * len(pca_genes):
        return {}, None

    n_ct = gene_means.shape[0]
    p_mod = len(pca_genes)
    z_rna = np.zeros((n_ct, p_mod), dtype=np.float64)
    src_arr = np.asarray(present_src, dtype=np.int64)
    dst_arr = np.asarray(present_dst, dtype=np.int64)
    mu_r = model["rna_mean"][dst_arr]
    sd_r = model["rna_std"][dst_arr]
    safe_sd = np.where(sd_r > 1e-12, sd_r, 1.0)
    z_rna[:, dst_arr] = np.where(
        sd_r > 1e-12, (gene_means[:, src_arr] - mu_r) / safe_sd, 0.0
    )

    programs = z_rna @ model["program_weights"]
    own_z = z_rna[:, model["gene_pca_idx"]]
    pred = (
        model["intercept"]
        + model["alpha"] * own_z
        + (programs @ model["loadings"].T) * model["loading_scale"]
    )

    if ref_stats is None:
        mu = pred.mean(axis=0)
        sd = pred.std(axis=0)
    else:
        mu, sd = ref_stats
    safe_p_sd = np.where(sd > 1e-12, sd, 1.0)
    z = np.where(sd > 1e-12, (pred - mu) / safe_p_sd, 0.0)
    z = np.clip(z, -clip_z, clip_z)

    out = {str(g): z[:, j] for j, g in enumerate(model["genes"])}
    return out, (mu, sd)


def protein_factor(
    subunits: Sequence[str],
    prot_z: dict[str, np.ndarray],
    gamma: float = DEFAULT_PROTEIN_GAMMA,
) -> np.ndarray | float:
    """Multiplicative protein-abundance modulation ``exp(gamma * mean(z_prot))``."""
    if not prot_z:
        return 1.0
    zs = [prot_z[g] for g in subunits if g in prot_z]
    if not zs:
        return 1.0
    return np.exp(gamma * np.mean(zs, axis=0))

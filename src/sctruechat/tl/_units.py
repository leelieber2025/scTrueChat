"""Replicate units (donors or tissue sections) scored on a shared reference."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._expression import cofactor_factor, lr_expression, v3b_side_score
from ._spatial import (
    is_contact,
    mean_composition,
    sample_labels,
    section_ranges,
    spatial_proximity_matrix,
)


def _subsampled_means(
    X: sp.csr_matrix, n_cells: int, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Gene means of ``n_draws`` random subsets of ``n_cells`` rows, ``(n_draws, n_genes)``."""
    n = X.shape[0]
    if n == n_cells:
        return np.tile(np.asarray(X.mean(axis=0)).ravel(), (n_draws, 1))
    cols = np.concatenate([rng.choice(n, n_cells, replace=False) for _ in range(n_draws)])
    rows = np.repeat(np.arange(n_draws), n_cells)
    pick = sp.csr_matrix((np.full(len(rows), 1.0 / n_cells), (rows, cols)), shape=(n_draws, n))
    return (pick @ X).toarray()


def equal_size_means(
    X: sp.csr_matrix,
    cells: list[list[np.ndarray]],
    n_draws: int,
    rng: np.random.Generator,
    block: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Gene means of every group from equal-size cell subsets.

    ``cells[u][c]`` holds the rows of cell type ``c`` in group ``u``, empty if absent. Each cell
    type is drawn down to its smallest present group, because a square-root score of a sparse
    gene is biased towards 0 by an amount that depends on the number of cells. With ``block``,
    the label of each group, only groups of the same block are equalized.

    Returns the means ``(n_groups, n_draws, n_ct, n_genes)`` and the cells per draw
    ``(n_groups, n_ct)``.
    """
    sizes = pd.DataFrame([[len(i) for i in group] for group in cells])
    present = sizes.where(sizes > 0)
    smallest = present.groupby(np.zeros(len(cells)) if block is None else block).transform("min")
    n_equal = smallest.where(sizes > 0, 0).to_numpy(int)
    means = np.zeros((len(cells), n_draws, sizes.shape[1], X.shape[1]))
    for u, group in enumerate(cells):
        for c, idx in enumerate(group):
            if len(idx):
                means[u, :, c] = _subsampled_means(X[idx], int(n_equal[u, c]), n_draws, rng)
    return means, n_equal


def pooled_reference(means: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Mean expression over the conditions in which each cell type is present.

    ``means`` is ``(n_conditions, n_ct, n_genes)``, ``present`` is ``(n_conditions, n_ct)``.
    """
    return means.sum(axis=0) / np.maximum(present.sum(axis=0), 1)[:, None]


def group_mean(values: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    """Equal-weight mean of units within each group, ignoring ``NaN``; ``NaN`` if none is left."""
    out = np.full((n_groups, *values.shape[1:]), np.nan)
    for g in range(n_groups):
        part = values[groups == g]
        n = (~np.isnan(part)).sum(axis=0)
        np.divide(np.nansum(part, axis=0), n, out=out[g], where=n > 0)
    return out


@dataclass
class Units:
    """Donors or tissue sections with equal-size expression means.

    ``group`` is the condition of each unit and ``name`` its label. ``weights`` holds the
    proximity matrices of sections, ``(n_units, n_ct, n_ct)``, keyed by contact signaling.
    """

    group: np.ndarray
    name: list[str]
    means: np.ndarray
    present: np.ndarray
    weights: dict[bool, np.ndarray] | None = None

    @property
    def pair_present(self) -> np.ndarray:
        """Whether a unit holds both cell types of a pair, ``(n_units, n_ct, n_ct)``."""
        return self.present[:, :, None] & self.present[:, None, :]

    def scores(
        self,
        row,
        l_ref: tuple[np.ndarray, float],
        r_ref: tuple[np.ndarray, float],
        gene_to_idx: dict[str, int],
        cofactors: dict[str, tuple[str, ...]],
    ) -> np.ndarray:
        """Score of one interaction, ``(n_units, n_ct, n_ct)``; ``NaN`` if a type is missing."""
        flat = self.means.reshape(-1, self.means.shape[-1])

        def side(genes, positive, negative, ref):
            cf = cofactor_factor(flat, gene_to_idx, cofactors, positive, negative)
            cf = np.broadcast_to(cf, len(flat)).reshape(self.means.shape[:-1])
            return v3b_side_score(self.means, [gene_to_idx[g] for g in genes], cf, ref=ref)

        lig = side(row.ligand_subunits, row.agonist, row.antagonist, l_ref)
        rec = side(row.receptor_subunits, row.co_A_receptor, row.co_I_receptor, r_ref)
        score = np.einsum("uds,udt->ust", lig, rec) / self.means.shape[1]
        if self.weights is not None:
            score *= self.weights[is_contact(row.annotation)]
        return np.where(self.pair_present, score, np.nan)

    def lr_means(
        self,
        row,
        gene_to_idx: dict[str, int],
        cofactors: dict[str, tuple[str, ...]],
        complex_policy: str,
    ) -> np.ndarray:
        """Mean ligand-receptor expression of one interaction, shaped like :meth:`scores`."""
        lig, rec = lr_expression(self.means, [row], gene_to_idx, cofactors, complex_policy)
        lig, rec = lig[0].mean(axis=1), rec[0].mean(axis=1)
        return np.where(self.pair_present, 0.5 * (lig[:, :, None] + rec[:, None, :]), np.nan)


def make_units(
    X: sp.csr_matrix,
    labels: np.ndarray,
    cell_types: list[str],
    group: np.ndarray,
    names: np.ndarray,
    min_cells: int,
    n_draws: int,
    rng: np.random.Generator,
    block: np.ndarray | None = None,
) -> Units:
    """Split cells into one unit per ``(group, name)``; cells with ``group < 0`` are left out.

    Units are scored at equal cell numbers: all of them, or with ``block``, the donor of each
    cell, only those of the same donor. The latter keeps more cells and suits comparisons within
    donors, which need no equal numbers between donors.
    """
    table = pd.DataFrame({"group": group, "name": names, "ct": labels})
    table = table[(group >= 0) & np.isin(labels, cell_types)]
    rows = table.groupby(["group", "name", "ct"], observed=True).indices
    positions = table.index.to_numpy()
    keys = sorted({k[:2] for k in rows})
    empty = np.empty(0, int)
    cells = [
        [
            idx if len(idx := positions[rows.get((*key, ct), empty)]) >= min_cells else empty
            for ct in cell_types
        ]
        for key in keys
    ]
    if block is not None:
        first = {k[:2]: positions[idx[0]] for k, idx in rows.items()}
        block = np.array([str(block[first[key]]) for key in keys])
    means, _ = equal_size_means(X, cells, n_draws, rng, block)
    present = np.array([[len(i) > 0 for i in unit] for unit in cells])
    return Units(np.array([k[0] for k in keys]), [str(k[1]) for k in keys], means, present)


def check_spatial_args(
    adata: ad.AnnData, spatial_key: str | None, sample_key: str | None
) -> None:
    """Comparing conditions in tissue needs coordinates and the section of every cell."""
    if spatial_key is None:
        if sample_key is not None:
            raise ValueError("sample_key names tissue sections and needs spatial_key.")
        return
    if spatial_key not in adata.obsm:
        raise KeyError(f"Key {spatial_key!r} not found in adata.obsm.")
    if sample_key is None:
        raise ValueError("Comparing spatial data needs sample_key, the tissue section of each cell.")
    sample_labels(adata, sample_key)


def make_sections(
    adata: ad.AnnData,
    X: sp.csr_matrix,
    labels: np.ndarray,
    cell_types: list[str],
    group: np.ndarray,
    *,
    spatial_key: str,
    sample_key: str,
    spatial_range: str | float | tuple[float, float],
    include_self: bool,
    min_cells_section: int,
    n_draws: int,
    rng: np.random.Generator,
) -> Units:
    """One unit per tissue section and condition, with its own proximity matrices.

    All sections share one reference composition over the cell types found in every condition,
    and one neighbor range (with ``"auto"``, the median over sections): the spacing of a section
    also depends on how many of its cells were captured.
    """
    names = adata.obs[sample_key].astype(str).to_numpy()
    units = make_units(X, labels, cell_types, group, names, min_cells_section, n_draws, rng)
    coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    used = group >= 0
    by_condition = [units.present[units.group == g].any(axis=0) for g in np.unique(units.group)]
    everywhere = np.logical_and.reduce(by_condition)
    unit_of = pd.factorize(pd.Series(group[used]).astype(str) + "|" + names[used])[0]
    composition = mean_composition(labels[used], cell_types, unit_of) * everywhere
    if not composition.any():
        raise ValueError(
            f"No tissue section holds >= {min_cells_section} cells of a cell type found in all "
            "conditions; lower min_cells_section."
        )
    weights: dict[bool, list[np.ndarray]] = {True: [], False: []}
    masks = [(group == g) & (names == name) for g, name in zip(units.group, units.name)]
    ranges = [section_ranges(coords[m], spatial_range) for m in masks]
    contact, secreted = np.median(ranges, axis=0)
    for m in masks:
        for kind, radius in ((True, contact), (False, secreted)):
            weight = spatial_proximity_matrix(
                coords[m], labels[m], cell_types, radius,
                include_self=include_self, composition=composition,
            )  # fmt: skip
            weights[kind].append(weight)
    units.weights = {kind: np.stack(w) for kind, w in weights.items()}
    return units


def section_donors(units: Units, adata: ad.AnnData, sample_key: str, donor_key: str) -> list:
    """Donor of each section, ``None`` if unknown. A section must come from one donor."""
    donors = adata.obs.groupby(adata.obs[sample_key].astype(str), observed=True)[donor_key]
    if (mixed := donors.nunique() > 1).any():
        raise ValueError(
            f"Sections with several donors: {sorted(mixed.index[mixed])}. Give each donor's "
            f"tissue its own label in adata.obs[{sample_key!r}]."
        )
    first = donors.first()
    return [None if pd.isna(first[n]) else str(first[n]) for n in units.name]

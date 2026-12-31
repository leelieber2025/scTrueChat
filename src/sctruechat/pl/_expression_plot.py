from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ..db import load_cofactors, load_resource
from ..db._resource import _infer_species
from ._style import INK, pub_style


@pub_style
def gene_expression(
    adata: ad.AnnData,
    pathway: str,
    groupby: str,
    *,
    condition_key: str | None = None,
    resource: str | pd.DataFrame = "sctruechat_human",
    include_cofactors: bool = False,
    layer: str | None = None,
    use_raw: bool = False,
    cmap: str = "YlOrRd",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Expression dotplot of all ligand, receptor (and cofactor) genes in a signaling pathway.

    Mirrors CellChat ``plotGeneExpression``: automatically collects every subunit gene
    belonging to ``pathway`` from the LR database and displays per-cell-type mean
    expression (color) and fraction of expressing cells (dot size), optionally split
    by ``condition_key`` for multi-condition comparison.
    """
    if groupby not in adata.obs.columns:
        raise KeyError(f"Column {groupby!r} not found in adata.obs.")
    if condition_key is not None and condition_key not in adata.obs.columns:
        raise KeyError(f"Column {condition_key!r} not found in adata.obs.")

    res_df = load_resource(resource)
    sub_res = res_df[res_df["pathway_name"] == pathway]
    if sub_res.empty:
        raise ValueError(f"Pathway {pathway!r} not found in resource {resource!r}.")

    if layer is not None:
        X, var_names = adata.layers[layer], adata.var_names
    elif use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True requested, but adata.raw is None.")
        X, var_names = adata.raw.X, adata.raw.var_names
    else:
        X, var_names = adata.X, adata.var_names
    gene_set = set(var_names)

    lig_genes = sorted({g for tup in sub_res["ligand_subunits"] for g in tup if g in gene_set})
    rec_genes = sorted(
        {g for tup in sub_res["receptor_subunits"] for g in tup if g in gene_set and g not in lig_genes}
    )
    cf_genes: list[str] = []
    if include_cofactors:
        species = _infer_species(resource)
        if species is not None:
            cf_map = load_cofactors(species)
            seen = set(lig_genes) | set(rec_genes)
            for col in ("agonist", "antagonist", "co_A_receptor", "co_I_receptor"):
                for grp_name in sub_res[col].unique():
                    if grp_name and grp_name in cf_map:
                        for g in cf_map[grp_name]:
                            if g in gene_set and g not in seen:
                                cf_genes.append(g)
                                seen.add(g)
            cf_genes = sorted(cf_genes)

    genes = lig_genes + rec_genes + cf_genes
    roles = (
        ["Ligand"] * len(lig_genes)
        + ["Receptor"] * len(rec_genes)
        + ["Cofactor"] * len(cf_genes)
    )
    if not genes:
        raise ValueError(f"No genes from pathway {pathway!r} found in adata.var_names.")

    gene_idx = [var_names.get_loc(g) for g in genes]
    X_sub = X[:, gene_idx]
    is_sparse = sp.issparse(X_sub)
    if is_sparse and not sp.isspmatrix_csr(X_sub):
        X_sub = X_sub.tocsr()

    ct_labels = adata.obs[groupby].astype(str).to_numpy()
    if condition_key is not None:
        cond_labels = adata.obs[condition_key].astype(str).to_numpy()
        groups = [f"{ct} ({co})" for ct, co in zip(ct_labels, cond_labels)]
        unique_groups = sorted(set(groups))
    else:
        groups = ct_labels.tolist()
        unique_groups = sorted(set(groups))
    grp_arr = np.array(groups)

    mean_mat = np.zeros((len(unique_groups), len(genes)), dtype=np.float64)
    prop_mat = np.zeros((len(unique_groups), len(genes)), dtype=np.float64)
    for i, gname in enumerate(unique_groups):
        idx = np.flatnonzero(grp_arr == gname)
        sub = X_sub[idx]
        if is_sparse:
            mean_mat[i] = np.asarray(sub.mean(axis=0)).ravel()
            prop_mat[i] = np.asarray((sub > 0).sum(axis=0)).ravel() / float(len(idx))
        else:
            arr_g = np.asarray(sub, dtype=np.float64)
            mean_mat[i] = arr_g.mean(axis=0)
            prop_mat[i] = (arr_g > 0).mean(axis=0)

    n_x, n_y = len(genes), len(unique_groups)
    if figsize is None:
        figsize = (max(5.5, 0.42 * n_x + 2.4), max(3.6, 0.30 * n_y + 1.8))

    fig, (ax_top, ax) = plt.subplots(
        2,
        1,
        figsize=figsize,
        gridspec_kw={"height_ratios": [0.22, max(2.5, 0.28 * n_y)], "hspace": 0.04},
        layout="constrained",
    )

    gx, gy = np.meshgrid(np.arange(n_x), np.arange(n_y))
    vmax = max(float(np.percentile(mean_mat, 98)), 1e-4)
    sizes = np.clip(prop_mat.ravel(), 0.0, 1.0) * 190.0
    sc = ax.scatter(
        gx.ravel(),
        gy.ravel(),
        s=sizes,
        c=mean_mat.ravel(),
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        edgecolors="#374151",
        linewidths=0.4,
        zorder=3,
    )
    ax.set_xlim(-0.6, n_x - 0.4)
    ax.set_ylim(-0.6, n_y - 0.4)
    ax.set_xticks(range(n_x), genes, rotation=45, ha="right")
    ax.set_yticks(range(n_y), unique_groups)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#E5E7EB", zorder=0)
    ax.set_axisbelow(True)

    # Role color strip on top
    role_colors = {"Ligand": "#E64B35", "Receptor": "#3C5488", "Cofactor": "#00A087"}
    ax_top.set_xlim(-0.6, n_x - 0.4)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")
    run_start = 0
    for i in range(1, n_x + 1):
        if i == n_x or roles[i] != roles[run_start]:
            rname = roles[run_start]
            ax_top.add_patch(
                Rectangle(
                    (run_start - 0.45, 0.1),
                    (i - run_start) - 0.1,
                    0.8,
                    facecolor=role_colors[rname],
                    edgecolor="none",
                    alpha=0.9,
                )
            )
            ax_top.text(
                0.5 * (run_start + i - 1),
                0.5,
                rname,
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="white",
            )
            if i < n_x:
                ax.axvline(i - 0.5, color="#CBD5E1", lw=0.8, zorder=1)
            run_start = i
    ax_top.set_title(f"{pathway} pathway gene expression", fontsize=10, fontweight="bold", color=INK)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.02)
    cbar.set_label("Mean expression")

    handles = [
        Line2D(
            [], [], marker="o", ls="", color="none",
            markerfacecolor="#6B7280", markeredgecolor="#1F2937", markeredgewidth=0.5,
            markersize=np.sqrt(lv * 190.0), label=f"{int(lv * 100)}%",
        )
        for lv in (0.10, 0.25, 0.50, 1.00)
    ]
    fig.legend(
        handles=handles,
        title="Expr. %",
        loc="outside lower right",
        ncols=4,
        frameon=False,
        fontsize=7.5,
        title_fontsize=8,
    )
    return fig

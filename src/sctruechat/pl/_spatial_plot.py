from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np

from ..tl._spatial import spatial_local_scores
from ._style import get_palette, pub_style


@pub_style
def spatial_signal(
    adata: ad.AnnData,
    interaction: str,
    *,
    groupby: str | None = None,
    spatial_key: str = "spatial",
    resource: str = "sctruechat_human",
    layer: str | None = None,
    use_raw: bool = False,
    radius: float | None = None,
    include_self: bool = False,
    spot_size: float = 14.0,
    cmap: str = "magma_r",
    invert_y: bool = False,
    palette: dict[str, str] | list[str] | None = None,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Publication-grade spatial tissue visualization of local LR signaling hotspots.

    When ``groupby`` is provided, renders a 2-panel figure:
    - **Left**: Cell-type spatial architecture (NPG palette).
    - **Right**: Per-cell/spot local LR coupling hotspot (``local_score``)
      overlaid on soft gray tissue background spots.

    When ``groupby is None``, renders a single-panel local hotspot map.
    """
    local_df = spatial_local_scores(
        adata,
        interaction=interaction,
        spatial_key=spatial_key,
        resource=resource,
        layer=layer,
        use_raw=use_raw,
        radius=radius,
        include_self=include_self,
    )

    x = local_df["x"].to_numpy(dtype=float)
    y = local_df["y"].to_numpy(dtype=float)
    score = local_df["local_score"].to_numpy(dtype=float)

    n_panels = 2 if (groupby is not None and groupby in adata.obs.columns) else 1
    if figsize is None:
        figsize = (12.0, 5.2) if n_panels == 2 else (6.2, 5.2)

    fig, axes = plt.subplots(1, n_panels, figsize=figsize, dpi=150)
    if n_panels == 1:
        axes = [axes]

    if n_panels == 2:
        ax_ct = axes[0]
        labels = adata.obs[groupby].astype(str).to_numpy()
        cts = sorted(np.unique(labels).tolist())
        pal = get_palette(cts, palette)
        for ct in cts:
            m = labels == ct
            ax_ct.scatter(
                x[m],
                y[m],
                s=spot_size,
                c=pal[ct],
                label=ct,
                edgecolors="none",
                alpha=0.9,
            )
        ax_ct.set_aspect("equal")
        if invert_y:
            ax_ct.invert_yaxis()
        ax_ct.axis("off")
        ax_ct.set_title(f"Tissue Architecture ({groupby})", fontsize=10.5, fontweight="bold", pad=8)
        ax_ct.legend(
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=False,
            fontsize=7.8,
            markerscale=1.4,
        )

    ax_sig = axes[-1]
    # Plot zero-score background spots first, then active spots sorted ascending so peaks sit on top
    bg = score <= 0
    if np.any(bg):
        ax_sig.scatter(
            x[bg], y[bg], s=spot_size * 0.85, c="#E5E7EB", edgecolors="none", alpha=0.75, zorder=1
        )
    fg = ~bg
    if np.any(fg):
        order = np.argsort(score[fg])
        xf, yf, sf = x[fg][order], y[fg][order], score[fg][order]
        vmax = max(float(np.percentile(sf, 99)), 1e-6)
        sc = ax_sig.scatter(
            xf,
            yf,
            s=spot_size * 1.1,
            c=sf,
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            edgecolors="none",
            alpha=0.95,
            zorder=2,
        )
        cbar = fig.colorbar(sc, ax=ax_sig, shrink=0.75, pad=0.02)
        cbar.set_label("Local LR coupling", fontsize=8.5, color="#1F2937")
        cbar.ax.tick_params(labelsize=7.5)
        cbar.outline.set_linewidth(0.6)

    ax_sig.set_aspect("equal")
    if invert_y:
        ax_sig.invert_yaxis()
    ax_sig.axis("off")
    ax_sig.set_title(f"Spatial Signaling: {interaction}", fontsize=10.5, fontweight="bold", pad=8)

    fig.tight_layout()
    return fig

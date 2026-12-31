from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from ._chord import _draw_chord, order_cells, sector_gaps
from ._data import cell_types, get_table, subset
from ._network import (
    _draw_circle,
    _draw_hierarchy,
    _node_sizes,
    _split_receivers,
    _weight_legend,
)
from ._style import MUTED, get_palette, pub_style


@pub_style
def compare_networks(
    pathway_diff: pd.DataFrame,
    *,
    pathway: str | None = None,
    layout: str = "circle",
    receivers: list[str] | None = None,
    groups: dict[str, str] | None = None,
    top_edges: int | None = 40,
    palette: dict[str, str] | list[str] | None = None,
    condition_a_label: str = "Condition A",
    condition_b_label: str = "Condition B",
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Networks of two conditions on one scale, also with different cell types in each.

    Counterpart of CellChat ``liftCellChat`` followed by ``netVisual_aggregate`` per dataset.
    Both networks have the same layout, colors and scales. Cell types missing from a condition
    are marked as not present, unlike cell types that are present but do not signal.

    Parameters
    ----------
    pathway_diff
        ``"pathway"`` table of :func:`sctruechat.tl.compare_conditions`.
    layout
        ``"circle"``, ``"hierarchy"`` (needs ``receivers``) or ``"chord"``.
    receivers
        Cell types in the left panel of the hierarchy layout.
    groups
        Broader group (e.g. lineage) of every cell type. Places the cell types of a group
        side by side; the chord layout also labels the groups.
    top_edges
        Draw the cell-type pairs that are strongest in either condition (``None`` for all).
    """
    if layout not in ("circle", "hierarchy", "chord"):
        raise ValueError(f"Unknown layout {layout!r}. Choose 'circle', 'hierarchy' or 'chord'.")
    df = get_table(pathway_diff, "pathway_diff", "")
    cells = cell_types(df)
    colors = get_palette(cells, palette)
    cells = order_cells(cells, groups)
    absent = []
    for other in ("b_only", "a_only"):
        present = df[df["composition"] != other]
        absent.append(frozenset(cells) - set(present["source"]) - set(present["target"]))

    df = subset(df, pathways=pathway)
    pairs = df.groupby(["source", "target"])[["pathway_score_a", "pathway_score_b"]].sum()
    strongest = pairs.max(axis=1).sort_values(ascending=False)
    max_w = float(strongest.iloc[0])
    if max_w <= 0:
        raise ValueError("No non-zero edges to plot.")
    drawn = pairs.loc[strongest.index[:top_edges]]
    edges, n_edges, out, inc = [], [], [], []
    for col in pairs:
        weight = drawn[col][drawn[col] > 0].rename("weight")
        edges.append(weight.sort_values(ascending=False).reset_index())
        n_edges.append(int((pairs[col] > 0).sum()))
        out.append(pairs[col].groupby("source").sum().reindex(cells, fill_value=0.0))
        inc.append(pairs[col].groupby("target").sum().reindex(cells, fill_value=0.0))
    names = (condition_a_label, condition_b_label)

    if layout == "circle":
        fig, axes = plt.subplots(1, 2, figsize=figsize or (10.4, 5.0))
        strength = [o + i for o, i in zip(out, inc)]
        for k, ax in enumerate(axes):
            _draw_circle(
                ax, edges[k], n_edges[k], strength[k], colors,
                [colors[s] for s in edges[k]["source"]], names[k], "Strength" if k else None,
                max_w=max_w, max_strength=max(s.max() for s in strength), absent=absent[k],
            )  # fmt: skip
        notes, note_y, top = axes, -0.03, 0.97
    elif layout == "hierarchy":
        receiver_groups = _split_receivers(cells, receivers)
        height = max(3.0, 0.36 * len(cells) + 0.9)
        fig, axes = plt.subplots(
            2, 2, figsize=figsize or (10.0, 2 * height), gridspec_kw={"wspace": 0.6, "hspace": 0.2}
        )
        max_out, max_in = max(o.max() for o in out), max(i.max() for i in inc)
        for k, row in enumerate(axes):
            _draw_hierarchy(
                row, edges[k], receiver_groups, _node_sizes(out[k], max_out),
                _node_sizes(inc[k], max_in), colors, max_w, absent[k],
            )  # fmt: skip
            row[0].text(
                -0.52, 0.5, names[k], transform=row[0].transAxes, rotation=90, ha="center",
                va="center", fontsize=10,
            )  # fmt: skip
        _weight_legend(
            axes[0, 1], max_w, "Strength", loc="center left", bbox_to_anchor=(1.28, 0.5)
        )
        notes, note_y, top = axes[:, 0], 0.0, 0.95
    else:
        fig, axes = plt.subplots(
            1, 2, figsize=figsize or (11.5, 5.5), subplot_kw={"projection": "polar"},
            gridspec_kw={"wspace": 0.45},
        )  # fmt: skip
        orders = [[c for c in cells if c in {*e["source"], *e["target"]}] for e in edges]
        spaces = [
            sector_gaps([groups[c] if groups else "" for c in o], 2.0, 8.0) if o else []
            for o in orders
        ]
        scale = min(
            (360 - sum(s)) / (2 * float(e["weight"].sum())) for e, s in zip(edges, spaces) if s
        )
        for k, ax in enumerate(axes):
            if orders[k]:
                _draw_chord(
                    ax, edges[k].rename(columns={"source": "a", "target": "b"}), orders[k], colors,
                    {c: c for c in orders[k]}, spaces[k], degrees_per_unit=scale, groups=groups,
                )  # fmt: skip
            else:
                ax.axis("off")
                ax.text(0.5, 0.5, "No signaling", transform=ax.transAxes, ha="center", color=MUTED)
            ax.set_title(names[k], pad=38)
        notes, note_y, top = axes, -0.24, 1.06
    for ax, missing in zip(notes, absent):
        if missing:
            ax.text(
                0.5, note_y, f"Not present: {', '.join(sorted(missing))}", ha="center", va="top",
                transform=ax.transAxes, color=MUTED,
            )  # fmt: skip
    fig.suptitle(f"{pathway or 'Aggregated'} signaling network", fontsize=11, y=top)
    return fig

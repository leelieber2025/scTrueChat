from __future__ import annotations

import anndata as ad
import pandas as pd


def get_table(data: pd.DataFrame | ad.AnnData, table: str, key: str) -> pd.DataFrame:
    """Return a result table with string cell-type labels."""
    df = (data.uns[key][table] if isinstance(data, ad.AnnData) else data).copy()
    if df.empty:
        raise ValueError(f"{table} is empty.")
    for col in df.columns.intersection(["source", "target", "cell_type"]):
        df[col] = df[col].astype(str)
    return df


def cell_types(df: pd.DataFrame) -> list[str]:
    """All cell types of a table; call before filtering so colors match across plots."""
    return sorted(set(df["source"]) | set(df["target"]))


def subset(
    df: pd.DataFrame,
    *,
    pathways: str | list[str] | None = None,
    sources: str | list[str] | None = None,
    targets: str | list[str] | None = None,
) -> pd.DataFrame:
    if isinstance(pathways, str):
        pathways = [pathways]
    if isinstance(sources, str):
        sources = [sources]
    if isinstance(targets, str):
        targets = [targets]
    for col, keep in (("pathway_name", pathways), ("source", sources), ("target", targets)):
        if keep is not None:
            df = df[df[col].isin(keep)]
    if df.empty:
        raise ValueError(
            f"No interactions left for pathways={pathways}, sources={sources}, targets={targets}."
        )
    return df


def edge_table(df: pd.DataFrame, value: str, top_edges: int | None = None) -> pd.DataFrame:
    """Non-zero ``source, target, weight`` edges, strongest first."""
    edges = df.groupby(["source", "target"], observed=True)[value].sum().rename("weight")
    edges = edges[edges != 0].reset_index().sort_values("weight", key=abs, ascending=False)
    if edges.empty:
        raise ValueError("No non-zero edges to plot.")
    return edges if top_edges is None else edges.head(top_edges)


def edge_matrix(
    df: pd.DataFrame,
    value: str,
    cells: list[str],
    *,
    row_cells: list[str] | None = None,
    col_cells: list[str] | None = None,
) -> pd.DataFrame:
    """Dense ``source x target`` matrix over the requested cell types."""
    mat = df.pivot_table(index="source", columns="target", values=value, aggfunc="sum")
    return mat.reindex(index=row_cells or cells, columns=col_cells or cells).fillna(0.0)

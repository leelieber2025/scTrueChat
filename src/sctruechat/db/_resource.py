from __future__ import annotations

import re
import warnings
from importlib import resources

import pandas as pd

_BASE_FILES = {
    "cellchat_human": ("cellchatdb_human.csv", None),
    "cellchat_mouse": ("cellchatdb_mouse.csv", None),
    "sctruechat_human": ("cellchatdb_human.csv", "sctruechat_supplement_human.csv"),
    "sctruechat_mouse": ("cellchatdb_mouse.csv", "sctruechat_supplement_mouse.csv"),
}

_COFACTOR_FILES = {
    "human": "cellchatdb_human_cofactor.csv",
    "mouse": "cellchatdb_mouse_cofactor.csv",
}

_RELAY_FILES = {
    "human": "relay_prior_human.csv",
    "mouse": "relay_prior_mouse.csv",
}

_NICHENET_FILES = {
    "human": "nichenet_human.csv.gz",
    "mouse": "nichenet_mouse.csv.gz",
}


def list_resources() -> list[str]:
    """Return names of built-in ligand-receptor resources."""
    return sorted(_BASE_FILES.keys())


def _parse_subunits(value: str) -> tuple[str, ...]:
    if pd.isna(value):
        return ()
    tokens = [t.strip() for t in re.split(r"[_\s+,]+", str(value)) if t.strip()]
    return tuple(tokens)


def load_cofactors(species: str = "human") -> dict[str, tuple[str, ...]]:
    """Load CellChatDB v2 cofactor group-to-genes mapping (agonist/antagonist/co-receptor).

    Parameters
    ----------
    species
        ``"human"`` or ``"mouse"``.

    Returns
    -------
    dict[str, tuple[str, ...]]
        Mapping from cofactor group name (e.g. ``"TGFb agonist"``) to tuple of
        gene symbols.
    """
    if species not in _COFACTOR_FILES:
        raise ValueError(f"Unknown species {species!r}. Choose from {sorted(_COFACTOR_FILES)}.")
    data_file = resources.files("sctruechat.db").joinpath("data", _COFACTOR_FILES[species])
    with data_file.open("r", encoding="utf-8") as fh:
        df = pd.read_csv(fh, index_col=0)

    mapping: dict[str, tuple[str, ...]] = {}
    for name, row in df.iterrows():
        genes = tuple(
            str(v).strip()
            for v in row.values
            if pd.notna(v) and str(v).strip() != ""
        )
        if genes:
            mapping[str(name).strip()] = genes
    return mapping


def load_relay_prior(species: str = "human") -> pd.DataFrame:
    """Load perturbation-calibrated primary-to-secondary secreted ligand relay prior.

    Extracted from Parse 10M Cytokine perturbation DEGs (382 empirically induced
    ``primary_ligand -> relay_ligand`` pairs) and validated zero-shot on Mouse
    *in vivo* Immune Dictionary.
    """
    if species not in _RELAY_FILES:
        raise ValueError(f"Unknown species {species!r}. Choose from {sorted(_RELAY_FILES)}.")
    data_file = resources.files("sctruechat.db").joinpath("data", _RELAY_FILES[species])
    with data_file.open("r", encoding="utf-8") as fh:
        return pd.read_csv(fh)


def load_nichenet_prior(species: str = "human") -> pd.DataFrame:
    """Load bundled NicheNet ligand-to-target-gene regulatory prior (top-100 targets per ligand).

    Covers 481 human ligands and 614 mouse ligands matched to ``sctruechat_human`` /
    ``sctruechat_mouse``, formatted as ``source`` (ligand), ``target`` (target gene),
    and ``weight`` (scaled in ``(0, 1]``) for direct use with ``decoupler`` ULM in
    :func:`sctruechat.tl.compare_conditions(..., downstream="nichenet")`.
    """
    if species not in _NICHENET_FILES:
        raise ValueError(f"Unknown species {species!r}. Choose from {sorted(_NICHENET_FILES)}.")
    data_file = resources.files("sctruechat.db").joinpath("data", _NICHENET_FILES[species])
    with data_file.open("rb") as fh:
        return pd.read_csv(fh, compression="gzip")


def _infer_species(resource: str | pd.DataFrame | None) -> str | None:
    if isinstance(resource, str):
        if "mouse" in resource:
            return "mouse"
        if "human" in resource:
            return "human"
    return None


_CF_COLS = ("agonist", "antagonist", "co_A_receptor", "co_I_receptor")
_DEFAULT_CACHE: dict[str, pd.DataFrame] = {}


def _load_liana_with_cofactors(species: str) -> pd.DataFrame:
    """Load LIANA consensus at runtime and overlay CellChatDB v2 cofactor/pathway annotations.

    Falls back to bundled ``sctruechat_{species}`` with a UserWarning if ``liana`` is not installed.
    """
    if species in _DEFAULT_CACHE:
        return _DEFAULT_CACHE[species].copy()

    lname = "liana:consensus" if species == "human" else "liana:mouseconsensus"
    try:
        l_df = load_resource(lname)
    except ImportError:
        warnings.warn(
            f"Package 'liana' is not installed; falling back to bundled 'sctruechat_{species}'. "
            "Install 'liana' (`pip install liana`) to use the default LIANA consensus + cofactor resource.",
            UserWarning,
            stacklevel=4,
        )
        return load_resource(f"sctruechat_{species}")

    s_df = load_resource(f"sctruechat_{species}")
    exact: dict[tuple[str, str], list] = {}
    sub: dict[tuple[frozenset[str], frozenset[str]], list] = {}
    for q in s_df.itertuples(index=False):
        exact.setdefault((str(q.ligand), str(q.receptor)), []).append(q)
        sub.setdefault((frozenset(q.ligand_subunits), frozenset(q.receptor_subunits)), []).append(q)

    rows = []
    for q in l_df.itertuples(index=False):
        ms = exact.get((str(q.ligand), str(q.receptor)))
        if not ms:
            ms = sub.get((frozenset(q.ligand_subunits), frozenset(q.receptor_subunits)))
        rec = {
            "interaction_name": q.interaction_name,
            "pathway_name": q.pathway_name,
            "ligand": q.ligand,
            "receptor": q.receptor,
            "ligand_subunits": tuple(q.ligand_subunits),
            "receptor_subunits": tuple(q.receptor_subunits),
            "annotation": q.annotation,
            "agonist": "",
            "antagonist": "",
            "co_A_receptor": "",
            "co_I_receptor": "",
        }
        if ms:
            ann = [m for m in ms if any(getattr(m, c) for c in _CF_COLS)]
            m = ann[0] if ann else ms[0]
            for c in _CF_COLS:
                rec[c] = getattr(m, c)
            rec["pathway_name"] = m.pathway_name
            rec["annotation"] = m.annotation
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.attrs["species"] = species
    _DEFAULT_CACHE[species] = out
    return out.copy()


def resolve_resource_name(
    resource: str | pd.DataFrame | None,
    species: str | None = None,
) -> str | pd.DataFrame:
    """Resolve default ``resource=None`` from ``species`` (``"human"`` or ``"mouse"``)."""
    if species is not None and species not in {"human", "mouse"}:
        raise ValueError(f"Unknown species {species!r}. Choose from 'human', 'mouse'.")
    if resource is None or (isinstance(resource, str) and resource == "auto"):
        return f"default_{species}" if species is not None else "default_human"
    inferred = _infer_species(resource)
    if species is not None and inferred is not None and inferred != species:
        raise ValueError(
            f"Conflicting resource={resource!r} ({inferred}) and species={species!r}. "
            f"Omit resource or pass resource='sctruechat_{species}'."
        )
    return resource


def load_resource(
    resource: str | pd.DataFrame = "sctruechat_human",
    annotation: str | list[str] | None = None,
) -> pd.DataFrame:
    """Load a standardized ligand-receptor-pathway resource table.

    Built-in resources:

    - ``"sctruechat_human"`` / ``"sctruechat_mouse"``: CellChatDB v2 enriched
      with perturbation-validated 2019–2025 cytokine & immune checkpoint pairs
      (IFN-λ1/2/3/4, IL-35, IL-17D–CD93, IL-1Ra/IL-36Ra, FGL1–LAG3,
      CD24–SIGLEC10, VISTA–PSGL-1, GDF15–GFRAL/RET, Decorin, Noggin).
    - ``"cellchat_human"`` / ``"cellchat_mouse"``: Official CellChatDB v2.
    - ``"liana:<name>"``: Any LIANA resource (e.g. ``"liana:consensus"``) if
      ``liana`` is installed.
    - Custom ``pd.DataFrame`` with at least ``ligand`` and ``receptor`` columns.

    Parameters
    ----------
    resource
        Built-in resource name, ``"liana:<name>"``, or custom DataFrame.
    annotation
        Optional CellChatDB annotation filter (e.g. ``"Secreted Signaling"``).

    Returns
    -------
    pd.DataFrame
        Standardized LR table with subunit tuples, pathway, annotation, and
        optional CellChatDB cofactor columns.
    """
    if isinstance(resource, str) and resource in {"default_human", "default_mouse"}:
        sp_name = "mouse" if resource == "default_mouse" else "human"
        out = _load_liana_with_cofactors(sp_name)
        if annotation is not None:
            allowed = {annotation} if isinstance(annotation, str) else set(annotation)
            out = out[out["annotation"].isin(allowed)].reset_index(drop=True)
            out.attrs["species"] = sp_name
        return out

    if isinstance(resource, pd.DataFrame):
        df = resource.copy()
    elif isinstance(resource, str) and resource in _BASE_FILES:
        base_file, supp_file = _BASE_FILES[resource]
        with resources.files("sctruechat.db").joinpath("data", base_file).open(
            "r", encoding="utf-8"
        ) as fh:
            df = pd.read_csv(fh)
        if supp_file is not None:
            with resources.files("sctruechat.db").joinpath("data", supp_file).open(
                "r", encoding="utf-8"
            ) as fh:
                supp = pd.read_csv(fh)
            df = pd.concat([df, supp], ignore_index=True)
    elif isinstance(resource, str) and resource.startswith("liana:"):
        liana_name = resource.split(":", 1)[1]
        try:
            import liana as li
        except ImportError as exc:
            raise ImportError(
                "Install 'liana' to load 'liana:<name>' resources, or use a built-in resource."
            ) from exc
        df = li.resource.select_resource(liana_name).copy()
    else:
        raise ValueError(
            f"Unknown resource {resource!r}. Available built-in resources: {list_resources()}"
        )

    if "ligand" not in df.columns or "receptor" not in df.columns:
        raise ValueError("Resource DataFrame must contain 'ligand' and 'receptor' columns.")

    if "pathway_name" not in df.columns:
        df["pathway_name"] = df["ligand"].astype(str)
    if "interaction_name" not in df.columns:
        df["interaction_name"] = df["ligand"].astype(str) + "_" + df["receptor"].astype(str)
    if "annotation" not in df.columns:
        df["annotation"] = "Unknown"

    if annotation is not None:
        allowed = {annotation} if isinstance(annotation, str) else set(annotation)
        df = df[df["annotation"].isin(allowed)].copy()

    lig_col = "ligand.symbol" if "ligand.symbol" in df.columns else "ligand"
    rec_col = "receptor.symbol" if "receptor.symbol" in df.columns else "receptor"

    def _to_subunits(col_name: str, fallback_col: str) -> list[tuple[str, ...]]:
        if col_name in df.columns:
            res = []
            for v in df[col_name].values:
                if isinstance(v, (tuple, list)):
                    res.append(tuple(str(g).strip() for g in v if str(g).strip()))
                else:
                    res.append(_parse_subunits(v))
            return res
        return [_parse_subunits(v) for v in df[fallback_col].values]

    out = pd.DataFrame(
        {
            "interaction_name": df["interaction_name"].astype(str).values,
            "pathway_name": df["pathway_name"].astype(str).values,
            "ligand": df["ligand"].astype(str).values,
            "receptor": df["receptor"].astype(str).values,
            "ligand_subunits": _to_subunits("ligand_subunits", lig_col),
            "receptor_subunits": _to_subunits("receptor_subunits", rec_col),
            "annotation": df["annotation"].astype(str).values,
        }
    )
    for cf_col in ("agonist", "antagonist", "co_A_receptor", "co_I_receptor"):
        if cf_col in df.columns:
            out[cf_col] = df[cf_col].fillna("").astype(str).str.strip().values
        else:
            out[cf_col] = ""

    out = (
        out[out["ligand_subunits"].map(len).gt(0) & out["receptor_subunits"].map(len).gt(0)]
        .drop_duplicates(subset=["interaction_name"])
        .drop_duplicates(subset=["ligand_subunits", "receptor_subunits", "pathway_name"])
        .reset_index(drop=True)
    )
    inferred_sp = _infer_species(resource) or (
        resource.attrs.get("species") if isinstance(resource, pd.DataFrame) else None
    )
    if inferred_sp is not None:
        out.attrs["species"] = inferred_sp
    return out

from importlib.util import find_spec

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

import sctruechat as stc

needs_pycirclize = pytest.mark.skipif(
    find_spec("pycirclize") is None, reason="pycirclize is optional"
)
CHORD = pytest.param("chord", marks=needs_pycirclize)
LABELS = dict(condition_a_label="ctrl", condition_b_label="stim")


@pytest.fixture
def pathway(synthetic_adata):
    """One cell type is present in the stimulated condition only."""
    obs = synthetic_adata.obs
    lost = sorted(obs["cell_type"].unique())[0]
    keep = ~((obs["cell_type"] == lost) & (obs["condition"] == "ctrl"))
    diff = stc.tl.compare_conditions(
        synthetic_adata[keep.to_numpy()].copy(), "cell_type", "condition", "ctrl", "stim"
    )
    return diff["pathway"], diff["lr"], lost


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _texts(fig):
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text)]


def test_composition_marks_pairs_with_a_missing_cell_type(pathway):
    *tables, lost = pathway
    for table in tables:
        with_lost = (table["source"] == lost) | (table["target"] == lost)
        assert with_lost.any() and not with_lost.all()
        assert (table.loc[with_lost, "composition"] == "b_only").all()
        assert (table.loc[~with_lost, "composition"] == "shared").all()


@pytest.mark.parametrize("layout", ["circle", "hierarchy", CHORD])
def test_compare_networks_marks_missing_cell_types(pathway, layout):
    table, _, lost = pathway
    cells = sorted(set(table["source"]))
    fig = stc.pl.compare_networks(
        table,
        layout=layout,
        receivers=cells[:1],
        groups={c: "first" if c == lost else "other" for c in cells},
        **LABELS,
    )
    fig.canvas.draw()
    assert _texts(fig).count(f"Not present: {lost}") == 1


@needs_pycirclize
def test_compare_networks_widths_share_one_scale(pathway):
    table = pathway[0]
    table = table[table["composition"] == "shared"].copy()
    table["pathway_score_a"] = 0.5 * table["pathway_score_b"]
    fig = stc.pl.compare_networks(table, layout="chord", **LABELS)
    # Sector arcs of condition A span half the angle of condition B
    spans = []
    for ax in fig.axes:
        arcs = [p for p in ax.patches if p.get_path().get_extents().y0 >= 94.9]
        spans.append(sum(p.get_path().get_extents().width for p in arcs))
    assert spans[0] == pytest.approx(0.5 * spans[1], rel=0.05)


@pytest.mark.parametrize("layout", ["circle", CHORD])
def test_compare_networks_with_a_silent_condition(pathway, layout):
    table = pathway[0].assign(pathway_score_a=0.0)
    stc.pl.compare_networks(table, layout=layout, **LABELS).canvas.draw()


def test_compare_networks_rejects_bad_input(pathway):
    table, _, lost = pathway
    with pytest.raises(ValueError, match="Unknown layout"):
        stc.pl.compare_networks(table, layout="ring")
    with pytest.raises(ValueError, match="receivers"):
        stc.pl.compare_networks(table, layout="hierarchy")
    with pytest.raises(ValueError, match="misses cell types"):
        stc.pl.compare_networks(table, groups={lost: "x"})

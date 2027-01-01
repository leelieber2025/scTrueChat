from importlib.util import find_spec

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import sctruechat as stc
from sctruechat.pl._style import STYLES, get_palette

pl = stc.pl
needs_pycirclize = pytest.mark.skipif(
    find_spec("pycirclize") is None, reason="pycirclize is optional"
)


@pytest.fixture
def ctrl(synthetic_adata):
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    stc.tl.communicate(ctrl, groupby="cell_type", n_perms=10)
    return ctrl


@pytest.fixture
def diff(synthetic_adata):
    return stc.tl.compare_conditions(
        synthetic_adata,
        groupby="cell_type",
        condition_key="condition",
        condition_a="ctrl",
        condition_b="stim",
        donor_key="donor",
    )


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _render(obj):
    fig = obj if isinstance(obj, plt.Figure) else obj.figure
    fig.canvas.draw()
    return fig


@pytest.mark.parametrize(
    "plot",
    [
        lambda a: pl.circle_plot(a),
        lambda a: pl.circle_plot(a, pathway="TNF", top_edges=None),
        lambda a: pl.hierarchy_plot(a, receivers=["T_cell"]),
        pytest.param(lambda a: pl.chord_plot(a, pathway="TNF"), marks=needs_pycirclize),
        pytest.param(lambda a: pl.chord_gene_plot(a, pathways="TNF"), marks=needs_pycirclize),
        lambda a: pl.network_heatmap(a, pathway="TNF", annotate=True),
        lambda a: pl.dotplot(a, top_n=5, title="LR"),
        lambda a: pl.contribution(a, pathway="TNF"),
        lambda a: pl.signaling_roles_network(a, pathway="TNF"),
        lambda a: pl.signaling_roles_heatmap(a, pattern="incoming"),
        lambda a: pl.signaling_roles_scatter(a),
    ],
)
def test_single_condition_plots(ctrl, plot):
    _render(plot(ctrl))


@pytest.mark.parametrize(
    "plot",
    [
        lambda d: pl.compare_interactions(d["lr"]),
        lambda d: pl.info_flow(d["pathway"]),
        lambda d: pl.info_flow(d["pathway"], mode="stacked"),
        lambda d: pl.info_flow(d["pathway"], mode="paired"),
        lambda d: pl.diff_circle_plot(d["pathway"]),
        lambda d: pl.diff_heatmap(d["pathway"], pathway="TNF", annotate=True),
        lambda d: pl.diff_dotplot(d["lr"], direction="up"),
        lambda d: pl.signaling_changes_scatter(d["pathway"], cell_type="Mono"),
        lambda d: pl.rewiring_scatter(d["pathway"]),
    ],
)
def test_two_condition_plots(diff, plot):
    _render(plot(diff))


def test_colors_are_stable_across_pathway_subsets(ctrl):
    pw = ctrl.uns["sctruechat"]["pathway_res"]
    colors = get_palette(sorted(set(pw["source"]) | set(pw["target"])))
    for pathway in (None, "TNF"):
        ax = pl.circle_plot(ctrl, pathway=pathway)
        faces = {t.get_text(): n.get_markerfacecolor() for t, n in zip(ax.texts, ax.lines)}
        assert {c: faces[c] for c in colors} == colors


def test_palette_interpolates_beyond_26_labels():
    labels = [f"c{i}" for i in range(40)]
    assert len(set(get_palette(labels).values())) == 40
    assert get_palette(["a", "b"], {"b": "#000000"}) == {"a": STYLES["cellchat"].cells[0], "b": "#000000"}


def test_diff_heatmap_margins_keep_gain_and_loss_separate():
    df = pd.DataFrame(
        {
            "source": ["A", "A"],
            "target": ["A", "B"],
            "pathway_name": "P",
            "delta_pathway": [0.5, -0.5],
        }
    )
    fig = pl.diff_heatmap(df)
    widths = [p.get_width() for ax in fig.axes for p in ax.patches]
    assert np.isclose(widths, 0.5).any() and np.isclose(widths, -0.5).any()


def test_invalid_arguments(ctrl, diff):
    with pytest.raises(ValueError, match="No interactions left"):
        pl.circle_plot(ctrl, pathway="NOPE")
    with pytest.raises(ValueError, match="Unknown receivers"):
        pl.hierarchy_plot(ctrl, receivers=["NOPE"])
    with pytest.raises(ValueError, match="Unknown mode"):
        pl.info_flow(diff["pathway"], mode="NOPE")


@pytest.fixture
def reset_style():
    yield
    pl.set_style()


@pytest.mark.parametrize("name", list(STYLES))
def test_styles_apply_to_all_plots(ctrl, diff, reset_style, name):
    pl.set_style(name)
    style = STYLES[name]
    assert len(set(style.cells)) == len(style.cells) >= 20
    cells = sorted(set(diff["pathway"]["source"]))
    assert list(get_palette(cells).values()) == list(style.cells[: len(cells)])
    bars = pl.compare_interactions(diff["lr"]).axes[0].patches
    assert [matplotlib.colors.to_hex(b.get_facecolor()).upper() for b in bars] == list(style.cond)
    for fig in (
        pl.network_heatmap(ctrl),
        pl.diff_heatmap(diff["pathway"]),
        pl.dotplot(ctrl, top_n=5),
        pl.rewiring_scatter(diff["pathway"]),
        *(pl.signaling_roles_heatmap(ctrl, pattern=p) for p in ("outgoing", "incoming", "overall")),
    ):
        _render(fig)


def test_unknown_style():
    with pytest.raises(ValueError, match="Unknown style"):
        pl.set_style("nope")


def test_network_heatmap_weight_and_count(ctrl):
    fig_w = pl.network_heatmap(ctrl, measure="weight")
    fig_c = pl.network_heatmap(ctrl, measure="count", annotate=True)
    assert isinstance(fig_w, plt.Figure)
    assert isinstance(fig_c, plt.Figure)
    assert fig_w.axes[0].get_ylabel() == "Sources (Sender)"
    assert fig_w.axes[0].get_xlabel() == "Targets (Receiver)"
    plt.close(fig_w)
    plt.close(fig_c)


def test_circle_count_pattern_dotplot_and_rank_similarity(ctrl, diff):
    ax_cnt = pl.circle_plot(ctrl, measure="count")
    assert isinstance(ax_cnt, plt.Axes)
    plt.close(ax_cnt.figure)

    pats = stc.tl.identify_patterns(ctrl, pattern="outgoing", n_patterns=2)
    fig_pd = pl.pattern_dotplot(pats)
    assert isinstance(fig_pd, plt.Figure)
    plt.close(fig_pd)

    ax_rs = pl.rank_similarity(diff["pathway"])
    assert isinstance(ax_rs, plt.Axes)
    plt.close(ax_rs.figure)



def test_signaling_roles_scatter_rejects_zero_scores():
    table = pd.DataFrame({
        "source": ["A"], "target": ["B"], "pathway_name": ["P"], "pathway_score": [0.0],
    })
    with pytest.raises(ValueError, match="No positive signaling scores"):
        stc.pl.signaling_roles_scatter(table)

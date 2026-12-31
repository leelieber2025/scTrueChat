import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sctruechat as stc


def test_all_cellchat_style_plots_render(synthetic_adata):
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    stc.tl.communicate(ctrl, groupby="cell_type", resource="sctruechat_human")
    diff = stc.tl.compare_conditions(
        synthetic_adata,
        groupby="cell_type",
        condition_key="condition",
        condition_a="ctrl",
        condition_b="stim",
        resource="sctruechat_human",
    )

    fig1 = stc.pl.dotplot(ctrl, top_n=5)
    assert isinstance(fig1, plt.Figure)
    plt.close(fig1)

    fig2 = stc.pl.info_flow(diff["pathway"], condition_a_label="Ctrl", condition_b_label="Stim")
    assert isinstance(fig2, plt.Figure)
    plt.close(fig2)

    fig3 = stc.pl.diff_heatmap(diff["pathway"], pathway="TNF")
    assert isinstance(fig3, plt.Figure)
    plt.close(fig3)

    fig4 = stc.pl.signaling_roles_heatmap(ctrl, pattern="outgoing")
    assert isinstance(fig4, plt.Figure)
    plt.close(fig4)

    ax5 = stc.pl.rewiring_scatter(diff["pathway"])
    assert isinstance(ax5, plt.Axes)
    plt.close(ax5.figure)

    ax6 = stc.pl.circle_plot(ctrl, pathway="TNF")
    assert isinstance(ax6, plt.Axes)
    plt.close(ax6.figure)

    fig7 = stc.pl.chord_plot(ctrl, pathway="TNF")
    assert isinstance(fig7, plt.Figure)
    plt.close(fig7)

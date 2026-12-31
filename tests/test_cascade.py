import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import sctruechat as stc


def test_relay_prior_loads():
    h = stc.db.load_relay_prior("human")
    m = stc.db.load_relay_prior("mouse")
    assert len(h) > 300 and len(m) > 300
    assert {"primary_ligand", "relay_ligand", "weight"}.issubset(h.columns)


def test_infer_cascades_mode_a_and_mode_b_and_sankey(synthetic_adata):
    # Mode B: Perturbation-calibrated relay prior (custom tiny prior matching synthetic genes)
    ctrl = synthetic_adata[synthetic_adata.obs["condition"] == "ctrl"].copy()
    stc.tl.communicate(ctrl, groupby="cell_type", resource="sctruechat_human")
    prior = pd.DataFrame(
        {
            "primary_ligand": ["TNF", "IFNB1"],
            "relay_ligand": ["IL2", "TNF"],
            "weight": [0.8, 0.7],
        }
    )
    casc_b = stc.tl.infer_cascades(ctrl, relay_prior=prior, min_hop_score=0.05)
    assert not casc_b["paths"].empty
    assert {"direct_score", "indirect_score", "total_score", "top_mediator"}.issubset(
        casc_b["summary"].columns
    )
    assert "cascades" in ctrl.uns["sctruechat"]

    # Mode A: Data-driven two-condition cascades (zero external prior)
    diff = stc.tl.compare_conditions(
        synthetic_adata,
        groupby="cell_type",
        condition_key="condition",
        condition_a="ctrl",
        condition_b="stim",
        resource="sctruechat_human",
    )
    stim = synthetic_adata[synthetic_adata.obs["condition"] == "stim"].copy()
    stc.tl.communicate(stim, groupby="cell_type", resource="sctruechat_human")
    casc_a = stc.tl.infer_cascades(stim, diff_lr=diff["lr"], min_hop_score=0.05, lfc_thresh=0.5)
    assert not casc_a["paths"].empty

    # Render Sankey plot
    ax = stc.pl.cascade_sankey(casc_b, top_n=10)
    assert isinstance(ax, plt.Axes)
    plt.close(ax.figure)

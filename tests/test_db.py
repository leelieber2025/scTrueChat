import pandas as pd
import pytest

import sctruechat as stc


def test_builtin_resources_and_supplement_load():
    names = stc.db.list_resources()
    for expected in ("cellchat_human", "cellchat_mouse", "sctruechat_human", "sctruechat_mouse"):
        assert expected in names

    cc_human = stc.db.load_resource("cellchat_human")
    stc_human = stc.db.load_resource("sctruechat_human")
    assert len(stc_human) > len(cc_human) > 3000
    assert {"interaction_name", "pathway_name", "ligand_subunits", "receptor_subunits"}.issubset(
        stc_human.columns
    )
    # Perturbation-validated 2019-2025 supplement pairs present in sctruechat_human
    inters = set(stc_human["interaction_name"])
    for pair in ("IFNL1_IFNLR1_IL10RB", "IL17D_CD93", "FGL1_LAG3", "CD24_SIGLEC10"):
        assert pair in inters

    stc_mouse = stc.db.load_resource("sctruechat_mouse")
    assert len(stc_mouse) > 3000
    assert "Il17d_Cd93" in set(stc_mouse["interaction_name"])

    cofactors_h = stc.db.load_cofactors("human")
    cofactors_m = stc.db.load_cofactors("mouse")
    assert len(cofactors_h) >= 30 and len(cofactors_m) >= 30


def test_custom_resource_and_filter():
    custom = pd.DataFrame(
        {
            "ligand": ["TNF", "IL2"],
            "receptor": ["TNFRSF1A", "IL2RA_IL2RB_IL2RG"],
            "pathway_name": ["TNF", "IL2"],
        }
    )
    res = stc.db.load_resource(custom)
    assert len(res) == 2
    assert res.loc[1, "receptor_subunits"] == ("IL2RA", "IL2RB", "IL2RG")

    with pytest.raises(ValueError, match="Unknown resource"):
        stc.db.load_resource("nonexistent_db")

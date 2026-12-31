import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp


@pytest.fixture
def synthetic_adata() -> ad.AnnData:
    """Synthetic two-condition scRNA-seq AnnData with known LR signaling."""
    rng = np.random.default_rng(42)
    genes = [
        "TNF", "TNFRSF1A", "TNFRSF1B",
        "IFNB1", "IFNAR1", "IFNAR2",
        "IL2", "IL2RA", "IL2RB", "IL2RG",
    ] + [f"BG_{i}" for i in range(90)]

    n_genes = len(genes)
    g2i = {g: i for i, g in enumerate(genes)}

    cell_types = ["Mono", "T_cell", "B_cell"]
    conditions = ["ctrl", "stim"]
    n_per_group = 25

    X_blocks = []
    obs_rows = []
    for cond in conditions:
        for ct in cell_types:
            X = rng.exponential(0.15, size=(n_per_group, n_genes))
            # Zero out 70% of background to simulate sparse scRNA-seq
            X[rng.random(X.shape) < 0.7] = 0.0

            # Clear sender/receiver biology:
            # Mono secretes TNF -> targets Mono & T_cell (TNFRSF1A)
            if ct == "Mono":
                X[:, g2i["TNF"]] = 2.5 if cond == "ctrl" else 4.5
                X[:, g2i["TNFRSF1A"]] = 1.8
                X[:, g2i["IFNB1"]] = 0.5 if cond == "ctrl" else 3.5
            if ct == "T_cell":
                X[:, g2i["TNFRSF1A"]] = 1.5
                X[:, g2i["IFNAR1"]] = 2.0
                X[:, g2i["IFNAR2"]] = 1.6
                X[:, g2i["IL2"]] = 1.0 if cond == "ctrl" else 3.0
                # Sparse receptor (<10% cells in ctrl, higher in stim)
                X[:, g2i["IL2RA"]] = 0.0
                X[:2, g2i["IL2RA"]] = 2.0 if cond == "ctrl" else 3.5
                X[:, g2i["IL2RB"]] = 1.4
                X[:, g2i["IL2RG"]] = 1.8
            if ct == "B_cell":
                X[:, g2i["IFNAR1"]] = 1.2
                X[:, g2i["IFNAR2"]] = 0.9

            X_blocks.append(sp.csr_matrix(X.astype(np.float32)))
            for k in range(n_per_group):
                obs_rows.append(
                    {
                        "cell_type": ct,
                        "condition": cond,
                        "donor": f"D{(k % 4) + 1}",
                        "cell_id": f"{cond}_{ct}_{k}",
                    }
                )

    X_all = sp.vstack(X_blocks, format="csr")
    obs = pd.DataFrame(obs_rows).set_index("cell_id")
    var = pd.DataFrame(index=genes)
    return ad.AnnData(X=X_all, obs=obs, var=var)

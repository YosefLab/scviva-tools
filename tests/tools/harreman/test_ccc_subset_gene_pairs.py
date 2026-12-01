"""compute_cell_communication(subset_gene_pairs=...) labels its results with the tested pairs.

The scores were computed for the subset, but the result table was built from all of
uns["gene_pairs"], so any proper subset raised a length-mismatch ValueError.
"""

import anndata as ad
import numpy as np
import pandas as pd
import torch

import scviva.tools.harreman as harreman

CPU = torch.device("cpu")
PAIRS = [("L", "R"), ("S", "R"), ("T", "R")]
SUBSET = [("L", "R"), ("T", "R")]


def _adata():
    rng = np.random.default_rng(0)
    n = 300
    x = rng.poisson(1.0, (n, 4)).astype(float)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=["L", "R", "S", "T"]),
    )
    adata.layers["counts"] = x.copy()
    adata.obsm["spatial"] = rng.random((n, 2)) * 200
    harreman.tl.compute_knn_graph(
        adata, compute_neighbors_on_key="spatial", weighted_graph=False, n_neighbors=8
    )
    adata.uns["gene_pairs"] = list(PAIRS)
    adata.uns["gene_pairs_per_metabolite"] = {
        "m1": {"gene_pair": PAIRS[:2], "gene_type": [("LIG", "REC")] * 2},
        "m2": {"gene_pair": PAIRS[2:], "gene_type": [("LIG", "REC")]},
    }
    return adata


def _run(subset_gene_pairs):
    adata = _adata()
    harreman.tl.compute_cell_communication(
        adata,
        layer_key_p_test="counts",
        layer_key_np_test="counts",
        model="danb",
        subset_gene_pairs=subset_gene_pairs,
        M=20,
        seed=0,
        test="both",
        device=CPU,
    )
    return adata.uns["ccc_results"]


def test_subset_gene_pairs_results_match_full_run():
    full = _run(None)["cell_com_df_gp"]
    sub_res = _run(list(SUBSET))
    sub = sub_res["cell_com_df_gp"]

    assert list(zip(sub["Gene 1"], sub["Gene 2"], strict=True)) == SUBSET
    full = full.set_index(["Gene 1", "Gene 2"]).loc[SUBSET]
    # per-pair statistics do not depend on the other tested pairs (FDR does)
    for col in ["C_p", "Z", "Z_pval", "C_np", "pval_np"]:
        np.testing.assert_allclose(sub[col].to_numpy(), full[col].to_numpy(), rtol=1e-10)

    # m1 keeps only its tested pair, m2 its only pair
    assert sorted(sub_res["cell_com_df_m"]["Metabolite"]) == ["m1", "m2"]

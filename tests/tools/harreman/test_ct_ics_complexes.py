"""compute_ct_interacting_cell_scores keeps gene pairs whose side is a complex.

Regression test: complexes are lists in ``uns`` and in the result tables but were turned into
tuples for the significant pairs, so ``list != tuple`` silently dropped every complex pair. The
parametric and permutation loops also disagreed on whether a complex index is a list or a tuple.
"""

import anndata as ad
import numpy as np
import pandas as pd
import torch

import scviva.tools.harreman as harreman

COMPLEX = ["R1a", "R1b"]
GENE_PAIRS = [("L1", COMPLEX), (COMPLEX, "L1"), ("L2", "R2")]
CT_PAIRS = [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]


def _adata():
    rng = np.random.default_rng(1)
    n = 500
    genes = ["L1", "R1a", "R1b", "L2", "R2"]
    x = rng.poisson(2.0, (n, len(genes))).astype(float)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame(
            {"lab": pd.Categorical(rng.choice(["A", "B"], n))}, index=[f"c{i}" for i in range(n)]
        ),
        var=pd.DataFrame(index=genes),
    )
    adata.layers["counts"] = x.copy()
    adata.obsm["spatial"] = rng.random((n, 2)) * 220
    harreman.tl.compute_knn_graph(
        adata,
        compute_neighbors_on_key="spatial",
        distances_obsp_key=None,
        weighted_graph=False,
        neighborhood_radius=15.0,
        n_neighbors=None,
        neighborhood_factor=3,
        sample_key=None,
        tree=None,
    )
    adata.uns.update(
        {
            "fix_ct": "all",
            "cell_type_key": "lab",
            "gene_pairs": list(GENE_PAIRS),
            "cell_type_pairs": list(CT_PAIRS),
            "gene_pairs_per_ct_pair": {ct: list(GENE_PAIRS) for ct in CT_PAIRS},
            "gene_pairs_per_metabolite": {
                "m1": {"gene_pair": GENE_PAIRS[:2], "gene_type": [("LIG", "REC"), ("REC", "LIG")]},
                "m2": {"gene_pair": [GENE_PAIRS[2]], "gene_type": [("LIG", "REC")]},
            },
        }
    )
    return adata


def test_complex_pairs_reach_interacting_cell_scores():
    adata = _adata()
    harreman.tl.compute_ct_cell_communication(
        adata,
        layer_key_p_test="counts",
        layer_key_np_test="counts",
        model="normal",
        cell_type_key="lab",
        M=20,
        seed=0,
        test="both",
        device=torch.device("cpu"),
    )
    # keep every interaction so that the complex pairs are among the "significant" ones
    harreman.tl.select_significant_interactions(
        adata, ct_aware=True, test="parametric", use_FDR=False, threshold=1.01
    )
    harreman.tl.compute_ct_interacting_cell_scores(
        adata, test="both", restrict_significance="both", device=torch.device("cpu")
    )

    sig_ind = [gp for gps in adata.uns["gene_pairs_ind_per_ct_pair_sig"].values() for gp in gps]
    assert any(isinstance(side, list) for gp in sig_ind for side in gp), (
        "complex pairs were dropped"
    )
    for test in ("p", "np"):
        cols = adata.obsm[f"ct_interacting_cell_results_{test}_gp_cs_df"].columns
        assert any("R1a_R1b" in c for c in cols), (
            f"no complex pair among {test} interacting-cell scores"
        )
        assert any("L2_R2" in c for c in cols)

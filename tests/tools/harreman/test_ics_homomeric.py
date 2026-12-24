"""Parametric interacting cell scores of homomeric pairs (same gene or complex on both sides).

Their per-cell second moment was replaced by Wtot2, the sum over the whole graph, so every
per-cell Z was about 0 (SD 0.01 on null data); complexes, which are tuples in the interacting
cell scores, were not recognised as homomeric (halved score, unhalved moment: SD 0.5).
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

import scviva.tools.harreman as harreman
from scviva.tools.harreman.tools.cell_communication._ccc_scoring import _is_homomeric

CPU = torch.device("cpu")


@pytest.mark.parametrize(
    ("g1", "g2", "expected"),
    [
        ("H", "H", True),
        (3, 3, True),
        ("L", "R", False),
        (["A", "B"], ["A", "B"], True),
        (("A", "B"), ("B", "A"), True),
        ([0, 1], (1, 0), True),
        (("A", "B"), ("A", "C"), False),
        ("A", ["A"], False),
    ],
)
def test_is_homomeric(g1, g2, expected):
    assert _is_homomeric(g1, g2) is expected


def test_homomeric_per_cell_z_is_calibrated_on_null_data():
    rng = np.random.default_rng(0)
    n = 2000
    genes = ["L", "R", "H", "A", "B"]
    x = rng.poisson(3.0, (n, len(genes))).astype(float)
    adata = ad.AnnData(
        X=x, obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]), var=pd.DataFrame(index=genes)
    )
    adata.layers["counts"] = x.copy()
    adata.obsm["spatial"] = rng.random((n, 2)) * 100
    harreman.tl.compute_knn_graph(
        adata,
        compute_neighbors_on_key="spatial",
        weighted_graph=False,
        n_neighbors=8,
        use_gpu=False,
    )
    pairs = [("L", "R"), ("H", "H"), (["A", "B"], ["A", "B"])]
    adata.uns["gene_pairs"] = pairs
    adata.uns["gene_pairs_per_metabolite"] = {
        f"m{i}": {"gene_pair": [p], "gene_type": [("LIG", "REC")]} for i, p in enumerate(pairs)
    }
    harreman.tl.compute_cell_communication(
        adata,
        layer_key_p_test="counts",
        layer_key_np_test="counts",
        model="normal",
        test="parametric",
        device=CPU,
    )
    harreman.tl.select_significant_interactions(adata, test="parametric", threshold=1.0)
    harreman.tl.compute_interacting_cell_scores(adata, test="parametric", device=CPU)

    Z = np.asarray(adata.uns["interacting_cell_results"]["p"]["gp"]["Z"])
    sd = dict(zip(adata.uns["gene_pairs_sig_names"], Z.std(axis=0), strict=True))
    assert 0.9 < sd["H_H"] < 1.1
    assert 0.9 < sd["A_B_A_B"] < 1.1
    # heteromeric: the smaller |Z| of the two sides, unchanged
    assert 0.7 < sd["L_R"] < 0.9


def test_non_parametric_scores_do_not_keep_the_permutation_scores():
    """The cells x pairs x M permutation scores (GiBs on real data) are reduced to counts."""
    rng = np.random.default_rng(1)
    n, M = 300, 19
    genes = ["L", "R", "H"]
    x = rng.poisson(3.0, (n, len(genes))).astype(float)
    adata = ad.AnnData(
        X=x, obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]), var=pd.DataFrame(index=genes)
    )
    adata.layers["counts"] = x.copy()
    adata.obsm["spatial"] = rng.random((n, 2)) * 100
    harreman.tl.compute_knn_graph(
        adata,
        compute_neighbors_on_key="spatial",
        weighted_graph=False,
        n_neighbors=8,
        use_gpu=False,
    )
    pairs = [("L", "R"), ("H", "H")]
    adata.uns["gene_pairs"] = pairs
    adata.uns["gene_pairs_per_metabolite"] = {
        "m0": {"gene_pair": pairs, "gene_type": [("LIG", "REC")] * 2}
    }
    harreman.tl.compute_cell_communication(
        adata,
        layer_key_p_test="counts",
        layer_key_np_test="counts",
        model="normal",
        test="parametric",
        device=CPU,
    )
    harreman.tl.select_significant_interactions(adata, test="parametric", threshold=1.0)
    harreman.tl.compute_interacting_cell_scores(adata, test="non-parametric", M=M, device=CPU)

    res = adata.uns["interacting_cell_results"]["np"]
    for level, n_cols in (("gp", 2), ("m", 1)):
        assert set(res[level]) == {"cs", "pval", "FDR", "cs_sig_pval", "cs_sig_FDR"}
        pval = res[level]["pval"]
        assert pval.shape == (n, n_cols)
        # (exceedances + 1) / (M + 1), the larger of the two permuted sides
        counts = pval * (M + 1)
        np.testing.assert_allclose(counts, np.round(counts), atol=1e-4)
        assert pval.min() >= 1 / (M + 1) - 1e-6
        assert pval.max() <= 1.0
        assert len(np.unique(pval)) > 3

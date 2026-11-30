"""Centered non-parametric scores come from layer_key_np_test, and ICS ignores barcode_key.

With center_counts_for_np_test=True and test="both", the observed non-parametric scores were
copied from the parametric ones even when the two tests read different layers, so they did not
match the permutations drawn from layer_key_np_test. Interacting cell scores on a deconvolution
AnnData (uns["barcode_key"]) passed the spot barcodes as cell labels and failed with a KeyError.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

import scviva.tools.harreman as harreman

CT_PAIRS = [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]
CPU = torch.device("cpu")


def _adata():
    rng = np.random.default_rng(0)
    n = 300
    x = rng.poisson(1.0, (n, 3)).astype(float)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame(
            {"lab": pd.Categorical(rng.choice(["A", "B"], n))}, index=[f"c{i}" for i in range(n)]
        ),
        var=pd.DataFrame(index=["L", "R", "S"]),
    )
    adata.layers["counts"] = x.copy()
    # a different layer for the non-parametric test (not a rescaling of counts)
    adata.layers["other"] = rng.poisson(2.0, (n, 3)).astype(float)
    adata.obsm["spatial"] = rng.random((n, 2)) * 200
    harreman.tl.compute_knn_graph(
        adata, compute_neighbors_on_key="spatial", weighted_graph=False, n_neighbors=8
    )
    pairs = [("L", "R"), ("S", "R")]
    adata.uns.update(
        {
            "fix_ct": "all",
            "cell_type_key": "lab",
            "gene_pairs": pairs,
            "cell_type_pairs": list(CT_PAIRS),
            "gene_pairs_per_ct_pair": {ct: list(pairs) for ct in CT_PAIRS},
            "gene_pairs_per_metabolite": {
                "m": {"gene_pair": list(pairs), "gene_type": [("LIG", "REC")] * 2}
            },
        }
    )
    return adata


def _ccc(adata, test, np_layer, ct=False):
    kwargs = {
        "layer_key_p_test": "counts",
        "layer_key_np_test": np_layer,
        "model": "normal",
        "center_counts_for_np_test": True,
        "M": 5,
        "seed": 0,
        "test": test,
        "device": CPU,
    }
    if ct:
        harreman.tl.compute_ct_cell_communication(adata, cell_type_key="lab", **kwargs)
        return adata.uns["ct_ccc_results"]["np"]["gp"]["cs"]
    harreman.tl.compute_cell_communication(adata, **kwargs)
    return adata.uns["ccc_results"]["np"]["gp"]["cs"]


@pytest.mark.parametrize("ct", [False, True], ids=["agnostic", "cell_type"])
def test_centered_np_scores_use_the_np_layer(ct):
    both = _ccc(_adata(), "both", "other", ct=ct)
    np_only = _ccc(_adata(), "non-parametric", "other", ct=ct)
    np.testing.assert_allclose(both, np_only, rtol=1e-12, atol=1e-12)
    # and they differ from the parametric-layer scores (what was copied before)
    same_layer = _ccc(_adata(), "both", "counts", ct=ct)
    assert not np.allclose(both, same_layer)


def _ics(adata, test):
    harreman.tl.compute_interacting_cell_scores(
        adata, test=test, compute_significance=None, device=CPU
    )
    return adata.uns["interacting_cell_results"]


def _ics_ready(np_layer):
    adata = _adata()
    _ccc(adata, "both", np_layer)
    harreman.tl.select_significant_interactions(adata, test="non-parametric", threshold=1.01)
    return adata


def test_centered_np_interacting_cell_scores_use_the_np_layer():
    both = _ics(_ics_ready("other"), "both")["np"]["gp"]["cs"]
    np_only = _ics(_ics_ready("other"), "non-parametric")["np"]["gp"]["cs"]
    np.testing.assert_allclose(both, np_only, rtol=1e-12, atol=1e-12)


def test_interacting_cell_scores_ignore_barcode_key():
    reference = _ics(_ics_ready("other"), "both")
    adata = _ics_ready("other")
    # deconvolution AnnData: rows are spot x cell type, barcodes repeat across cell types
    adata.obs["barcodes"] = [f"spot{i // 2}" for i in range(adata.n_obs)]
    adata.uns["barcode_key"] = "barcodes"
    result = _ics(adata, "both")
    for test in ("p", "np"):
        np.testing.assert_array_equal(result[test]["gp"]["cs"], reference[test]["gp"]["cs"])


def test_interacting_cell_scores_without_significant_pairs_raise():
    adata = _ics_ready("other")
    harreman.tl.select_significant_interactions(adata, test="non-parametric", threshold=0.0)
    with pytest.raises(ValueError, match="no significant gene pairs"):
        _ics(adata, "both")

"""check_analytic_null needs both tests.

It compares the parametric (analytic) null with the permutation null. With the non-parametric test
alone the analytic second moment was never computed and the call failed with UnboundLocalError;
it now raises a clear ValueError. With the parametric test alone it has no effect and warns.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

import scviva.tools.harreman as harreman

CT_PAIRS = [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]


def _adata():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.poisson(1.0, (n, 2)).astype(float)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame(
            {"lab": pd.Categorical(rng.choice(["A", "B"], n))}, index=[f"c{i}" for i in range(n)]
        ),
        var=pd.DataFrame(index=["L", "R"]),
    )
    adata.layers["counts"] = x.copy()
    adata.obsm["spatial"] = rng.random((n, 2)) * 200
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
            "gene_pairs": [("L", "R")],
            "cell_type_pairs": list(CT_PAIRS),
            "gene_pairs_per_ct_pair": {ct: [("L", "R")] for ct in CT_PAIRS},
            "gene_pairs_per_metabolite": {
                "m": {"gene_pair": [("L", "R")], "gene_type": [("LIG", "REC")]}
            },
        }
    )
    return adata


def _ct(adata, test):
    harreman.tl.compute_ct_cell_communication(
        adata,
        layer_key_p_test="counts",
        layer_key_np_test="counts",
        model="normal",
        cell_type_key="lab",
        M=5,
        seed=0,
        test=test,
        check_analytic_null=True,
        device=torch.device("cpu"),
    )


def _agnostic(adata, test):
    harreman.tl.compute_cell_communication(
        adata,
        layer_key_p_test="counts",
        layer_key_np_test="counts",
        model="normal",
        M=5,
        seed=0,
        test=test,
        check_analytic_null=True,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize("run", [_ct, _agnostic])
def test_non_parametric_only_raises(run):
    with pytest.raises(ValueError, match="check_analytic_null"):
        run(_adata(), "non-parametric")


@pytest.mark.parametrize("run", [_ct, _agnostic])
def test_parametric_only_warns(run):
    with pytest.warns(UserWarning, match="check_analytic_null"):
        run(_adata(), "parametric")


def test_both_runs_and_stores_the_analytic_null():
    adata = _adata()
    _ct(adata, "both")
    assert "analytic_null" in adata.uns["ct_ccc_results"]["np"]


def test_interacting_cell_scores_analytic_null_runs():
    # The interacting-cell scores are per cell (cells x pairs); the analytic null must use the
    # per-cell Z function. It used the gene-pair one and failed with an IndexError.
    adata = _adata()
    _agnostic(adata, "both")
    harreman.tl.select_significant_interactions(adata, test="parametric", threshold=1.0)
    harreman.tl.compute_interacting_cell_scores(
        adata,
        test="both",
        compute_significance="both",
        M=4,
        seed=0,
        check_analytic_null=True,
        device=torch.device("cpu"),
    )
    null = adata.uns["interacting_cell_results"]["np"]["analytic_null"]
    n_pairs = len(adata.uns["gene_pairs_sig"])
    assert null["gp_zs_perm"].shape == (adata.n_obs, n_pairs, 4)
    assert np.isfinite(null["gp_zs_perm"]).all()
    assert ((null["gp_pvals_perm"] >= 0) & (null["gp_pvals_perm"] <= 1)).all()

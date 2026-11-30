"""check_analytic_null needs both tests, computed from the same standardized values.

It compares the parametric (analytic) null with the permutation null. With the non-parametric test
alone the analytic second moment was never computed and the call failed with UnboundLocalError;
it now raises a clear ValueError. With the parametric test alone it has no effect and warns.
The permutation scores are evaluated with the parametric moments, so they must come from the same
standardized values: centering and the same layer for both tests are required.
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
        center_counts_for_np_test=True,
        M=5,
        seed=0,
        test=test,
        check_analytic_null=True,
        device=torch.device("cpu"),
    )


def _agnostic(adata, test, **kwargs):
    kwargs = {"layer_key_np_test": "counts", "center_counts_for_np_test": True, **kwargs}
    harreman.tl.compute_cell_communication(
        adata,
        layer_key_p_test="counts",
        model="normal",
        M=5,
        seed=0,
        test=test,
        check_analytic_null=True,
        device=torch.device("cpu"),
        **kwargs,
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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"center_counts_for_np_test": False}, "center_counts_for_np_test=False"),
        ({"layer_key_np_test": None}, "layer_key_np_test=None"),
    ],
)
def test_requires_the_same_standardized_values(kwargs, match):
    adata = _adata()
    with pytest.raises(ValueError, match=match):
        _agnostic(adata, "both", **kwargs)
    # validated before anything is written
    assert "ccc_results" not in adata.uns


def _ics_ready():
    """Agnostic CCC with the analytic null (two pairs, one a same-gene pair), all selected."""
    adata = _adata()
    adata.uns["gene_pairs"] = [("L", "R"), ("L", "L")]
    adata.uns["gene_pairs_per_metabolite"] = {
        "m": {"gene_pair": [("L", "R"), ("L", "L")], "gene_type": [("LIG", "REC")] * 2}
    }
    _agnostic(adata, "both")
    harreman.tl.select_significant_interactions(adata, test="non-parametric", threshold=1.01)
    return adata


def _ics(adata, **kwargs):
    harreman.tl.compute_interacting_cell_scores(
        adata, M=3, check_analytic_null=True, device=torch.device("cpu"), **kwargs
    )


def test_interacting_cell_scores_stores_the_per_cell_analytic_null():
    # Used to fail with an IndexError: the per-cell scores went to the bulk Z-score function.
    adata = _ics_ready()
    _ics(adata)
    res = adata.uns["interacting_cell_results"]
    n_pairs = len(adata.uns["gene_pairs_sig"])
    null = res["np"]["analytic_null"]
    assert null["gp_zs_perm"].shape == (adata.n_obs, n_pairs, 3)
    assert null["m_zs_perm"].shape == (adata.n_obs, len(adata.uns["metabolites"]), 3)
    assert np.isfinite(null["gp_zs_perm"]).all()
    # centering defaults to the value of compute_cell_communication (True here)
    np.testing.assert_array_equal(res["np"]["gp"]["cs"], res["p"]["gp"]["cs"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"test": "parametric", "compute_significance": "non-parametric"},
        {"compute_significance": None},
    ],
)
def test_interacting_cell_scores_without_permutations_warns(kwargs):
    with pytest.warns(UserWarning, match="check_analytic_null=True has no effect"):
        _ics(_ics_ready(), **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"test": "non-parametric"}, "parametric moments are not computed"),
        ({"compute_significance": "non-parametric"}, "parametric moments are not computed"),
        ({"center_counts_for_np_test": False}, "center_counts_for_np_test=False"),
    ],
)
def test_interacting_cell_scores_invalid_options_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _ics(_ics_ready(), **kwargs)

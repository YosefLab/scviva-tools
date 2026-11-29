"""fix_gp=True is only valid with the non-parametric test.

Under fix_gp the null shuffles cell-type labels across cells; the parametric moments (zero mean,
per-pair second moment) do not hold there, so the parametric Z-scores are not valid.
"""

import warnings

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
            "fix_ct": None,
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


def _run(adata, test, fix_gp):
    harreman.tl.compute_ct_cell_communication(
        adata,
        layer_key_p_test="counts",
        layer_key_np_test="counts",
        model="normal",
        cell_type_key="lab",
        M=10,
        seed=0,
        test=test,
        fix_gp=fix_gp,
        device=torch.device("cpu"),
    )


def test_parametric_with_fix_gp_raises():
    with pytest.raises(ValueError, match="fix_gp=True"):
        _run(_adata(), "parametric", True)


def test_both_with_fix_gp_warns_and_parametric_selection_raises():
    adata = _adata()
    with pytest.warns(UserWarning, match="fix_gp=True"):
        _run(adata, "both", True)
    with pytest.raises(ValueError, match="fix_gp=True"):
        harreman.tl.select_significant_interactions(adata, ct_aware=True, test="parametric")
    harreman.tl.select_significant_interactions(adata, ct_aware=True, test="non-parametric")
    assert "selected" in adata.uns["ct_ccc_results"]["cell_com_df_gp"]


def test_without_fix_gp_unchanged():
    adata = _adata()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*fix_gp=True.*")
        _run(adata, "parametric", False)
    harreman.tl.select_significant_interactions(adata, ct_aware=True, test="parametric")

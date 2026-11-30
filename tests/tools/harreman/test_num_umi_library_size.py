"""Library size (num_umi) of the expression models: default behaviour and `umi_counts_obs_key`.

By default Hotspot (restricted gene set) and CCC (gene-pair genes) sum counts over the analysed
genes only. That is kept for reproducibility, with a warning; `umi_counts_obs_key` opts into the
full library size, which makes a pair's parametric Z independent of the rest of the database.
Synthetic data: gene0/gene1 are high in the left half of the tissue (planted co-localised pair),
all other genes are iid Poisson(1).
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scviva.tools.harreman.hotspot import compute_local_autocorrelation
from scviva.tools.harreman.tools.cell_communication import (
    compute_cell_communication,
    compute_gene_pairs,
)
from scviva.tools.harreman.tools.knn import compute_knn_graph

N_OBS, N_GENES = 400, 300
GENES = [f"gene{i}" for i in range(N_GENES)]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, size=(N_OBS, 2))
    lam = np.ones((N_OBS, N_GENES))
    left = xy[:, 0] < 50
    lam[left, :2] = 6.0
    return rng.poisson(lam).astype(float), xy


def _adata(X, xy, n_pairs=None):
    ad = AnnData(
        X=X.copy(),
        obs=pd.DataFrame({"total_counts": X.sum(axis=1)}, index=[f"c{i}" for i in range(N_OBS)]),
        var=pd.DataFrame(index=GENES),
        obsm={"spatial": xy},
    )
    ad.layers["counts"] = X.copy()
    if n_pairs is not None:
        pairs = [f"pair{k}" for k in range(n_pairs)]
        lig = [f"gene{2 * k}" for k in range(n_pairs)]
        rec = [f"gene{2 * k + 1}" for k in range(n_pairs)]
        db = pd.DataFrame(0.0, index=GENES, columns=pairs)
        for p, l_, r_ in zip(pairs, lig, rec, strict=True):
            db.loc[l_, p] = 1.0
            db.loc[r_, p] = -1.0
        ad.varm["database"] = db
        ad.uns["database"] = "LR"
        ad.uns["ligand"] = pd.DataFrame({0: lig}, index=pairs)
        ad.uns["receptor"] = pd.DataFrame({0: rec}, index=pairs)
    compute_knn_graph(ad, compute_neighbors_on_key="spatial", n_neighbors=10)
    return ad


def _pair_z(ad, ligand, receptor):
    for i, gp in enumerate(ad.uns["gene_pairs"]):
        if tuple(np.ravel(gp)) == (ligand, receptor):
            return float(np.asarray(ad.uns["ccc_results"]["p"]["gp"]["Z"], float)[i])
    raise KeyError((ligand, receptor))


def _ccc(ad, model, **kw):
    compute_gene_pairs(ad, ct_specific=False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        compute_cell_communication(ad, model=model, test="parametric", device="cpu", **kw)
    return [w for w in rec if "library size" in str(w.message)]


# ---------------------------------------------------------------- CCC


def test_ccc_default_keeps_gene_pair_library_size(data):
    # Default unchanged (values as in the issue reproduction): the 2-pair database gives the
    # null pair a large danb Z, the 50-pair database does not. A warning points to the key.
    X, xy = data
    small, large = _adata(X, xy, n_pairs=2), _adata(X, xy, n_pairs=50)
    warned = _ccc(small, "danb")
    _ccc(large, "danb")
    assert len(warned) == 1
    assert "umi_counts_obs_key='total_counts'" in str(warned[0].message)
    assert "umi_counts_obs_key" not in small.uns
    assert _pair_z(small, "gene2", "gene3") > 5
    assert abs(_pair_z(large, "gene2", "gene3")) < 3


@pytest.mark.parametrize("model", ["normal", "danb", "bernoulli"])
def test_ccc_obs_key_makes_z_independent_of_database(data, model):
    X, xy = data
    small, large = _adata(X, xy, n_pairs=2), _adata(X, xy, n_pairs=50)
    assert _ccc(small, model, umi_counts_obs_key="total_counts") == []
    assert _ccc(large, model, umi_counts_obs_key="total_counts") == []
    assert small.uns["umi_counts_obs_key"] == "total_counts"
    for pair in [("gene0", "gene1"), ("gene2", "gene3")]:
        np.testing.assert_allclose(
            _pair_z(small, *pair), _pair_z(large, *pair), rtol=1e-6, atol=1e-8
        )


def test_ccc_obs_key_planted_pair_found_and_null_pair_not_inflated(data):
    # Default with the 2-pair database: normal gives the planted pair Z=-1.16, danb gives the
    # null pair Z=9.93.
    X, xy = data
    for model in ["normal", "danb"]:
        ad = _adata(X, xy, n_pairs=2)
        _ccc(ad, model, umi_counts_obs_key="total_counts")
        assert _pair_z(ad, "gene0", "gene1") > 5
        assert abs(_pair_z(ad, "gene2", "gene3")) < 3


def test_ccc_obs_key_on_gene_subset_and_missing_key(data):
    X, xy = data
    ad = _adata(X, xy, n_pairs=2)
    _ccc(ad, "danb", umi_counts_obs_key="total_counts")
    z_key = _pair_z(ad, "gene2", "gene3")

    # a gene-subset adata with the full library size in obs reproduces the full-adata result
    sub = _adata(X, xy, n_pairs=2)[:, :4].copy()
    compute_knn_graph(sub, compute_neighbors_on_key="spatial", n_neighbors=10)
    _ccc(sub, "danb", umi_counts_obs_key="total_counts")
    np.testing.assert_allclose(z_key, _pair_z(sub, "gene2", "gene3"), rtol=1e-6)

    # a later call without the key goes back to the default (stale key removed)
    _ccc(ad, "danb")
    assert "umi_counts_obs_key" not in ad.uns

    with pytest.raises(KeyError):
        compute_cell_communication(
            _adata(X, xy, n_pairs=2), model="danb", test="parametric", umi_counts_obs_key="missing"
        )


def test_ccc_no_warning_for_model_none_or_np_only(data):
    X, xy = data
    assert _ccc(_adata(X, xy, n_pairs=2), "none") == []
    ad = _adata(X, xy, n_pairs=2)
    compute_gene_pairs(ad, ct_specific=False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        compute_cell_communication(ad, model="danb", test="non-parametric", M=20, device="cpu")
    assert not [w for w in rec if "library size" in str(w.message)]


# ---------------------------------------------------------------- Hotspot


def _hotspot(ad, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        compute_local_autocorrelation(ad, layer_key="counts", model="danb", device="cpu", **kw)
    return [w for w in rec if "library size" in str(w.message)]


def test_hotspot_default_restricted_sum_with_warning(data):
    X, xy = data
    full = _adata(X, xy)
    assert _hotspot(full) == []  # all genes: the sum is the full library size, no warning
    np.testing.assert_allclose(full.uns["umi_counts"], X.sum(axis=1))

    sub = _adata(X, xy)
    assert len(_hotspot(sub, genes=GENES[:4])) == 1
    np.testing.assert_allclose(sub.uns["umi_counts"], X[:, :4].sum(axis=1))  # unchanged default


def test_hotspot_obs_key_matches_all_gene_run(data):
    X, xy = data
    full = _adata(X, xy)
    _hotspot(full)
    sub = _adata(X, xy)
    assert _hotspot(sub, genes=GENES[:4], umi_counts_obs_key="total_counts") == []
    np.testing.assert_allclose(sub.uns["umi_counts"], X.sum(axis=1))
    a = full.uns["gene_autocorrelation_results"].loc[GENES[:4], ["C", "Z"]]
    b = sub.uns["gene_autocorrelation_results"].loc[GENES[:4], ["C", "Z"]]
    np.testing.assert_allclose(a.values, b.values, rtol=1e-6)
    # the null genes are not called spatially autocorrelated (Z 15.9 / 10.0 with the default)
    assert (b.loc[["gene2", "gene3"], "Z"].abs() < 4).all()

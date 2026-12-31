"""Tests for module-level utility functions in _scviva.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scviva.model._scviva import get_niche_indexes


def _make_adata(n_cells=20, n_genes=10, seed=0):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 10, size=(n_cells, 2))
    obs = pd.DataFrame(
        {"sample": ["s1"] * 10 + ["s2"] * 10},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    adata = AnnData(
        X=rng.poisson(5, size=(n_cells, n_genes)).astype(float),
        obs=obs,
    )
    adata.obsm["spatial"] = coords
    return adata


def test_get_niche_indexes_shapes():
    """Index and distance arrays must match (n_cells, k_nn)."""
    adata = _make_adata()
    k_nn = 5
    get_niche_indexes(
        adata,
        sample_key="sample",
        niche_indexes_key="niche_idx",
        cell_coordinates_key="spatial",
        k_nn=k_nn,
        niche_distances_key="niche_dist",
    )
    assert adata.obsm["niche_idx"].shape == (20, k_nn)
    assert adata.obsm["niche_dist"].shape == (20, k_nn)


def test_get_niche_indexes_no_self_loops():
    """No cell should appear as its own neighbor."""
    adata = _make_adata()
    get_niche_indexes(
        adata,
        sample_key="sample",
        niche_indexes_key="niche_idx",
        cell_coordinates_key="spatial",
        k_nn=4,
        niche_distances_key="niche_dist",
    )
    idx = adata.obsm["niche_idx"]
    for i, row in enumerate(idx):
        assert i not in row, f"cell {i} listed as its own neighbor"


def test_get_niche_indexes_neighbors_within_sample():
    """All returned neighbor indices must belong to the same sample."""
    adata = _make_adata()
    get_niche_indexes(
        adata,
        sample_key="sample",
        niche_indexes_key="niche_idx",
        cell_coordinates_key="spatial",
        k_nn=4,
        niche_distances_key="niche_dist",
    )
    idx = adata.obsm["niche_idx"].astype(int)
    samples = adata.obs["sample"].values
    for i in range(len(adata)):
        for neighbor in idx[i]:
            assert samples[neighbor] == samples[i], (
                f"cell {i} (sample {samples[i]}) has cross-sample neighbor "
                f"{neighbor} (sample {samples[neighbor]})"
            )


def test_get_niche_indexes_int_dtype():
    """Index array must be integer-typed."""
    adata = _make_adata()
    get_niche_indexes(
        adata,
        sample_key="sample",
        niche_indexes_key="niche_idx",
        cell_coordinates_key="spatial",
        k_nn=3,
        niche_distances_key="niche_dist",
    )
    assert np.issubdtype(adata.obsm["niche_idx"].dtype, np.integer)


def test_get_niche_indexes_distances_nonnegative():
    """All distances must be >= 0."""
    adata = _make_adata()
    get_niche_indexes(
        adata,
        sample_key="sample",
        niche_indexes_key="niche_idx",
        cell_coordinates_key="spatial",
        k_nn=3,
        niche_distances_key="niche_dist",
    )
    assert (adata.obsm["niche_dist"] >= 0).all()


def _naive_niche_features(adata, labels_key, k_nn, log1p):
    """Per-cell loop reference for the vectorized scVIVA preprocessing."""
    from sklearn.neighbors import NearestNeighbors

    n = adata.n_obs
    samples = adata.obs["sample"].to_numpy()
    coords = adata.obsm["spatial"]
    idx = np.zeros((n, k_nn), dtype=int)
    for s in np.unique(samples):
        glob = np.where(samples == s)[0]
        _, ind = NearestNeighbors(n_neighbors=k_nn + 1).fit(coords[glob]).kneighbors(coords[glob])
        idx[glob] = glob[ind[:, 1:]]

    cell_types = adata.obs[labels_key].unique().tolist()
    codes = np.array([cell_types.index(c) for c in adata.obs[labels_key]])
    latent = np.log1p(adata.obsm["X_scVI"]) if log1p else adata.obsm["X_scVI"]
    composition = np.zeros((n, len(cell_types)))
    activation = np.zeros((n, len(cell_types), latent.shape[1]))
    for i in range(n):
        for t in range(len(cell_types)):
            members = idx[i][codes[idx[i]] == t]
            composition[i, t] = len(members) / k_nn
            if len(members):
                activation[i, t] = latent[members].mean(0)
    return idx, composition, activation


@pytest.mark.parametrize("log1p", [False, True])
def test_preprocessing_anndata_matches_per_cell_reference(log1p):
    """The vectorized niche indexes, composition and activation match a per-cell loop."""
    import anndata as ad

    from scviva.model._scviva import SCVIVA

    rng = np.random.default_rng(0)
    n, k_nn = 300, 8
    adata = ad.AnnData(np.zeros((n, 1), dtype=np.float32))
    adata.obsm["spatial"] = rng.random((n, 2))
    # many cell types, so most are absent from a given neighborhood
    adata.obs["cell_type"] = pd.Categorical(rng.choice([f"ct{i}" for i in range(12)], n))
    adata.obs["sample"] = rng.choice(["a", "b", "c"], n)
    adata.obsm["X_scVI"] = np.abs(rng.normal(size=(n, 6))).astype(np.float32)

    SCVIVA.preprocessing_anndata(
        adata, k_nn=k_nn, sample_key="sample", labels_key="cell_type", log1p=log1p
    )
    idx, composition, activation = _naive_niche_features(adata, "cell_type", k_nn, log1p)

    np.testing.assert_array_equal(adata.obsm["niche_indexes"], idx)
    assert adata.obsm["niche_indexes"].dtype.kind == "i"
    np.testing.assert_allclose(adata.obsm["niche_composition"].to_numpy(), composition)
    columns = adata.obsm["niche_composition"].columns
    assert list(columns) == adata.obs["cell_type"].unique().tolist()
    np.testing.assert_allclose(adata.obsm["niche_activation"], activation, rtol=1e-5, atol=1e-6)


def test_niche_de_scale_sampler_cache():
    """Each population is sampled once; different cells or arguments are sampled again."""
    from scviva.model.utils._scviva_de._niche_de_core import _cached_scale_sampler

    calls = []

    def sampler(selection, **kwargs):
        calls.append(1)
        return {"scale": np.asarray(selection).sum() + len(calls)}

    cache = {}
    cached = _cached_scale_sampler(sampler, cache)
    sel = np.array([True, False, True])
    first = cached(selection=sel, batchid=None, n_samples_overall=10)
    assert cached(selection=sel.copy(), batchid=None, n_samples_overall=10) is first
    assert len(calls) == 1
    cached(selection=~sel, batchid=None, n_samples_overall=10)
    cached(selection=sel, batchid=None, n_samples_overall=20)
    cached(selection=np.flatnonzero(sel), batchid=None, n_samples_overall=10)  # indices != mask
    assert len(calls) == 4
    cache.clear()
    cached(selection=sel, batchid=None, n_samples_overall=10)
    assert len(calls) == 5


def test_get_niche_indexes_without_sample_key():
    """Without a sample key, all cells are one sample."""
    adata = _make_adata()
    get_niche_indexes(
        adata,
        sample_key=None,
        niche_indexes_key="niche_idx",
        cell_coordinates_key="spatial",
        k_nn=12,  # more than the 10 cells of a sample
        niche_distances_key="niche_dist",
    )
    assert adata.obsm["niche_idx"].shape == (20, 12)


def test_get_niche_indexes_no_self_loops_with_duplicate_coordinates():
    adata = _make_adata()
    adata.obsm["spatial"][:4] = adata.obsm["spatial"][0]
    get_niche_indexes(
        adata,
        sample_key="sample",
        niche_indexes_key="niche_idx",
        cell_coordinates_key="spatial",
        k_nn=5,
        niche_distances_key="niche_dist",
    )
    assert (adata.obsm["niche_idx"] != np.arange(20)[:, None]).all()

"""Neighbour-search methods for spatial coordinates and latent embeddings."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

from scviva.tools.harreman.tools import knn


def _adata(n=600, d=2, n_samples=1, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    obs = pd.DataFrame(
        {"sample": np.repeat([f"s{i}" for i in range(n_samples)], n // n_samples)},
        index=[f"c{i}" for i in range(n)],
    )
    return ad.AnnData(X=sp.csr_matrix((n, 2)), obs=obs, obsm={"emb": x})


def _neighbour_sets(w):
    w = sp.csr_matrix(w)
    return [set(w.indices[w.indptr[i] : w.indptr[i + 1]]) for i in range(w.shape[0])]


def _off_diagonal(d):
    d = sp.coo_matrix(d)
    return d.data[d.row != d.col]


def test_auto_2d_is_the_ball_tree_graph():
    a = _adata(d=2)
    knn.compute_knn_graph(a, compute_neighbors_on_key="emb", n_neighbors=8, use_gpu=False)
    ref = NearestNeighbors(n_neighbors=9, algorithm="ball_tree").fit(a.obsm["emb"])
    ref = ref.kneighbors_graph(a.obsm["emb"], mode="distance")
    got = sp.csr_matrix(a.obsp["distances"])
    assert (got != ref).nnz == 0


def test_auto_latent_matches_exact_tree_neighbours():
    a, b = _adata(d=10), _adata(d=10)
    knn.compute_knn_graph(a, compute_neighbors_on_key="emb", n_neighbors=15, use_gpu=False)
    knn.compute_knn_graph(
        b, compute_neighbors_on_key="emb", n_neighbors=15, use_gpu=False, algorithm="ball_tree"
    )
    assert _neighbour_sets(a.obsp["weights"]) == _neighbour_sets(b.obsp["weights"])
    # Off-diagonal only: the stored self-distance is exactly 0 for the tree but can be a
    # rounding-level positive value for brute force (|x|^2 - 2 x.x + |x|^2, BLAS-dependent).
    np.testing.assert_allclose(
        np.sort(_off_diagonal(a.obsp["distances"])),
        np.sort(_off_diagonal(b.obsp["distances"])),
        rtol=1e-6,
    )


@pytest.mark.parametrize("n_samples", [1, 2])
def test_pynndescent_graph(n_samples):
    k = 15
    a = _adata(n=3000, d=10, n_samples=n_samples)
    kw = {"compute_neighbors_on_key": "emb", "n_neighbors": k, "use_gpu": False, "random_state": 0}
    if n_samples > 1:
        kw["sample_key"] = "sample"
    knn.compute_knn_graph(a, algorithm="pynndescent", **kw)
    w = sp.csr_matrix(a.obsp["weights"])
    assert np.all(np.diff(w.indptr) == k)
    assert np.all(w.diagonal() == 0)
    if n_samples > 1:
        rows, cols = w.nonzero()
        assert np.all(a.obs["sample"].to_numpy()[rows] == a.obs["sample"].to_numpy()[cols])
    exact = _adata(n=3000, d=10, n_samples=n_samples)
    knn.compute_knn_graph(exact, algorithm="brute", **kw)
    approx_sets, exact_sets = _neighbour_sets(w), _neighbour_sets(exact.obsp["weights"])
    recall = np.mean([len(x & y) / k for x, y in zip(approx_sets, exact_sets, strict=True)])
    assert recall > 0.95
    again = _adata(n=3000, d=10, n_samples=n_samples)
    knn.compute_knn_graph(again, algorithm="pynndescent", **kw)
    assert (sp.csr_matrix(again.obsp["weights"]) != w).nnz == 0


def test_invalid_algorithm_combinations():
    a = _adata()
    with pytest.raises(ValueError, match="algorithm must be one of"):
        knn.compute_knn_graph(
            a, compute_neighbors_on_key="emb", n_neighbors=5, use_gpu=False, algorithm="annoy"
        )
    with pytest.raises(ValueError, match="n_neighbors only"):
        knn.compute_knn_graph(
            a,
            compute_neighbors_on_key="emb",
            neighborhood_radius=1.0,
            use_gpu=False,
            algorithm="pynndescent",
        )

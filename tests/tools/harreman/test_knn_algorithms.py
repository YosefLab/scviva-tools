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
    ref.setdiag(0)  # the query's self entries are not stored in obsp["distances"]
    ref.eliminate_zeros()
    got = sp.csr_matrix(a.obsp["distances"])
    assert np.all(got.diagonal() == 0)
    assert np.all(np.diff(got.indptr) == 8)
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


# ~15 s, almost all numba JIT compilation of pynndescent (paid once per process, whatever the
# data size), hence optional; one parametrization with samples covers the per-sample path too.
@pytest.mark.optional
def test_pynndescent_graph():
    k, n_samples = 15, 2
    a = _adata(n=3000, d=10, n_samples=n_samples)
    kw = {"compute_neighbors_on_key": "emb", "n_neighbors": k, "use_gpu": False, "random_state": 0}
    kw["sample_key"] = "sample"
    knn.compute_knn_graph(a, algorithm="pynndescent", **kw)
    w = sp.csr_matrix(a.obsp["weights"])
    assert np.all(np.diff(w.indptr) == k)
    assert np.all(w.diagonal() == 0)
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


def test_use_gpu_true_requires_auto_algorithm():
    with pytest.raises(ValueError, match="use_gpu=True requires algorithm='auto'"):
        knn.compute_knn_graph(
            _adata(),
            compute_neighbors_on_key="emb",
            n_neighbors=5,
            use_gpu=True,
            algorithm="brute",
        )


def _record_gpu(monkeypatch, result):
    """Replace _gpu_neighbors; ``result(coords, n_neighbors)`` gives its return value."""
    calls = []

    def fake(coords, n_neighbors=None, neighborhood_radius=None):
        calls.append(len(coords))
        return result(coords, n_neighbors)

    monkeypatch.setattr(knn, "_gpu_neighbors", fake)
    return calls


@pytest.mark.parametrize("sample_key", [None, "sample"])
def test_gpu_dispatch(monkeypatch, sample_key):
    k = 6
    kw = {"compute_neighbors_on_key": "emb", "n_neighbors": k, "sample_key": sample_key}
    cpu = _adata(n_samples=2)
    knn.compute_knn_graph(cpu, use_gpu=False, **kw)

    # GPU result (k + 1 candidates incl. self, as cuML returns) is trimmed like the CPU one
    def exact(coords, n):
        nn = NearestNeighbors(n_neighbors=n + 1).fit(coords)
        return nn.kneighbors_graph(coords, mode="distance")

    calls = _record_gpu(monkeypatch, lambda c, n: exact(c, n).tocsr())
    a = _adata(n_samples=2)
    knn.compute_knn_graph(a, use_gpu=None, **kw)
    assert calls
    assert (sp.csr_matrix(a.obsp["weights"]) != sp.csr_matrix(cpu.obsp["weights"])).nnz == 0

    # GPU unavailable: falls back to the CPU with use_gpu=None, raises with use_gpu=True
    calls = _record_gpu(monkeypatch, lambda c, n: None)
    a = _adata(n_samples=2)
    knn.compute_knn_graph(a, use_gpu=None, **kw)
    assert calls
    assert (sp.csr_matrix(a.obsp["weights"]) != sp.csr_matrix(cpu.obsp["weights"])).nnz == 0
    with pytest.raises(RuntimeError, match="GPU neighbor computation failed"):
        knn.compute_knn_graph(_adata(n_samples=2), use_gpu=True, **kw)

    # an explicit CPU algorithm never takes the GPU path, and is validated before any search
    calls = _record_gpu(monkeypatch, lambda c, n: pytest.fail("GPU path taken"))
    knn.compute_knn_graph(_adata(n_samples=2), use_gpu=None, algorithm="kd_tree", **kw)
    with pytest.raises(ValueError, match="algorithm must be one of"):
        knn.compute_knn_graph(_adata(n_samples=2), use_gpu=None, algorithm="annoy", **kw)
    assert not calls


@pytest.mark.parametrize("error", [MemoryError, ValueError, RuntimeError, ImportError])
def test_gpu_neighbors_returns_none_on_failure(monkeypatch, real_gpu_neighbors, error):
    import sys
    import types

    def fail(*args, **kwargs):
        raise error("simulated GPU failure")

    cupy = types.ModuleType("cupy")
    cupy.asarray = fail
    cuml = types.ModuleType("cuml")
    cuml_neighbors = types.ModuleType("cuml.neighbors")
    cuml_neighbors.NearestNeighbors = object
    for name, mod in (("cupy", cupy), ("cuml", cuml), ("cuml.neighbors", cuml_neighbors)):
        monkeypatch.setitem(sys.modules, name, mod)
    assert knn._gpu_neighbors(np.zeros((5, 2)), n_neighbors=2) is None


@pytest.mark.parametrize("algorithm", ["auto", "ball_tree", "kd_tree", "brute"])
@pytest.mark.parametrize("sample_key", [None, "sample"])
def test_radius_graph_with_each_algorithm(algorithm, sample_key):
    # sklearn.neighbors.radius_neighbors_graph takes no `algorithm`: an explicit one raised
    # a TypeError. Every method gives the exact radius graph, without self edges.
    from sklearn.neighbors import radius_neighbors_graph

    a = _adata(n_samples=2)
    knn.compute_neighbors(
        a,
        compute_neighbors_on_key="emb",
        neighborhood_radius=0.3,
        sample_key=sample_key,
        use_gpu=False,
        algorithm=algorithm,
    )
    got = sp.csr_matrix(a.obsp["distances"])
    if sample_key is None:
        ref = radius_neighbors_graph(a.obsm["emb"], 0.3, mode="distance", include_self=False)
    else:
        ref = sp.block_diag(
            [
                radius_neighbors_graph(a.obsm["emb"][m], 0.3, mode="distance", include_self=False)
                for m in (a.obs["sample"] == s for s in ["s0", "s1"])
            ]
        )
    ref = sp.csr_matrix(ref)
    assert got.nnz == ref.nnz > 0
    assert got.diagonal().sum() == 0
    np.testing.assert_allclose(got.toarray(), ref.toarray(), rtol=0, atol=1e-12)

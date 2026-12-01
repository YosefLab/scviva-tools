"""Cells at identical coordinates are neighbours (regression test; matches Hotspot).

Previously the pydata ``sparse.COO`` conversion in ``compute_weights`` and the ``lil_matrix``
assembly of per-sample graphs dropped explicit zero distances, so coincident cells got no edge.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scviva.tools.harreman.tools import knn


def _adata(n_per_sample=40, n_samples=1, seed=0):
    rng = np.random.default_rng(seed)
    xy, cond = [], []
    for s in range(n_samples):
        pts = rng.uniform(0, 100, size=(n_per_sample, 2))
        pts[1] = pts[0]  # duplicate pair
        pts[3] = pts[2]  # another duplicate pair
        xy.append(pts + 1000.0 * s)
        cond += [f"s{s}"] * n_per_sample
    xy = np.vstack(xy)
    obs = pd.DataFrame({"cond": cond}, index=[f"c{i}" for i in range(len(xy))])
    return ad.AnnData(X=sp.csr_matrix((len(xy), 2)), obs=obs, obsm={"spatial": xy})


def _pairs(n_per_sample, n_samples):
    return [
        (s * n_per_sample + a, s * n_per_sample + b)
        for s in range(n_samples)
        for a, b in ((0, 1), (2, 3))
    ]


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("sample_key", [None, "cond"])
def test_knn_duplicates_are_connected(weighted, sample_key):
    n_samples = 2 if sample_key else 1
    adata = _adata(n_samples=n_samples)
    k = 5
    knn.compute_knn_graph(
        adata,
        compute_neighbors_on_key="spatial",
        n_neighbors=k,
        weighted_graph=weighted,
        sample_key=sample_key,
        use_gpu=False,
    )
    w = sp.csr_matrix(adata.obsp["weights"])
    for a, b in _pairs(40, n_samples):
        assert w[a, b] > 0, (a, b)
        assert w[b, a] > 0, (b, a)
    assert np.all(w.diagonal() == 0)
    assert np.all(np.isfinite(w.data))
    # duplicate groups are smaller than k + 1, so every cell keeps exactly k neighbours
    assert np.all(np.diff(w.indptr) == k)
    if sample_key:
        rows, cols = w.nonzero()
        assert np.all((rows // 40) == (cols // 40)), "edges must stay within samples"


@pytest.mark.parametrize("sample_key", [None, "cond"])
def test_radius_duplicates_are_connected(sample_key):
    n_samples = 2 if sample_key else 1
    adata = _adata(n_samples=n_samples)
    knn.compute_knn_graph(
        adata,
        compute_neighbors_on_key="spatial",
        neighborhood_radius=15,
        weighted_graph=False,
        sample_key=sample_key,
        use_gpu=False,
    )
    w = sp.csr_matrix(adata.obsp["weights"])
    for a, b in _pairs(40, n_samples):
        assert w[a, b] == 1, (a, b)
        assert w[b, a] == 1, (b, a)
    assert np.all(w.diagonal() == 0)


def test_weighted_all_coincident_neighbours_are_finite():
    # a cell whose reference neighbours all sit at distance 0 must not produce NaN weights
    xy = np.zeros((6, 2))
    xy[5] = [50.0, 50.0]
    adata = ad.AnnData(X=sp.csr_matrix((6, 2)), obsm={"spatial": xy})
    knn.compute_knn_graph(
        adata,
        compute_neighbors_on_key="spatial",
        n_neighbors=3,
        weighted_graph=True,
        use_gpu=False,
    )
    w = sp.csr_matrix(adata.obsp["weights"])
    assert np.all(np.isfinite(w.data))
    assert w[0, 1] > 0


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("algorithm", ["auto", "brute", "kd_tree"])
@pytest.mark.parametrize("sample_key", [None, "cond"])
def test_knn_more_than_k_plus_one_coincident_cells(algorithm, sample_key, weighted):
    # 8 cells at one point and k = 3: an exact query's k + 1 zero-distance candidates need not
    # include the cell itself, which used to leave k + 1 neighbours on those rows
    k = 3
    xy = np.zeros((12, 2))
    xy[8:] = np.random.default_rng(0).uniform(10, 20, (4, 2))
    obs = pd.DataFrame({"cond": ["s0"] * 12}, index=[f"c{i}" for i in range(12)])
    adata = ad.AnnData(X=sp.csr_matrix((12, 2)), obs=obs, obsm={"spatial": xy})
    knn.compute_knn_graph(
        adata,
        compute_neighbors_on_key="spatial",
        n_neighbors=k,
        weighted_graph=weighted,
        sample_key=sample_key,
        algorithm=algorithm,
        use_gpu=False,
    )
    d = sp.csr_matrix(adata.obsp["distances"])
    w = sp.csr_matrix(adata.obsp["weights"])
    assert np.all(np.diff(d.indptr) == k)
    assert np.all(np.diff(w.indptr) == k)
    assert np.all(d.diagonal() == 0)
    assert np.all(w.diagonal() == 0)
    # the coincident cells' neighbours are other coincident cells, at distance 0
    for i in range(8):
        nbrs = d.indices[d.indptr[i] : d.indptr[i + 1]]
        assert np.all(nbrs < 8)
        assert np.all(d.data[d.indptr[i] : d.indptr[i + 1]] == 0)

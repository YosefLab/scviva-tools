import sys
import types

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import NearestNeighbors

from scviva.utils import spatial_knn


@pytest.fixture
def coords():
    """Coordinates with a pair and a stack (more cells than neighbors) of coinciding cells."""
    coords = np.random.default_rng(0).uniform(0, 100, (200, 2))
    coords[1] = coords[0]
    coords[10:25] = coords[10]
    return coords


@pytest.fixture
def fake_cuml(monkeypatch):
    """cuML and CuPy on top of scikit-learn and numpy."""
    cuml, neighbors, cupy = (types.ModuleType(n) for n in ("cuml", "cuml.neighbors", "cupy"))
    neighbors.NearestNeighbors = NearestNeighbors
    cuml.neighbors = neighbors
    cupy.asarray = cupy.asnumpy = np.asarray
    for module in (cuml, neighbors, cupy):
        monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize("backend", ["sklearn", "rapids"])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("with_samples", [False, True])
def test_spatial_knn_is_exact(coords, fake_cuml, backend, squared, with_samples):
    k = 8
    samples = np.tile(["a", "b"], 100) if with_samples else None
    idx, dist = spatial_knn(coords, k, samples, squared=squared, backend=backend)

    assert idx.shape == dist.shape == (200, k)
    assert idx.dtype == np.int64
    assert (idx != np.arange(200)[:, None]).all()
    assert all(len(set(row)) == k for row in idx)
    assert (np.diff(dist, axis=1) >= 0).all()
    groups = [np.arange(200)] if samples is None else [samples == s for s in ("a", "b")]
    for cells in groups:
        # Without a query, scikit-learn excludes the cell itself.
        expected, _ = NearestNeighbors(n_neighbors=k).fit(coords[cells]).kneighbors()
        np.testing.assert_allclose(
            dist[cells], expected**2 if squared else expected, rtol=1e-4, atol=1e-4
        )
    true = np.linalg.norm(coords[idx] - coords[:, None], axis=-1)
    np.testing.assert_allclose(dist, true**2 if squared else true, rtol=1e-4, atol=1e-4)
    if with_samples:
        assert (samples[idx] == samples[:, None]).all()


def test_spatial_knn_invalid_input(coords):
    with pytest.raises(ValueError, match="backend"):
        spatial_knn(coords, 5, backend="unknown")
    with pytest.raises(ValueError, match="among the 5 cells in sample 'small'"):
        spatial_knn(coords, 5, ["small"] * 5 + ["large"] * 195)
    with pytest.raises(ValueError, match="1 cells have no sample"):
        spatial_knn(coords, 5, pd.Categorical([None] + ["a"] * 199))
    with pytest.raises(ValueError, match="3 samples for 200 cells"):
        spatial_knn(coords, 5, ["a"] * 3)

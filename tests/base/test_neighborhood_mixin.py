# tests/base/test_neighborhood_mixin.py
import numpy as np
import pytest
from anndata import AnnData

from scviva.model.base import SpatialNeighborhoodMixin
from scviva.utils import spatial_knn


@pytest.fixture
def adata():
    rng = np.random.default_rng(0)
    adata = AnnData(rng.random((100, 5)))
    adata.obsm["spatial"] = rng.random((100, 2))
    adata.obs["slide"] = np.tile(["a", "b"], 50)
    return adata


@pytest.mark.parametrize("sample_key", [None, "slide"])
@pytest.mark.parametrize("squared", [False, True])
def test_compute_neighbors_uses_declared_format(adata, sample_key, squared):
    class _Model(SpatialNeighborhoodMixin):
        _neighbor_keys = ("idx", "dist")
        _squared_neighbor_distances = squared

    _Model.compute_neighbors(adata, n_neighs=4, sample_key=sample_key)
    samples = None if sample_key is None else adata.obs[sample_key]
    idx, dist = spatial_knn(adata.obsm["spatial"], 4, samples, squared=squared)
    np.testing.assert_array_equal(adata.obsm["idx"], idx)
    np.testing.assert_array_equal(adata.obsm["dist"], dist)


def test_compute_neighbors_deprecated_arguments(adata):
    with pytest.warns(FutureWarning, match="squidpy"):
        SpatialNeighborhoodMixin.compute_neighbors(adata, backend="squidpy")
    assert adata.obsm["index_neighbor"].shape == (100, 6)
    with pytest.warns(FutureWarning, match="coord_type"):
        SpatialNeighborhoodMixin.compute_neighbors(adata, coord_type="generic")


def test_compute_neighbors_invalid_backend(adata):
    with pytest.raises(ValueError, match="backend"):
        SpatialNeighborhoodMixin.compute_neighbors(adata, backend="unknown")

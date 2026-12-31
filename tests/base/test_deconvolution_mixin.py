import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scviva.model.base._deconvolution_mixin import SpatialDeconvolutionMixin


class _MockDeconvModel(SpatialDeconvolutionMixin):
    """Mock model that returns fake proportions (shape: n_spots x n_cell_types)."""

    cell_type_mapping = np.array(["CellA", "CellB", "CellC"])

    def __init__(self):
        self.adata = AnnData(X=np.random.rand(20, 10))
        self.adata.obs_names = [f"spot{i}" for i in range(20)]

    def get_proportions(self):
        return np.random.dirichlet(np.ones(3), size=self.adata.n_obs)


def test_get_proportions_df():
    model = _MockDeconvModel()
    for adata in (None, model.adata, model.adata.copy()):
        df = model.get_proportions_df(adata)
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (20, 3)
        assert list(df.columns) == ["CellA", "CellB", "CellC"]
        assert df.index.equals(model.adata.obs_names)
        np.testing.assert_allclose(df.sum(axis=1).values, 1.0, atol=1e-5)


def test_proportions_of_other_spots():
    """The proportions of the training spots must not be returned for other spots."""
    model = _MockDeconvModel()
    other = model.adata.copy()
    other.obs_names = [f"new{i}" for i in range(20)]
    for adata in (other, model.adata[::-1].copy(), model.adata[:10].copy()):
        with pytest.raises(ValueError, match="spots it was trained on"):
            model.get_proportions_df(adata)
        with pytest.raises(ValueError, match="spots it was trained on"):
            model.plot_cell_type_map(adata, cell_type="CellA")

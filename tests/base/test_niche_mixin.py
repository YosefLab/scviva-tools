"""Tests of the parts of SpatialNicheMixin that do not run NOLAN."""

import numpy as np
import pytest
from anndata import AnnData

from scviva.external import SpatialStereoscope
from scviva.model import SCVIVA, DestVI, ResolVI
from scviva.model.base import SpatialDeconvolutionMixin, SpatialNicheMixin


class _DeconvolutionModel(SpatialDeconvolutionMixin, SpatialNicheMixin):
    cell_type_mapping = ["A", "B"]

    def __init__(self, adata):
        self.adata = adata

    def get_proportions(self):
        return np.full((self.adata.n_obs, 2), 0.5)


def test_deconvolution_models_use_proportions():
    model = _DeconvolutionModel(AnnData(np.zeros((10, 3))))
    for adata in (None, model.adata):
        np.testing.assert_array_equal(
            model._get_niche_representation(adata), model.get_proportions()
        )
    with pytest.raises(NotImplementedError, match="trained on"):
        model._get_niche_representation(model.adata.copy())


@pytest.mark.parametrize("model_cls", [ResolVI, SCVIVA, DestVI, SpatialStereoscope])
def test_representation_of_the_models(model_cls):
    """The proportions take precedence over the latent space in deconvolution models."""
    owner = (
        SpatialDeconvolutionMixin
        if issubclass(model_cls, SpatialDeconvolutionMixin)
        else SpatialNicheMixin
    )
    assert issubclass(model_cls, SpatialNicheMixin)
    assert model_cls._get_niche_representation is owner._get_niche_representation

"""Tests of SpatialNicheMixin with NOLAN."""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scvi.data import synthetic_iid
from scvi.model import CondSCVI

from scviva.external import RNAStereoscope, SpatialStereoscope
from scviva.model import SCVIVA, DestVI, ResolVI
from scviva.model.base import SpatialDeconvolutionMixin, SpatialNicheMixin
from scviva.tools.nolan import find_niches, predict_niches

FAST = {"n_starts": 2, "max_iter": 50, "device": "cpu"}


def _make_adata(seed=0):
    """Two overlapping slides, whose left and right halves have different expression."""
    rng = np.random.default_rng(seed)
    adata = AnnData(np.zeros((300, 3)))
    adata.obsm["spatial"] = rng.random((300, 2)) * 100
    right = adata.obsm["spatial"][:, 0] > 50
    adata.obsm["latent"] = rng.normal(size=(300, 4)) + 3 * right[:, None]
    adata.obs["slide"] = pd.Categorical(np.tile(["a", "b"], 150))
    adata.obs["side"] = pd.Categorical(np.where(right, "right", "left"))
    return adata


class _LatentModel(SpatialNicheMixin):
    summary_stats = {"n_batch": 1}

    def __init__(self, adata):
        self.adata = adata

    def get_latent_representation(self, adata=None):
        return (self.adata if adata is None else adata).obsm["latent"]


class _DeconvolutionModel(SpatialDeconvolutionMixin, SpatialNicheMixin):
    summary_stats = {"n_batch": 1}
    cell_type_mapping = ["A", "B", "C", "D"]

    def __init__(self, adata):
        self.adata = adata

    def get_proportions(self):
        values = np.exp(self.adata.obsm["latent"])
        return values / values.sum(axis=1, keepdims=True)


def test_niches_match_nolan_on_the_latent_space():
    adata, new, expected, expected_new = (_make_adata(seed) for seed in (0, 1, 0, 1))
    keys = {"sample_key": "slide", "key_added": "niche"}
    model = _LatentModel(adata)
    nolan_model = model.find_niches(2, **keys, **FAST)
    model.predict_niches(new, nolan_model, key_added="niche")

    reference = find_niches(expected, 2, use_rep="latent", **keys, **FAST)
    predict_niches(expected_new, reference, key_added="niche")
    pd.testing.assert_series_equal(adata.obs["niche"], expected.obs["niche"])
    pd.testing.assert_series_equal(new.obs["niche"], expected_new.obs["niche"])
    np.testing.assert_array_equal(adata.obsm["niche_rep"], adata.obsm["latent"])
    assert adata.uns["niche"]["sample_key"] == "slide"


def test_deconvolution_models_use_proportions():
    adata = _make_adata()
    model = _DeconvolutionModel(adata)
    nolan_model = model.find_niches(2, sample_key="slide", **FAST)
    np.testing.assert_allclose(adata.obsm["nolan_niche_rep"], model.get_proportions())
    with pytest.raises(NotImplementedError, match="trained on"):
        model.predict_niches(_make_adata(1), nolan_model)


@pytest.mark.parametrize("stats", [{"n_batch": 2}, {"n_batch": 1, "n_sample": 2}])
def test_find_niches_warns_without_sample_key(stats):
    model = _LatentModel(_make_adata())
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*sample_key.*")
        model.find_niches(2, **FAST)
    model.summary_stats = stats
    with pytest.warns(UserWarning, match="`sample_key` is not given"):
        model.find_niches(2, **FAST)


def test_plot_niche_composition():
    plt = pytest.importorskip("matplotlib.pyplot")
    model = _LatentModel(_make_adata())
    model.find_niches(2, sample_key="slide", **FAST)
    ax = model.plot_niche_composition("side", kind="bar")
    assert {text.get_text() for text in ax.get_legend().get_texts()} == {"left", "right"}
    plt.close("all")


def _make_counts(n_labels=3):
    adata = synthetic_iid(batch_size=60, n_genes=50, n_labels=n_labels, sparse_format=None)
    adata.layers["counts"] = adata.X.copy()
    rng = np.random.default_rng(0)
    for key in ("spatial", "X_spatial"):
        adata.obsm[key] = rng.random((adata.n_obs, 2))
    adata.obsm["X_scVI"] = rng.normal(size=(adata.n_obs, 10))
    return adata


def test_resolvi_find_and_predict_niches():
    adata = _make_counts()
    ResolVI.setup_anndata(adata, layer="counts", batch_key="batch")
    model = ResolVI(adata)
    model.train(max_epochs=1)
    nolan_model = model.find_niches(3, sample_key="batch", **FAST)
    assert adata.obsm["nolan_niche_rep"].shape == (adata.n_obs, model.module.n_latent)

    # resolVI only has a representation of new cells after mapping them into the model
    new = _make_counts()
    new.obs_names = "new_" + new.obs_names
    ResolVI.prepare_query_anndata(new, model)
    ResolVI.setup_anndata(new, layer="counts", batch_key="batch")
    query_model = ResolVI.load_query_data(new, model)
    query_model.train(max_epochs=1)
    query_model.predict_niches(new, nolan_model)
    assert new.obs["nolan_niche"].cat.categories.equals(adata.obs["nolan_niche"].cat.categories)


def test_scviva_find_and_predict_niches():
    adata = _make_counts()
    keys = {"sample_key": "batch", "labels_key": "labels"}
    SCVIVA.preprocessing_anndata(adata, k_nn=5, **keys)
    SCVIVA.setup_anndata(adata, layer="counts", batch_key="batch", **keys)
    model = SCVIVA(adata)
    model.train(max_epochs=1)
    nolan_model = model.find_niches(3, sample_key="batch", **FAST)
    niches = adata.obs["nolan_niche"].copy()
    model.predict_niches(adata, nolan_model)
    assert (adata.obs["nolan_niche"] == niches).mean() > 0.95


@pytest.mark.parametrize(
    ("reference_cls", "model_cls"), [(CondSCVI, DestVI), (RNAStereoscope, SpatialStereoscope)]
)
def test_deconvolution_find_niches(reference_cls, model_cls):
    # NOLAN needs at least 4 dimensions, here cell types
    sc_adata, st_adata = _make_counts(n_labels=4), _make_counts(n_labels=4)
    reference_cls.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    reference = reference_cls(sc_adata)
    reference.train(max_epochs=1)
    model_cls.setup_anndata(st_adata, layer="counts")
    model = model_cls.from_rna_model(st_adata, reference)
    model.train(max_epochs=1)
    model.find_niches(3, sample_key="batch", **FAST)
    np.testing.assert_allclose(st_adata.obsm["nolan_niche_rep"], model.get_proportions())

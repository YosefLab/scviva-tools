"""Tests for DestVI model."""

import sys
import types

import numpy as np
import pytest
import torch
from scvi.data import synthetic_iid
from scvi.model import CondSCVI

from scviva.model._destvi import DestVI


@pytest.fixture(scope="session")
def destvi_data():
    sc_adata = synthetic_iid(n_labels=4, n_genes=50)
    sc_adata.layers["counts"] = sc_adata.X.copy()
    st_adata = synthetic_iid(n_labels=4, n_genes=50, n_batches=1)
    st_adata.layers["counts"] = st_adata.X.copy()
    st_adata.obsm["spatial"] = np.random.rand(st_adata.n_obs, 2)
    return sc_adata, st_adata


def test_destvi_from_rna_model_train(destvi_data):
    sc_adata, st_adata = destvi_data
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=1)
    DestVI.setup_anndata(st_adata, layer="counts")
    st_model = DestVI.from_rna_model(st_adata, sc_model)
    st_model.train(max_epochs=1)
    assert st_model.is_trained


def test_destvi_get_proportions_df(destvi_data):
    sc_adata, st_adata = destvi_data
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=1)
    DestVI.setup_anndata(st_adata, layer="counts")
    st_model = DestVI.from_rna_model(st_adata, sc_model)
    st_model.train(max_epochs=1)
    df = st_model.get_proportions_df(st_adata)
    assert df.shape[1] == 4  # n_labels
    np.testing.assert_allclose(df.sum(axis=1).values, 1.0, atol=1e-4)


def test_destvi_get_latent_dist_rapids_preserves_tuple(destvi_data, monkeypatch):
    sc_adata, st_adata = destvi_data
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=1)
    DestVI.setup_anndata(st_adata, layer="counts")
    st_model = DestVI.from_rna_model(st_adata, sc_model, n_latent_amortization=10)
    st_model.train(max_epochs=1)

    monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace(asarray=np.asarray))

    latent = st_model.get_latent_representation(return_dist=True, backend="rapids")

    assert isinstance(latent, tuple)
    assert len(latent) == 2
    assert latent[0].shape[0] == st_adata.n_obs
    assert latent[1].shape == latent[0].shape


def test_condscvi_not_re_exported():
    """CondSCVI must NOT be exported from scviva — users import from scvi.model directly."""
    import scviva

    with pytest.raises(AttributeError):
        _ = scviva.CondSCVI


def test_destvi_validation():
    # DestVI must be trainable with a validation set: `early_stopping`,
    # `check_val_every_n_epoch` and `train_size < 1.0` previously crashed in the loss because the
    # augmentation branch was not gated on `self.training` (validation produces no augmentation
    # tensors). See `MRDeconv.loss`.
    n_latent = 2
    n_labels = 5
    dataset = synthetic_iid(n_labels=n_labels)
    CondSCVI.setup_anndata(dataset, labels_key="labels", batch_key="batch")
    sc_model = CondSCVI(dataset, n_latent=n_latent, n_layers=2, prior="mog", num_classes_mog=10)
    sc_model.train(1, train_size=0.9)

    DestVI.setup_anndata(dataset, layer=None)

    # train_size < 1.0 with validation evaluated every epoch
    model = DestVI.from_rna_model(dataset, sc_model, amortization="both")
    model.train(max_epochs=2, train_size=0.9, check_val_every_n_epoch=1)
    assert "validation_loss" in model.history
    assert not np.isnan(model.history["validation_loss"].values[0][0])

    # early stopping (requires a working validation pass)
    model = DestVI.from_rna_model(dataset, sc_model, amortization="both")
    model.train(max_epochs=2, train_size=0.9, early_stopping=True)
    assert "validation_loss" in model.history

    # Non-amortized spot parameters (here `V`, since amortization="latent") are only trained on the
    # training spots, so a validation set would be evaluated on randomly-initialized parameters.
    # Reject it. ("proportion"/"none" are not exercised here because mog priors require amortized
    # latents, but they hit the same `amortization != 'both'` guard.)
    model = DestVI.from_rna_model(dataset, sc_model, amortization="latent")
    with pytest.raises(ValueError, match="amortization='both'"):
        model.train(max_epochs=2, train_size=0.9)
    with pytest.raises(ValueError, match="amortization='both'"):
        model.train(max_epochs=2, early_stopping=True)
    # train_size=1.0 (all spots trained) must still work
    model.train(max_epochs=1)


@pytest.mark.parametrize("prior", [None, "normal"])
def test_destvi_vamp_prior_from_normal_condscvi(prior):
    # CondSCVI with its default prior: the VampPrior comes from get_vamp_prior (numpy arrays)
    n_labels = 3
    dataset = synthetic_iid(n_labels=n_labels)
    CondSCVI.setup_anndata(dataset, labels_key="labels")
    kwargs = {} if prior is None else {"prior": prior}
    sc_model = CondSCVI(dataset, n_latent=2, **kwargs)
    sc_model.train(1, train_size=1)

    DestVI.setup_anndata(dataset, layer=None)
    spatial_model = DestVI.from_rna_model(dataset, sc_model)
    spatial_model.train(max_epochs=1)
    assert not np.isnan(spatial_model.history["elbo_train"].values[0][0])
    assert spatial_model.get_proportions().shape == (dataset.n_obs, n_labels)


def test_destvi_qz_prior_follows_module():
    # the VampPrior is rebuilt from the buffers, so .to() moves it with the module
    dataset = synthetic_iid(n_labels=3)
    CondSCVI.setup_anndata(dataset, labels_key="labels")
    sc_model = CondSCVI(dataset, n_latent=2, prior="normal")
    sc_model.train(1, train_size=1)
    DestVI.setup_anndata(dataset, layer=None)
    module = DestVI.from_rna_model(dataset, sc_model).module
    assert module.qz_prior.mean.dtype == module.mean_vprior.dtype == torch.float32
    module.double()
    assert module.qz_prior.mean.dtype == torch.float64
    assert module.qz_prior.sample([2]).dtype == torch.float64


def test_destvi_from_rna_model_gene_subset(destvi_data):
    """A reordered subset of the reference genes uses the matched, renormalized decoder."""
    sc_adata, st_adata = destvi_data
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=1)

    genes = sc_adata.var_names[::-1][:30]
    st_subset = st_adata[:, genes].copy()
    DestVI.setup_anndata(st_subset, layer="counts")
    st_model = DestVI.from_rna_model(st_subset, sc_model)
    positions = sc_adata.var_names.get_indexer(genes)
    reference = {k: v.cpu() for k, v in sc_model.module.state_dict().items()}
    module = st_model.module
    assert module.n_genes == 30
    assert torch.equal(module.px_decoder.weight.cpu(), reference["px_decoder.weight"][positions])
    assert torch.equal(module.px_decoder.bias.cpu(), reference["px_decoder.bias"][positions])
    assert torch.equal(module.px_r.detach().cpu(), reference["px_r"][positions])
    assert torch.equal(module.per_ct_bias.cpu(), reference["per_ct_bias"][:, positions])
    # the registry of the reference model is not modified
    assert sc_model.registry["field_registries"]["X"]["state_registry"]["n_vars"] == 50

    st_model.train(max_epochs=1)
    assert st_model.get_proportions().shape == (st_subset.n_obs, 4)
    # expression profiles are normalized over the genes of the spatial data
    scale = st_model.get_scale_for_ct("label_0")
    assert list(scale.columns) == list(genes)
    assert np.allclose(scale.sum(1), 1, atol=1e-4)


def test_destvi_from_rna_model_unknown_genes(destvi_data):
    """Spatial genes absent from the reference raise a clear error."""
    sc_adata, st_adata = destvi_data
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=1)

    st_unknown = st_adata.copy()
    st_unknown.var_names = [f"unknown_{i}" for i in range(st_unknown.n_vars)]
    DestVI.setup_anndata(st_unknown, layer="counts")
    with pytest.raises(ValueError, match="absent from the reference model"):
        DestVI.from_rna_model(st_unknown, sc_model)


def test_destvi_amortization_schemes():
    n_latent = 2
    n_labels = 5
    dataset = synthetic_iid(n_labels=n_labels)
    dataset.obs["overclustering_vamp"] = list(range(dataset.n_obs))
    CondSCVI.setup_anndata(dataset, labels_key="labels", batch_key="batch")
    sc_model = CondSCVI(dataset, n_latent=n_latent, n_layers=2, prior="mog", num_classes_mog=10)
    sc_model.train(1, train_size=1)

    DestVI.setup_anndata(dataset, layer=None)
    # Clustering outside of get_vamp_prior
    _ = DestVI.from_rna_model(dataset, sc_model, vamp_prior_p=dataset.n_obs)
    del dataset.obs["overclustering_vamp"]

    for amor_scheme in ["both", "latent"]:
        DestVI.setup_anndata(dataset, layer=None)
        spatial_model = DestVI.from_rna_model(dataset, sc_model, amortization=amor_scheme)
        spatial_model.view_anndata_setup()
        spatial_model.train(max_epochs=1)
        assert not np.isnan(spatial_model.history["elbo_train"].values[0][0])

        assert spatial_model.get_proportions().shape == (dataset.n_obs, n_labels)
        assert spatial_model.get_gamma(return_numpy=True).shape == (
            dataset.n_obs,
            n_latent,
            n_labels,
        )
        assert spatial_model.get_scale_for_ct("label_0", np.arange(50)).shape == (
            50,
            dataset.n_vars,
        )
        with pytest.raises(NotImplementedError):
            spatial_model.get_normalized_expression()


def test_destvi_save_load(destvi_data, tmp_path):
    sc_adata, st_adata = destvi_data
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=1)
    DestVI.setup_anndata(st_adata, layer="counts")
    st_model = DestVI.from_rna_model(st_adata, sc_model)
    st_model.train(max_epochs=1)
    props_before = st_model.get_proportions()

    save_path = str(tmp_path / "destvi_model")
    st_model.save(save_path, save_anndata=True, overwrite=True)
    loaded = DestVI.load(save_path)
    np.testing.assert_array_equal(props_before.values, loaded.get_proportions().values)


@pytest.mark.parametrize("n_latent_amortization", [None, 4])
def test_destvi_sample_expression_for_ct(destvi_data, n_latent_amortization):
    sc_adata, st_adata = destvi_data
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=1)
    DestVI.setup_anndata(st_adata, layer="counts")
    st_model = DestVI.from_rna_model(
        st_adata, sc_model, n_latent_amortization=n_latent_amortization
    )
    st_model.train(max_epochs=1)
    x = st_adata.layers["counts"]
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    all_types = list(st_model.cell_type_mapping_extended)

    draws = st_model.sample_expression_for_ct(n_samples=3, labels=all_types, seed=0)
    assert draws.shape == (3, st_adata.n_obs, len(all_types), st_adata.n_vars)
    assert np.array_equal(draws, np.round(draws))
    np.testing.assert_allclose(draws.sum(2), np.broadcast_to(x, draws.sum(2).shape))
    np.testing.assert_array_equal(
        draws, st_model.sample_expression_for_ct(n_samples=3, labels=all_types, seed=0)
    )

    # mean attribution (latent at its mean) = get_expression_for_ct without latent sampling
    mean = st_model.sample_expression_for_ct(sample_latent=False, sample_counts=False)[0]
    assert mean.shape == (st_adata.n_obs, len(st_model.cell_type_mapping), st_adata.n_vars)
    many = st_model.sample_expression_for_ct(n_samples=100, sample_latent=False, seed=1).mean(0)
    assert np.abs(many - mean).sum() / mean.sum() < 0.1
    if n_latent_amortization is None:
        expected = st_model.get_expression_for_ct(st_model.cell_type_mapping[0]).to_numpy()
        np.testing.assert_allclose(mean[:, 0], expected, rtol=1e-4, atol=1e-5)

    genes = list(st_adata.var_names[:5])
    sub, props = st_model.sample_expression_for_ct(
        n_samples=2, genes=genes, return_proportions=True, seed=2
    )
    assert sub.shape[-1] == 5
    assert props.shape == (2, st_adata.n_obs, 4)
    assert np.allclose(props[0], props[1]) == (n_latent_amortization is None)

    with pytest.raises(ValueError, match="Unknown cell types"):
        st_model.sample_expression_for_ct(labels=["nope"])
    with pytest.raises(ValueError, match="Genes not in the model"):
        st_model.sample_expression_for_ct(genes=["nope"])

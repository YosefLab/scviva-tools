"""Tests for GIMVI model."""

from __future__ import annotations

import os
import pickle

import numpy as np
import pytest
import torch
from scvi.data import synthetic_iid

from scviva.model._gimvi import GIMVI


@pytest.fixture(scope="module")
def gimvi_data():
    """Shared seq + spatial synthetic datasets."""
    np.random.seed(0)
    adata_seq = synthetic_iid(n_genes=50, n_batches=2, sparse_format=None)
    adata_seq.layers["counts"] = adata_seq.X.copy()

    adata_spatial = synthetic_iid(n_genes=20, n_batches=1, sparse_format=None)
    adata_spatial.layers["counts"] = adata_spatial.X.copy()
    # Make spatial genes a strict subset of seq genes
    adata_spatial.var_names = adata_seq.var_names[:20]

    return adata_seq, adata_spatial


def _setup_and_build(adata_seq, adata_spatial, **model_kwargs):
    GIMVI.setup_anndata(adata_seq, layer="counts", batch_key="batch")
    GIMVI.setup_anndata(adata_spatial, layer="counts")
    return GIMVI(adata_seq, adata_spatial, **model_kwargs)


def test_gimvi_train(gimvi_data):
    adata_seq, adata_spatial = gimvi_data
    model = _setup_and_build(adata_seq, adata_spatial)
    model.train(max_epochs=1)
    assert model.is_trained


def test_gimvi_get_latent_representation(gimvi_data):
    adata_seq, adata_spatial = gimvi_data
    model = _setup_and_build(adata_seq, adata_spatial)
    model.train(max_epochs=1)

    latents = model.get_latent_representation()
    assert isinstance(latents, list)
    assert len(latents) == 2
    assert latents[0].shape[0] == adata_seq.n_obs
    assert latents[1].shape[0] == adata_spatial.n_obs
    assert latents[0].shape[1] == latents[1].shape[1]  # same latent dim


def test_gimvi_get_latent_rapids_stub(gimvi_data, monkeypatch):
    """Verify rapids path converts to cupy arrays (stubbed)."""
    import sys
    import types

    adata_seq, adata_spatial = gimvi_data
    model = _setup_and_build(adata_seq, adata_spatial)
    model.train(max_epochs=1)

    monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace(asarray=np.asarray))
    latents = model.get_latent_representation(backend="rapids")
    assert len(latents) == 2


def test_gimvi_get_imputed_values(gimvi_data):
    adata_seq, adata_spatial = gimvi_data
    model = _setup_and_build(adata_seq, adata_spatial)
    model.train(max_epochs=1)

    imputed = model.get_imputed_values()
    assert isinstance(imputed, list)
    assert len(imputed) == 2
    assert imputed[0].shape[0] == adata_seq.n_obs
    assert imputed[1].shape[0] == adata_spatial.n_obs


def test_gimvi_same_adata_raises(gimvi_data):
    adata_seq, _ = gimvi_data
    GIMVI.setup_anndata(adata_seq, layer="counts", batch_key="batch")
    with pytest.raises(ValueError, match="cannot point to the same object"):
        GIMVI(adata_seq, adata_seq)


def test_gimvi_spatial_genes_not_subset_raises(gimvi_data):
    adata_seq, _ = gimvi_data
    np.random.seed(1)
    bad_spatial = synthetic_iid(n_genes=20, n_batches=1, sparse_format=None)
    bad_spatial.layers["counts"] = bad_spatial.X.copy()
    # Force var_names that are NOT in adata_seq
    bad_spatial.var_names = [f"nonexistent_gene_{i}" for i in range(20)]

    GIMVI.setup_anndata(adata_seq, layer="counts", batch_key="batch")
    GIMVI.setup_anndata(bad_spatial, layer="counts")
    with pytest.raises(ValueError, match="subset"):
        GIMVI(adata_seq, bad_spatial)


def test_gimvi_setup_spatialdata_inherits():
    """setup_spatialdata classmethod must be present (inherited from SpatialBaseModel)."""
    assert hasattr(GIMVI, "setup_spatialdata")
    assert hasattr(GIMVI, "from_spatialdata")


def test_gimvi_gene_label_dispersion():
    """dispersion='gene-label' must not crash (y.type was a method object bug)."""
    np.random.seed(0)
    adata_seq = synthetic_iid(n_genes=50, n_batches=2, n_labels=3, sparse_format=None)
    adata_seq.layers["counts"] = adata_seq.X.copy()
    adata_spatial = synthetic_iid(n_genes=20, n_batches=1, sparse_format=None)
    adata_spatial.layers["counts"] = adata_spatial.X.copy()
    adata_spatial.var_names = adata_seq.var_names[:20]

    GIMVI.setup_anndata(adata_seq, layer="counts", batch_key="batch", labels_key="labels")
    GIMVI.setup_anndata(adata_spatial, layer="counts")
    n_labels = adata_seq.obs["labels"].nunique()
    model = GIMVI(adata_seq, adata_spatial, dispersion="gene-label", n_labels=n_labels)
    model.train(max_epochs=1)
    assert model.is_trained


def test_gimvi_lazy_import():
    """GIMVI must be accessible via scviva top-level lazy import."""
    import scviva

    assert hasattr(scviva, "GIMVI") or "GIMVI" in scviva.__all__


def test_gimvi_save_forwards_anndata_write_kwargs(gimvi_data, tmp_path, monkeypatch):
    """`**anndata_write_kwargs` must reach AnnData.write for both datasets."""
    from anndata import AnnData

    adata_seq, adata_spatial = gimvi_data
    model = _setup_and_build(adata_seq.copy(), adata_spatial.copy())

    calls = []
    original_write = AnnData.write

    def spy_write(self, filename=None, **kwargs):
        calls.append(kwargs)
        return original_write(self, filename, **kwargs)

    monkeypatch.setattr(AnnData, "write", spy_write)
    model.save(tmp_path / "gimvi", save_anndata=True, compression="gzip")

    assert len(calls) == 2
    assert all(kw.get("compression") == "gzip" for kw in calls)


# Ported from scvi-tools `tests/external/gimvi/test_gimvi.py` (main, 2026-12-14): save/load
# (including legacy saves), model library size and re-initialisation.
def _legacy_save(model, dir_path, prefix=None, overwrite=False, save_anndata=False):
    """Write a pre-v0.15.0 scvi-tools GIMVI save (four separate files)."""
    user_attributes = model._get_user_attributes()
    user_attributes = {a[0]: a[1] for a in user_attributes if a[0][-1] == "_"}
    if not os.path.exists(dir_path) or overwrite:
        os.makedirs(dir_path, exist_ok=overwrite)
    else:
        raise ValueError(f"{dir_path} already exists.")

    file_name_prefix = prefix or ""
    if save_anndata:
        for adata, dataset_name in zip(model.adatas, ["seq", "spatial"], strict=True):
            adata.write(os.path.join(dir_path, f"{file_name_prefix}adata_{dataset_name}.h5ad"))
            np.savetxt(
                os.path.join(dir_path, f"{file_name_prefix}var_names_{dataset_name}.csv"),
                adata.var_names.astype(str).to_numpy(),
                fmt="%s",
            )
    torch.save(
        model.module.state_dict(),
        os.path.join(dir_path, f"{file_name_prefix}model_params.pt"),
    )
    with open(os.path.join(dir_path, f"{file_name_prefix}attr.pkl"), "wb") as f:
        pickle.dump(user_attributes, f)


def test_gimvi_saving_and_loading(tmp_path):
    save_path = str(tmp_path)
    prefix = "GIMVI_"
    adata = synthetic_iid()
    GIMVI.setup_anndata(adata, batch_key="batch")
    adata2 = synthetic_iid()
    GIMVI.setup_anndata(adata2, batch_key="batch")

    model = GIMVI(adata, adata2)
    model.train(3, train_size=0.5)
    z1 = model.get_latent_representation([adata])
    z2 = model.get_latent_representation([adata])
    np.testing.assert_array_equal(z1, z2)
    model.save(save_path, overwrite=True, save_anndata=True, prefix=prefix)
    model = GIMVI.load(save_path, prefix=prefix)
    model.get_latent_representation()
    tmp_adata = synthetic_iid(n_genes=200)
    tmp_adata2 = synthetic_iid(n_genes=200)
    with pytest.raises(ValueError):
        GIMVI.load(save_path, adata_seq=tmp_adata, adata_spatial=tmp_adata2, prefix=prefix)
    model = GIMVI.load(save_path, adata_seq=adata, adata_spatial=adata2, prefix=prefix)
    z2 = model.get_latent_representation([adata])
    np.testing.assert_array_equal(z1, z2)
    assert model.is_trained is True

    # Legacy saves must be converted before they can be loaded.
    legacy_save_path = os.path.join(save_path, "legacy/")
    _legacy_save(model, legacy_save_path, overwrite=True, save_anndata=True, prefix=prefix)
    with pytest.raises(ValueError):
        GIMVI.load(legacy_save_path, adata_seq=adata, adata_spatial=adata2, prefix=prefix)
    GIMVI.convert_legacy_save(legacy_save_path, legacy_save_path, overwrite=True, prefix=prefix)
    m = GIMVI.load(legacy_save_path, adata_seq=adata, adata_spatial=adata2, prefix=prefix)
    m.train(1)


def test_gimvi_load_warns_without_saved_anndata(tmp_path):
    adata = synthetic_iid()
    GIMVI.setup_anndata(adata, batch_key="batch")
    adata2 = synthetic_iid()
    GIMVI.setup_anndata(adata2, batch_key="batch")
    model = GIMVI(adata, adata2)
    model.train(1)
    model.save(str(tmp_path), overwrite=True, save_anndata=False)
    # Same as scvi-tools: GIMVI needs both AnnData objects, so after the warning the load
    # still fails on the missing spatial AnnData.
    with (
        pytest.warns(UserWarning, match="Model will be loaded without anndata"),
        pytest.raises(AttributeError),
    ):
        GIMVI.load(str(tmp_path), adata_seq=adata)


def test_gimvi_model_library_size():
    adata_seq = synthetic_iid()
    adata_spatial = synthetic_iid()
    GIMVI.setup_anndata(adata_seq, batch_key="batch", labels_key="labels")
    GIMVI.setup_anndata(adata_spatial, batch_key="batch", labels_key="labels")
    model = GIMVI(adata_seq, adata_spatial, model_library_size=[True, True], n_latent=10)
    assert hasattr(model.module, "library_log_means_0")
    assert hasattr(model.module, "library_log_means_1")
    model.train(1, check_val_every_n_epoch=1, train_size=0.5)
    model.get_latent_representation()
    model.get_imputed_values()


def test_gimvi_reinit():
    # scverse/scvi-tools#2446: building a second model on the same AnnData must work.
    adata_seq = synthetic_iid()
    adata_spatial = synthetic_iid()
    GIMVI.setup_anndata(adata_seq, batch_key="batch", labels_key="labels")
    GIMVI.setup_anndata(adata_spatial, batch_key="batch", labels_key="labels")
    model = GIMVI(adata_seq, adata_spatial)
    model.train(max_epochs=1)
    model = GIMVI(adata_seq, adata_spatial)
    model.train(max_epochs=1)


def test_gimvi_unknown_generative_distribution_raises(gimvi_data):
    adata_seq, adata_spatial = gimvi_data
    with pytest.raises(ValueError, match="`generative_distributions` must be one of"):
        _setup_and_build(adata_seq, adata_spatial, generative_distributions=["unknown", "nb"])

import numpy as np
import pytest
from scvi.data import synthetic_iid

from scviva.model._scviva import SCVIVA

N_LATENT = 10
N_EPOCHS = 1
K_NN = 5

# Default key names used by SCVIVA (matching the actual defaults)
setup_kwargs = {
    "sample_key": "batch",
    "labels_key": "labels",
    "cell_coordinates_key": "spatial",
    "expression_embedding_key": "X_scVI",
    "expression_embedding_niche_key": "niche_activation",
    "niche_composition_key": "niche_composition",
    "niche_indexes_key": "niche_indexes",
    "niche_distances_key": "niche_distances",
}


@pytest.fixture(scope="session")
def scviva_adata():
    adata = synthetic_iid(
        batch_size=128,
        n_genes=50,
        n_batches=2,
        n_labels=3,
        dropout_ratio=0.3,
    )
    n = adata.n_obs
    # Add required obsm keys with default names
    adata.obsm["spatial"] = np.random.rand(n, 2)
    adata.obsm["X_scVI"] = np.random.normal(size=(n, 20))
    # Add integer counts layer
    raw = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    adata.layers["counts"] = np.abs(raw).astype(int)
    return adata


def test_scviva_train(scviva_adata):
    SCVIVA.preprocessing_anndata(scviva_adata, k_nn=K_NN, **setup_kwargs)
    SCVIVA.setup_anndata(scviva_adata, layer="counts", batch_key="batch", **setup_kwargs)
    model = SCVIVA(scviva_adata, prior_mixture=False)
    model.train(max_epochs=N_EPOCHS)
    assert model.is_trained


def test_scviva_compute_neighbors(scviva_adata):
    SCVIVA.preprocessing_anndata(scviva_adata, k_nn=K_NN, **setup_kwargs)
    SCVIVA.setup_anndata(scviva_adata, layer="counts", **setup_kwargs)
    model = SCVIVA(scviva_adata)
    expected = {key: scviva_adata.obsm.pop(key) for key in ("niche_indexes", "niche_distances")}
    with pytest.warns(UserWarning, match="preprocessing_anndata"):
        model.compute_neighbors(scviva_adata, n_neighs=K_NN, sample_key=setup_kwargs["sample_key"])
    for key, value in expected.items():
        np.testing.assert_array_equal(scviva_adata.obsm[key], value)


def _trained_model(adata):
    SCVIVA.preprocessing_anndata(adata, k_nn=K_NN, **setup_kwargs)
    SCVIVA.setup_anndata(adata, layer="counts", batch_key="batch", **setup_kwargs)
    model = SCVIVA(adata, prior_mixture=False)
    model.train(max_epochs=N_EPOCHS)
    return model


def test_scviva_normalized_expression(scviva_adata):
    model = _trained_model(scviva_adata)
    expr = model.get_normalized_expression(return_numpy=True)
    assert expr.shape == (scviva_adata.n_obs, scviva_adata.n_vars)
    assert not np.isnan(expr).any()


def test_scviva_importance_weighting_path(scviva_adata):
    """SCVIVA has no standalone importance method; importance is a weights kwarg."""
    model = _trained_model(scviva_adata)
    # Importance-sampling expression is not a separate method on PyTorch models;
    # it is obtained via get_normalized_expression(weights="importance").
    assert not hasattr(model, "get_normalized_expression_importance")
    expr = model.get_normalized_expression(n_samples=3, weights="importance", return_numpy=True)
    assert expr.shape == (scviva_adata.n_obs, scviva_adata.n_vars)
    assert not np.isnan(expr).any()


def test_scviva_neighbor_abundance(scviva_adata):
    model = _trained_model(scviva_adata)
    df = model.get_neighbor_abundance()
    import pandas as pd

    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == scviva_adata.n_obs
    assert not df.isnull().any().any()


def test_scviva_differential_expression(scviva_adata):
    model = _trained_model(scviva_adata)
    import pandas as pd

    de = model.differential_expression(
        groupby="labels",
        group1="label_0",
        group2="label_1",
        batch_correction=False,
        niche_mode=False,
        fdr_target=1,
        delta=0.5,
    )
    assert isinstance(de, pd.DataFrame)
    assert de.shape[0] == scviva_adata.n_vars


def test_scviva_differential_abundance(scviva_adata):
    import pandas as pd

    model = _trained_model(scviva_adata)
    # differential_abundance stores results in adata.obsm["da_log_probs"] (returns None)
    model.differential_abundance(sample_key="batch")
    assert "da_log_probs" in scviva_adata.obsm
    assert isinstance(scviva_adata.obsm["da_log_probs"], pd.DataFrame)


# Ported from scvi-tools `tests/external/scviva/test_scviva.py` (main, 2026-12-14): save/load,
# scArches and dispersion coverage that otherwise lived only in the upstream regression tests,
# which skip once scvi-tools no longer ships SCVIVA (1.6).
N_LATENT_INTRINSIC = 20
N_EPOCHS_SCVIVA = 2

upstream_setup_kwargs = {
    "sample_key": "batch",
    "labels_key": "labels",
    "cell_coordinates_key": "coordinates",
    "expression_embedding_key": "qz1_m",
    "expression_embedding_niche_key": "qz1_m_niche_ct",
    "niche_composition_key": "neighborhood_composition",
    "niche_indexes_key": "niche_indexes",
    "niche_distances_key": "niche_distances",
}
_TRAIN_KWARGS = {
    "max_epochs": N_EPOCHS_SCVIVA,
    "train_size": 0.8,
    "validation_size": 0.2,
    "early_stopping": True,
    "check_val_every_n_epoch": 1,
}


@pytest.fixture(scope="session")
def coords_adata():
    adata = synthetic_iid(
        batch_size=256,
        n_genes=100,
        n_proteins=0,
        n_regions=0,
        n_batches=3,
        n_labels=5,
        dropout_ratio=0.5,
        generate_coordinates=True,
        sparse_format=None,
        return_mudata=False,
    )
    adata.obsm["qz1_m"] = np.random.normal(size=(adata.shape[0], N_LATENT_INTRINSIC))
    adata.layers["counts"] = adata.X.copy()
    return adata


@pytest.fixture(scope="session")
def split_ref_query_adata(coords_adata):
    """Split the data into reference and query by hemisphere."""
    coords_adata.obs["hemisphere"] = [
        "right" if x > 0 else "left" for x in coords_adata.obsm["coordinates"][:, 0]
    ]
    ref_adata = coords_adata[coords_adata.obs["hemisphere"] == "left"].copy()
    query_adata = coords_adata[coords_adata.obs["hemisphere"] == "right"].copy()
    return ref_adata, query_adata


def _semisupervised_reference(ref_adata, **model_kwargs):
    SCVIVA.preprocessing_anndata(ref_adata, k_nn=K_NN, **upstream_setup_kwargs)
    SCVIVA.setup_anndata(ref_adata, layer="counts", batch_key="batch", **upstream_setup_kwargs)
    model = SCVIVA(
        ref_adata,
        prior_mixture=False,
        semisupervised=True,
        linear_classifier=True,
        **model_kwargs,
    )
    model.train(**_TRAIN_KWARGS)
    assert model.is_trained
    return model


def test_scviva_save_load(coords_adata, tmp_path):
    adata = coords_adata
    nichevae = _semisupervised_reference(adata)
    hist_elbo = nichevae.history["elbo_train"]
    latent = nichevae.get_latent_representation()
    assert latent.shape == (adata.n_obs, nichevae.module.n_latent)

    save_path = str(tmp_path / "scviva_model")
    nichevae.save(save_path, save_anndata=True, overwrite=True)
    model2 = SCVIVA.load(save_path)
    np.testing.assert_array_equal(model2.history_["elbo_train"], hist_elbo)
    latent2 = model2.get_latent_representation()
    assert np.allclose(latent, latent2, atol=1e-5)

    nichevae.get_elbo(indices=nichevae.validation_indices)
    nichevae.get_composition_error(return_mean=False, indices=nichevae.validation_indices)
    nichevae.get_niche_error(return_mean=False, indices=nichevae.validation_indices)
    nichevae.get_normalized_expression()
    predicted_alpha = nichevae.predict_neighborhood()
    assert predicted_alpha.shape == (adata.n_obs, nichevae.n_labels)
    assert np.allclose(predicted_alpha.sum(), adata.n_obs, atol=1e-5)
    predicted_eta = nichevae.predict_niche_activation()
    assert predicted_eta.shape == (adata.n_obs, nichevae.n_labels, N_LATENT_INTRINSIC)


def _map_query_and_check(nichevae, ref_adata, query_adata):
    nichevae.preprocessing_query_anndata(
        query_adata, reference_model=nichevae, k_nn=K_NN, **upstream_setup_kwargs
    )
    query_nichevae = SCVIVA.load_query_data(query_adata, reference_model=nichevae)
    query_nichevae.train(**_TRAIN_KWARGS)
    predicted_alpha = query_nichevae.predict_neighborhood(query_adata)
    assert predicted_alpha.shape == (query_adata.n_obs, query_nichevae.n_labels)
    assert query_nichevae.get_latent_representation(adata=ref_adata).shape[0] == ref_adata.n_obs
    assert (
        query_nichevae.get_latent_representation(adata=query_adata).shape[0] == query_adata.n_obs
    )


def test_scviva_scarches_less_features(split_ref_query_adata):
    ref_adata, query_adata = (a.copy() for a in split_ref_query_adata)
    nichevae = _semisupervised_reference(ref_adata)
    # Query differs from the reference: genes shuffled and a few removed, one label merged.
    query_adata = query_adata[
        :, np.random.permutation(query_adata.var_names)[: query_adata.shape[1] - 5]
    ].copy()
    query_adata.obs["labels"] = (
        query_adata.obs["labels"].astype(str).replace("label_2", "label_1").astype("category")
    )
    _map_query_and_check(nichevae, ref_adata, query_adata)


def _permute_label_categories(adata, label_key="labels"):
    """Permute the label categories so `.unique()` returns a different order."""
    import random

    categories = list(adata.obs[label_key].cat.categories)
    adata.obs[label_key] = adata.obs[label_key].cat.reorder_categories(
        random.sample(categories, len(categories)), ordered=False
    )


def test_scviva_scarches_same_features(split_ref_query_adata):
    ref_adata, query_adata = (a.copy() for a in split_ref_query_adata)
    assert set(ref_adata.obs["labels"].unique()) == set(query_adata.obs["labels"].unique())
    ref_adata.obs["labels"] = ref_adata.obs["labels"].astype("category")
    _permute_label_categories(ref_adata)
    query_adata.obs["labels"] = query_adata.obs["labels"].astype("category")
    _permute_label_categories(query_adata)

    nichevae = _semisupervised_reference(ref_adata)
    # Query differs from the reference only in gene order.
    query_adata = query_adata[:, np.random.permutation(query_adata.var_names)].copy()
    _map_query_and_check(nichevae, ref_adata, query_adata)


def test_scviva_scarches_batch_embedding(split_ref_query_adata):
    """scArches with batch_representation='embedding': the batch embedding must be trainable."""
    from scvi import REGISTRY_KEYS

    ref_adata, query_adata = (a.copy() for a in split_ref_query_adata)
    nichevae = _semisupervised_reference(ref_adata, batch_representation="embedding")
    nichevae.preprocessing_query_anndata(
        query_adata, reference_model=nichevae, k_nn=K_NN, **upstream_setup_kwargs
    )
    query_nichevae = SCVIVA.load_query_data(query_adata, reference_model=nichevae)
    emb = query_nichevae.module.get_embedding(REGISTRY_KEYS.BATCH_KEY)
    assert emb.weight.requires_grad, "batch embedding must be trainable during scArches surgery"
    query_nichevae.train(**_TRAIN_KWARGS)
    assert query_nichevae.get_latent_representation(query_adata).shape[0] == query_adata.n_obs
    assert query_nichevae.get_latent_representation(ref_adata).shape[0] == ref_adata.n_obs


@pytest.mark.parametrize("dispersion", ["gene", "gene-batch", "gene-label", "gene-cell"])
def test_scviva_dispersion(coords_adata, dispersion):
    SCVIVA.preprocessing_anndata(coords_adata, k_nn=K_NN, **upstream_setup_kwargs)
    SCVIVA.setup_anndata(coords_adata, layer="counts", batch_key="batch", **upstream_setup_kwargs)
    model = SCVIVA(coords_adata, dispersion=dispersion)
    model.train(max_epochs=2)
    assert model.is_trained


@pytest.mark.parametrize("gene_likelihood", ["zinb", "nb", "poisson", "negative_binomial"])
def test_scviva_gene_likelihood(scviva_adata, gene_likelihood):
    SCVIVA.preprocessing_anndata(scviva_adata, k_nn=K_NN, **setup_kwargs)
    SCVIVA.setup_anndata(scviva_adata, layer="counts", batch_key="batch", **setup_kwargs)
    model = SCVIVA(scviva_adata, prior_mixture=False, gene_likelihood=gene_likelihood)
    assert model.module.gene_likelihood in ("zinb", "nb", "poisson")
    model.train(max_epochs=N_EPOCHS)


def test_scviva_unknown_gene_likelihood_raises(scviva_adata):
    SCVIVA.preprocessing_anndata(scviva_adata, k_nn=K_NN, **setup_kwargs)
    SCVIVA.setup_anndata(scviva_adata, layer="counts", batch_key="batch", **setup_kwargs)
    with pytest.raises(ValueError, match="`gene_likelihood` must be one of"):
        SCVIVA(scviva_adata, prior_mixture=False, gene_likelihood="unknown")

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData
from scipy.sparse import csc_matrix, csr_matrix
from scvi.dataloaders import AnnDataLoader, DataSplitter

from scviva.external import AMICI
from scviva.external.amici import AMICI_REGISTRY_KEYS, AttentionPenaltyMonitor
from scviva.plotting.amici import plot_length_scales, plot_sender_genes

N_CELLS, N_GENES, N_NEIGHBORS, N_HEADS = 90, 12, 8, 2
MODULE_KWARGS = {
    "n_label_embed": 4,
    "n_kv_dim": 8,
    "n_query_embed_hidden": 16,
    "n_query_dim": 8,
    "n_nn_embed": 8,
    "n_nn_embed_hidden": 16,
    "n_pos_coef_mlp_hidden": 16,
    "n_head_size": 4,
    "n_heads": N_HEADS,
}


def _make_adata(n_cells: int = N_CELLS) -> AnnData:
    rng = np.random.default_rng(0)
    adata = AnnData(rng.normal(size=(n_cells, N_GENES)).astype(np.float32))
    adata.obs["cell_type"] = np.array(["a", "b", "c"])[np.arange(n_cells) % 3]
    adata.obs["radius"] = rng.uniform(0.001, 0.01, n_cells)
    adata.obsm["spatial"] = rng.uniform(size=(n_cells, 2))
    return adata


def _setup(adata: AnnData, **kwargs) -> None:
    AMICI.setup_anndata(adata, labels_key="cell_type", n_neighbors=N_NEIGHBORS, **kwargs)


@pytest.fixture(scope="module")
def model() -> AMICI:
    adata = _make_adata()
    _setup(adata)
    model = AMICI(adata, **MODULE_KWARGS)
    model.train(max_epochs=2, batch_size=32, accelerator="cpu")
    return model


def test_neighbors():
    adata = _make_adata()
    _setup(adata)
    nn_idx = adata.obsm[AMICI_REGISTRY_KEYS.NN_IDX_KEY]
    nn_dist = adata.obsm[AMICI_REGISTRY_KEYS.NN_DIST_KEY]
    labels = adata.obs["cell_type"].to_numpy()
    assert nn_idx.shape == nn_dist.shape == (N_CELLS, N_NEIGHBORS)
    assert (labels[nn_idx] != labels[:, None]).all()

    coords = adata.obsm["spatial"]
    dist = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    dist[labels[:, None] == labels[None]] = np.inf
    np.testing.assert_allclose(nn_dist, np.sort(dist, axis=1)[:, :N_NEIGHBORS], rtol=1e-5)

    _setup(adata, cell_radius_key="radius")
    radius = adata.obs["radius"].to_numpy()
    expected = np.clip(nn_dist - radius[:, None] - radius[nn_idx], 0, None)
    np.testing.assert_allclose(
        adata.obsm[AMICI_REGISTRY_KEYS.NN_DIST_KEY], expected, rtol=1e-4, atol=1e-6
    )


def test_setup_errors():
    adata = _make_adata()
    with pytest.raises(KeyError, match="missing"):
        _setup(adata, spatial_key="missing")
    with pytest.raises(ValueError, match="cells with a label other than"):
        AMICI.setup_anndata(adata, labels_key="cell_type", n_neighbors=N_CELLS)


@pytest.mark.parametrize("to_format", [np.asarray, csr_matrix, csc_matrix])
def test_data_loader(to_format):
    adata = _make_adata()
    x = adata.X.copy()
    adata.X = to_format(x)
    _setup(adata)
    model = AMICI(adata, **MODULE_KWARGS)
    nn_idx = adata.obsm[AMICI_REGISTRY_KEYS.NN_IDX_KEY]
    indices = np.array([5, 2, 40, 7])
    (batch,) = model._make_data_loader(adata, indices=indices)
    np.testing.assert_allclose(batch[AMICI_REGISTRY_KEYS.NN_X_KEY], x[nn_idx[indices]])
    np.testing.assert_array_equal(
        batch[AMICI_REGISTRY_KEYS.NN_LABELS_KEY], (np.arange(N_CELLS) % 3)[nn_idx[indices]]
    )
    np.testing.assert_allclose(model.module.ct_profiles[1], x[1::3].mean(0), rtol=1e-5, atol=1e-6)


def test_train(model):
    assert model.is_trained
    assert len(model.history["elbo_train"]) == 2
    # The data loader of AMICI must not leak into the other models.
    assert DataSplitter.data_loader_cls is AnnDataLoader


def test_predictions(model):
    predictions = model.get_predictions()
    residuals = model.get_predictions(get_residuals=True)
    assert predictions.shape == (N_CELLS, N_GENES)
    means = model.module.ct_profiles.cpu().numpy()[np.arange(N_CELLS) % 3]
    np.testing.assert_allclose(predictions, means + residuals, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(
        model.get_predictions(indices=[3, 1], batch_size=1), predictions[[3, 1]], atol=1e-5
    )
    assert np.isfinite(model.get_elbo())
    assert np.isfinite(model.get_reconstruction_error()["reconstruction_loss"])


@pytest.mark.parametrize("flavor", ["vanilla", "value-weighted", "info-weighted", "gene-weighted"])
def test_attention_patterns(model, flavor):
    patterns = model.get_attention_patterns(flavor=flavor)
    assert patterns.shape == (N_CELLS, N_HEADS, N_NEIGHBORS)
    assert (patterns >= 0).all()
    if flavor == "vanilla":
        assert (patterns.sum(-1) < 1).all()  # the rest goes to the dummy neighbor


def test_attention_decreases_with_distance(model):
    (batch,) = model._make_data_loader(model.adata, indices=np.arange(10))
    totals = []
    for scale in (1.0, 5.0, 1e4):
        scaled = batch | {
            AMICI_REGISTRY_KEYS.NN_DIST_KEY: batch[AMICI_REGISTRY_KEYS.NN_DIST_KEY] * scale
        }
        with torch.no_grad():
            _, outputs = model.module(scaled, compute_loss=False)
        totals.append(outputs["attention_patterns"][..., :-1].sum(-1))
    assert (totals[0] > totals[1]).all()
    assert (totals[2] < 1e-6).all()


def test_ablation_scores(model):
    scores = model.get_neighbor_ablation_scores(batch_size=7)
    assert len(scores) == 3 * 3 * N_GENES
    assert scores["pval_adj"].between(0, 1).all()
    # Neighbors never have the cell type of the receiver: there is nothing to remove.
    same = scores[scores["receiver"] == scores["sender"]]
    np.testing.assert_allclose(same["contribution"], 0)

    # Brute force for one pair.
    pair = scores[(scores["receiver"] == "a") & (scores["sender"] == "b")]
    receivers = np.arange(0, N_CELLS, 3)
    (batch,) = model._make_data_loader(model.adata, indices=receivers)
    mask = batch[AMICI_REGISTRY_KEYS.NN_LABELS_KEY] != 1
    with torch.no_grad():
        full = model.module(batch, compute_loss=False)[1]["prediction"]
        ablated = model.module(
            batch, generative_kwargs={"pattern_mask": mask.unsqueeze(1)}, compute_loss=False
        )[1]["prediction"]
    x = batch["X"]
    diff = (full - ablated).double()
    np.testing.assert_allclose(pair["contribution"], diff.mean(0), atol=1e-6)
    error = (ablated - x).square().mean(0) - (full - x).square().mean(0)
    np.testing.assert_allclose(pair["error_increase"], error, atol=1e-5)
    corr = [np.corrcoef(diff[:, g].abs(), x[:, g])[0, 1] for g in range(N_GENES)]
    corr = np.array(corr)
    z_value = corr * np.sqrt(len(receivers) - 2) / np.sqrt(1 - corr**2)
    np.testing.assert_allclose(pair["z_value"], z_value, atol=1e-3)

    matrix = model.get_interaction_matrix(scores, significance_threshold=1.1)
    assert matrix.loc["b", "a"] == (pair["contribution"] > 0).sum()
    assert (np.diag(matrix) == 0).all()


def test_ablation_scores_single_head(model):
    kwargs = {"receiver_types": "a", "sender_types": ["b"]}
    scores = [model.get_neighbor_ablation_scores(head_idx=i, **kwargs) for i in range(N_HEADS)]
    assert all(len(df) == N_GENES for df in scores)
    assert not np.allclose(scores[0]["contribution"], scores[1]["contribution"])
    with pytest.raises(ValueError, match="head_idx"):
        model.get_neighbor_ablation_scores(head_idx=N_HEADS)
    with pytest.raises(ValueError, match="Unknown cell types"):
        model.get_neighbor_ablation_scores("missing")


def test_length_scales(model):
    attention = model.get_counterfactual_attention("a")
    assert set(attention["sender"]) == {"b", "c"}
    threshold = 0.01
    df = model.get_length_scales(
        "a", attention_threshold=threshold, min_receiver_fraction=0.0, batch_size=7
    )
    assert len(df) == len(attention)
    positive = df["length_scale"] > 0
    assert positive.any()
    score = (
        attention["base_score"]
        - attention["distance_coef"] * df["length_scale"]
        - model.module.attention_dummy_score
    )
    np.testing.assert_allclose((1 / (1 + np.exp(-score)))[positive], threshold, rtol=1e-3)

    unsupported = model.get_length_scales("a", "b", min_receiver_fraction=1.1)
    assert (unsupported["length_scale"] == 0).all()
    with pytest.raises(ValueError, match="receiver_type"):
        model.get_length_scales("a", "a")


def test_sender_outputs(model):
    assert model.get_nn_embed().shape == (N_CELLS, MODULE_KWARGS["n_nn_embed"])
    contributions = model.get_gene_residual_contributions(indices=[4, 0])
    assert contributions.shape == (2, N_HEADS, N_GENES)
    with pytest.raises(NotImplementedError):
        model.get_latent_representation()


def test_new_adata(model):
    adata = _make_adata(60)
    _setup(adata)
    assert model.get_predictions(adata).shape == (60, N_GENES)
    assert model.get_attention_patterns(adata).shape == (60, N_HEADS, N_NEIGHBORS)


def test_save_load(model, tmp_path):
    model.save(tmp_path / "amici", save_anndata=True, overwrite=True)
    loaded = AMICI.load(tmp_path / "amici", accelerator="cpu")
    np.testing.assert_allclose(loaded.get_predictions(), model.get_predictions(), atol=1e-6)


def test_penalties():
    adata = _make_adata()
    _setup(adata)
    model = AMICI(adata, value_l1_penalty_coef=0.1, **MODULE_KWARGS)
    schedule = AttentionPenaltyMonitor(1, 3, start_val=1e-3, end_val=1e-1)
    model.train(max_epochs=4, batch_size=32, accelerator="cpu", callbacks=[schedule])
    assert model.module.attention_penalty_coef == schedule.end_val
    (batch,) = model._make_data_loader(adata)
    _, _, losses = model.module(batch)
    assert (losses.kl_local["attention_penalty"] > 0).all()
    assert (losses.kl_local["value_l1_penalty"] > 0).all()


def test_penalty_schedule():
    linear = AttentionPenaltyMonitor(2, 4, start_val=1.0, end_val=3.0, flavor="linear")
    assert [linear.get_coef(epoch) for epoch in range(6)] == [0, 0, 1, 2, 3, 3]
    log = AttentionPenaltyMonitor(0, 3, start_val=1e-4, end_val=1e-2)
    np.testing.assert_allclose([log.get_coef(epoch) for epoch in range(3)], [1e-4, 1e-3, 1e-2])
    with pytest.raises(ValueError, match="flavor"):
        AttentionPenaltyMonitor(flavor="cosine")


@pytest.fixture
def contact_zone() -> tuple[AMICI, pd.DataFrame]:
    """Receivers and senders on a line, with a contact zone, and scores for the genes."""
    n = 20
    # Expression in the near receivers, near senders, far receivers and far senders.
    genes = {
        "induced": (3, 0, 0, 0),
        "spillover": (1, 3, 0, 0),
        "sender_marker": (1, 3, 0, 3),
        "nonsig": (0, 0, 0, 0),
    }
    rng = np.random.default_rng(0)
    x = np.repeat(np.array(list(genes.values())).T, n, axis=0) + rng.uniform(0, 0.1, (4 * n, 4))
    adata = AnnData(csr_matrix(x.astype(np.float32)), var=pd.DataFrame(index=list(genes)))
    adata.obs["cell_type"] = np.repeat(["r", "s", "r", "s"], n)
    position = np.concatenate([np.arange(n) + start for start in (0, 0.5, -200, 300)])
    adata.obsm["spatial"] = np.column_stack([position, np.zeros(4 * n)])
    AMICI.setup_anndata(adata, labels_key="cell_type", n_neighbors=5)
    scores = pd.DataFrame(
        {
            "receiver": "r",
            "sender": "s",
            "gene": list(genes),
            "contribution": [0.3, 0.5, 0.4, 0.6],
            "z_value": 10.0,
            "pval_adj": [0.001, 0.001, 0.001, 0.5],
        }
    )
    return AMICI(adata, **MODULE_KWARGS), scores


@pytest.mark.parametrize(
    ("compare_near_senders", "expected"), [(False, {"induced", "spillover"}), (True, {"induced"})]
)
def test_segmentation_test(contact_zone, compare_near_senders, expected):
    model, scores = contact_zone
    result = model.get_segmentation_test(scores, compare_near_senders=compare_near_senders)
    assert set(result["gene"]) == {"induced", "spillover", "sender_marker"}
    assert set(result.loc[result["p_max"] < 0.05, "gene"]) == expected

    ax = plot_sender_genes(scores, "r", segmentation_test=result)
    assert {label.get_text() for label in ax.get_xticklabels()} == expected
    plt.close("all")


def test_segmentation_test_small_groups(contact_zone):
    model, scores = contact_zone
    assert model.get_segmentation_test(scores, far_threshold=1e4)["p_max"].isna().all()
    assert model.get_segmentation_test(scores.assign(pval_adj=1.0)).empty


def test_plots(model, contact_zone):
    _, scores = contact_zone
    ax = plot_sender_genes(scores, "r", n_top_genes=2)
    assert [label.get_text() for label in ax.get_xticklabels()] == ["spillover", "sender_marker"]
    with pytest.raises(ValueError, match="No significant genes"):
        plot_sender_genes(scores, "s")
    ax = plot_length_scales(model.get_length_scales("a", attention_threshold=0.01))
    assert len(ax.get_xticks()) == N_HEADS
    plt.close("all")

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import adjusted_rand_score

import scviva
from scviva.tools.nolan import (
    Nolan,
    RadialFeatures,
    TiedBlockMixture,
    find_niches,
    median_spacing,
    predict_niches,
)

N_NICHES = 3
FAST = {"n_starts": 4, "device": "cpu"}


def _make_adata(n_side: int = 18, n_slides: int = 2, seed: int = 0) -> ad.AnnData:
    """Slides on overlapping jittered grids, with three vertical bands as niches."""
    centers = np.random.default_rng(42).normal(size=(N_NICHES, 6)) * 1.5
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(np.arange(n_side), np.arange(n_side)), -1).reshape(-1, 2)
    xy, truth, slide = [], [], []
    for s in range(n_slides):
        xy.append(10.0 * (grid + rng.uniform(-0.2, 0.2, grid.shape)))
        truth.append(grid[:, 0] * N_NICHES // n_side)
        slide += [f"s{s}"] * len(grid)
    truth = np.concatenate(truth)
    x = centers[truth] + rng.normal(size=(len(truth), 6))
    order = rng.permutation(len(truth))  # rows of the slides are interleaved
    adata = ad.AnnData(np.zeros((len(truth), 1), dtype=np.float32))
    adata.obsm["X_scVI"], adata.obsm["spatial"] = x[order], np.concatenate(xy)[order]
    adata.obs["slide"] = pd.Categorical(np.array(slide)[order])
    adata.obs["truth"] = truth[order]
    return adata


@pytest.fixture(scope="module")
def adata() -> ad.AnnData:
    return _make_adata()


def _arrays(adata):
    return adata.obsm["X_scVI"], adata.obsm["spatial"], np.asarray(adata.obs["slide"])


def test_find_niches_recovers_bands_and_writes_h5ad(adata, tmp_path):
    adata = adata.copy()
    model = find_niches(adata, N_NICHES, sample_key="slide", spacing_multiples=(4, 2, 1.3), **FAST)

    assert isinstance(model, scviva.tl.Nolan)
    niches = adata.obs["nolan_niche"]
    assert list(niches.cat.categories) == ["0", "1", "2"]
    assert adjusted_rand_score(adata.obs["truth"], niches) > 0.8
    info = adata.uns["nolan_niche"]
    spacing = median_spacing(adata.obsm["spatial"], np.asarray(adata.obs["slide"]))
    np.testing.assert_allclose(info["radii"], np.array([4, 2, 1.3]) * spacing)
    assert 0 < info["start_agreement"] <= 1

    adata.write_h5ad(tmp_path / "adata.h5ad")
    read = ad.read_h5ad(tmp_path / "adata.h5ad")
    np.testing.assert_array_equal(read.obs["nolan_niche"], niches)


def test_uns_is_writable_with_radius_mapping_one_slide_and_one_start(adata, tmp_path):
    adata = adata.copy()
    radius = {"s0": 40.0, "s1": 50.0}
    find_niches(adata, N_NICHES, sample_key="slide", radius=radius, n_starts=1, device="cpu")
    np.testing.assert_allclose(
        adata.uns["nolan_niche"]["radii"]["s1"], 50 * np.array([10.6, 3.8, 1.3]) / 10.6
    )
    one = adata[adata.obs["slide"] == "s0"].copy()
    find_niches(one, N_NICHES, key_added="other", n_starts=1, device="cpu")
    assert "start_agreement" not in one.uns["other"]
    one.write_h5ad(tmp_path / "adata.h5ad")


def test_neighborhoods_do_not_cross_slides(adata):
    # The slides overlap in space: moving one far away must not change anything.
    x, xy, groups = _arrays(adata)
    moved = xy + np.where(groups == "s1", 1e4, 0.0)[:, None]
    radii = (40.0, 20.0, 13.0)
    features = RadialFeatures(radii, n_pca=8).fit(x, xy, groups)
    np.testing.assert_allclose(
        features.transform(x, xy, groups), features.transform(x, moved, groups), atol=1e-6
    )


def test_disk_means_match_brute_force(adata):
    from scviva.tools.nolan._features import _disk_mean, _disk_operators

    x, xy, groups = _arrays(adata)
    distances = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    inside = (distances <= 25) & (groups[:, None] == groups[None])
    expected = inside.astype(float) @ x / inside.sum(1, keepdims=True)
    np.testing.assert_allclose(_disk_mean(_disk_operators(xy, groups, 25.0), x), expected)


def test_transform_and_predict_reproduce_the_fit(adata):
    x, xy, groups = _arrays(adata)
    features = RadialFeatures((40.0, 20.0, 13.0), n_pca=8)
    np.testing.assert_allclose(
        features.fit_transform(x, xy, groups), features.transform(x, xy, groups), atol=1e-8
    )
    model = Nolan(N_NICHES, **FAST).fit(x, xy, groups)
    np.testing.assert_array_equal(model.predict(x, xy, groups), model.labels_)
    proba = model.predict_proba(x, xy, groups)
    np.testing.assert_allclose(proba.sum(1), 1)
    np.testing.assert_array_equal(proba.argmax(1), model.labels_)
    # Coordinates in other units need the radius in these units.
    np.testing.assert_array_equal(
        model.predict(x, xy * 2, groups, radius=model.info_["radii"][0] * 2), model.labels_
    )


def test_predict_niches_labels_new_slides_after_save_and_load(adata, tmp_path):
    adata = adata.copy()
    model = find_niches(adata, N_NICHES, sample_key="slide", spacing_multiples=(4, 2, 1.3), **FAST)
    model.save(tmp_path / "models" / "nolan.joblib")
    loaded = Nolan.load(tmp_path / "models" / "nolan.joblib")

    new = _make_adata(n_slides=1, seed=1)
    predict_niches(new, loaded)
    assert adjusted_rand_score(new.obs["truth"], new.obs["nolan_niche"]) > 0.8
    # Same niche, same label as on the fitted slides.
    for niche in range(N_NICHES):
        assert (
            new.obs["nolan_niche"][new.obs["truth"] == niche].mode()[0]
            == adata.obs["nolan_niche"][adata.obs["truth"] == niche].mode()[0]
        )


def test_fit_is_deterministic(adata):
    x, xy, groups = _arrays(adata)
    first, second = (Nolan(N_NICHES, **FAST).fit(x, xy, groups) for _ in range(2))
    np.testing.assert_array_equal(first.labels_, second.labels_)


def test_objective_selection_keeps_the_highest_likelihood(adata):
    x, xy, groups = _arrays(adata)
    model = Nolan(5, selection="objective", **FAST).fit(x, xy, groups)
    assert model.info_["selected_start"] == np.argmax(model.info_["objectives"])


def test_nonconvergence_is_recorded():
    x = np.random.default_rng(0).normal(size=(100, 6))
    mixture = TiedBlockMixture(3, (4, 2), n_starts=1, max_iter=2, device="cpu").fit(x)
    assert mixture.info_["records"] == [{"iterations": 2, "converged": False}]


def test_mps_is_never_used(adata, monkeypatch):
    from scviva.tools.nolan import _mixture

    monkeypatch.setattr(_mixture, "resolve_device", lambda device: torch.device("mps"))
    assert _mixture._resolve_float64_device("auto").type == "cpu"
    with pytest.raises(ValueError, match="float64"):
        _mixture._resolve_float64_device("mps")


def test_invalid_inputs(adata):
    x, xy, groups = _arrays(adata)
    with pytest.raises(KeyError, match="X_missing"):
        find_niches(adata, 3, use_rep="X_missing")
    with pytest.raises(KeyError, match="missing"):
        find_niches(adata, 3, sample_key="missing")
    with pytest.raises(ValueError, match="constant"):
        Nolan(3, **FAST).fit(np.c_[x, np.ones(len(x))], xy, groups)
    with pytest.raises(ValueError, match="no entry for slide"):
        Nolan(3, {"s0": 40.0}, **FAST).fit(x, xy, groups)
    with pytest.raises(ValueError, match="share their coordinates"):
        Nolan(3, **FAST).fit(x, np.zeros_like(xy), groups)
    with pytest.raises(ValueError, match="missing identifiers"):
        Nolan(3, **FAST).fit(x, xy, np.where(groups == "s0", None, groups))
    with pytest.raises(ValueError, match="single cell"):
        Nolan(3, 40.0, **FAST).fit(x, xy, np.r_[["lonely"], groups[1:]])
    with pytest.raises(ValueError, match="n_components"):
        Nolan(1, **FAST).fit(x, xy, groups)
    with pytest.raises(RuntimeError, match="Fit the model"):
        Nolan(3).predict(x, xy, groups)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_matches_cpu(adata):
    x, xy, groups = _arrays(adata)
    cpu = Nolan(N_NICHES, n_starts=4, device="cpu").fit(x, xy, groups)
    cuda = Nolan(N_NICHES, n_starts=4, device="cuda").fit(x, xy, groups)
    np.testing.assert_array_equal(cpu.labels_, cuda.labels_)

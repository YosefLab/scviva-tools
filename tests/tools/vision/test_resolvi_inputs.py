"""ResolVI corrected counts and the VISION inputs built from them."""

import numpy as np
import pytest
import scipy.sparse as sp
from scvi.data import synthetic_iid

import scviva.tools.vision as vision
from scviva.model import ResolVI

N_DRAWS = 3
N_NEIGHS = 6


@pytest.fixture(scope="module")
def resolvi():
    adata = synthetic_iid(n_labels=3, n_genes=100, n_batches=1, batch_size=300)
    adata.layers["counts"] = adata.X.copy()
    side = int(np.ceil(np.sqrt(adata.n_obs)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    xy = (np.c_[gx.ravel(), gy.ravel()] * 10.0)[: adata.n_obs]
    adata.obsm["spatial"] = xy
    adata.obs["sample"] = np.where(xy[:, 0] < side * 5, "a", "b")
    adata.obs["ct"] = adata.obs["labels"].astype("category")
    # nearest spatial neighbours (without squidpy)
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    idx = np.argsort(d2, axis=1)[:, :N_NEIGHS]
    adata.obsm["index_neighbor"] = idx
    adata.obsm["distance_neighbor"] = np.sqrt(np.take_along_axis(d2, idx, 1)).astype(np.float32)
    ResolVI.setup_anndata(adata, layer="counts")
    model = ResolVI(adata)
    model.train(max_epochs=2)
    return adata, model


def _dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def test_sample_corrected_counts(resolvi):
    adata, model = resolvi
    x = _dense(adata.layers["counts"])
    draws = model.sample_corrected_counts(n_samples=2, seed=0)
    assert draws.shape == (2, *x.shape)
    assert np.array_equal(draws, np.round(draws))
    assert (draws >= 0).all()
    assert (draws <= x + 1e-6).all()  # a share of the cell's own counts
    assert not np.array_equal(draws[0], draws[1])
    again = model.sample_corrected_counts(n_samples=2, seed=0)
    np.testing.assert_array_equal(draws, again)

    expected = model.sample_corrected_counts(sample_counts=False, sample_latent=False, seed=0)[0]
    assert (expected <= x + 1e-5).all()
    assert (expected[x == 0] == 0).all()

    genes = list(adata.var_names[[4, 1]])
    sub = model.sample_corrected_counts(indices=[5, 2, 9], gene_list=genes, seed=0)
    assert sub.shape == (1, 3, 2)
    assert (sub[0] <= x[np.ix_([5, 2, 9], [1, 4])] + 1e-6).all()


def test_reassign_diffusion(resolvi):
    adata, model = resolvi
    x = _dense(adata.layers["counts"])
    own = model.sample_corrected_counts(sample_counts=False, sample_latent=False, seed=0)[0]
    re = model.sample_corrected_counts(
        sample_counts=False, sample_latent=False, reassign_diffusion=True, seed=0
    )[0]
    # same neighbour draws (same seed): reassignment only adds counts
    assert (re >= own - 1e-4).all()
    assert re.sum() <= x.sum() + 1e-2  # background is still dropped
    draw = model.sample_corrected_counts(reassign_diffusion=True, seed=1)[0]
    assert np.array_equal(draw, np.round(draw))
    assert draw.sum() <= x.sum()
    with pytest.raises(ValueError, match="indices=None"):
        model.sample_corrected_counts(indices=[0, 1], reassign_diffusion=True)


@pytest.fixture(scope="module")
def vdata(resolvi):
    adata, model = resolvi
    return vision.setup_adata_from_resolvi(adata, model, n_samples=N_DRAWS, seed=0)


def test_setup_adata_from_resolvi(resolvi, vdata):
    adata, model = resolvi
    info = vdata.uns["vision_resolvi"]
    assert info["draw_layers"] == [f"corrected_draw_{d}" for d in range(N_DRAWS)]
    assert info["raw_layer"] == "raw"
    assert info["mean_layer"] == "corrected"
    assert list(vdata.obs_names) == list(adata.obs_names)
    assert list(vdata.var_names) == list(adata.var_names)
    np.testing.assert_allclose(vdata.obsm["spatial"], adata.obsm["spatial"])
    np.testing.assert_allclose(_dense(vdata.X), _dense(vdata.layers["corrected"]))
    x = _dense(adata.layers["counts"])
    for layer in ["raw", "corrected", *info["draw_layers"]]:
        v = _dense(vdata.layers[layer])
        tot = v.sum(1)
        np.testing.assert_allclose(tot[tot > 0], 1e4, rtol=1e-4)  # normalized, not logged
        assert (v[x == 0] == 0).all()  # only the cell's own observed counts
    raw = x / x.sum(1, keepdims=True) * 1e4
    np.testing.assert_allclose(_dense(vdata.layers["raw"]), raw, rtol=1e-4, atol=1e-3)
    mean = model.sample_corrected_counts(sample_counts=False, sample_latent=False, seed=0)[0]
    np.testing.assert_allclose(
        _dense(vdata.layers["corrected"]),
        mean / mean.sum(1, keepdims=True) * 1e4,
        rtol=1e-3,
        atol=1e-3,
    )
    assert not np.allclose(
        _dense(vdata.layers["corrected_draw_0"]), _dense(vdata.layers["corrected_draw_1"])
    )


def test_resolvi_to_vision(resolvi, vdata):
    adata, model = resolvi
    for kwargs in ({}, {"adata": adata}):
        out = model.to_vision(n_samples=N_DRAWS, **kwargs)
        assert out.uns["vision_resolvi"] == vdata.uns["vision_resolvi"]
        for layer in ("raw", "corrected", "corrected_draw_0"):
            np.testing.assert_array_equal(_dense(out.layers[layer]), _dense(vdata.layers[layer]))


def test_setup_adata_from_resolvi_genes(resolvi):
    adata, model = resolvi
    genes = list(adata.var_names[[7, 3]])
    sub = vision.setup_adata_from_resolvi(adata, model, genes=genes)
    assert list(sub.var_names) == list(adata.var_names[[3, 7]])  # model order
    assert sub.uns["vision_resolvi"]["draw_layers"] == []
    with pytest.raises(ValueError, match="not genes of the model"):
        vision.setup_adata_from_resolvi(adata, model, genes=["nope"])
    with pytest.raises(ValueError, match="not in adata.obs_names"):
        vision.setup_adata_from_resolvi(adata[:10].copy(), model)


def test_per_group_on_corrected_draws(vdata):
    rng = np.random.default_rng(0)
    sigs = {f"s{i}": list(rng.choice(vdata.var_names, 10, replace=False)) for i in range(4)}
    vision.load_signatures(vdata, dicts=[sigs], min_signature_genes=5, sig_gene_threshold=0.0)
    res = vision.compute_signatures_per_group(
        vdata,
        groupby="ct",
        compute_neighbors_on_key="spatial",
        norm_data_key=vdata.uns["vision_resolvi"]["draw_layers"],
        num_neighbors=5,
        min_obs=20,
    )
    assert set(res["layer"]) == set(vdata.uns["vision_resolvi"]["draw_layers"])
    summary = vision.summarize_layers(res)
    assert (summary["n_layers"] == N_DRAWS).all()
    assert set(summary["variable"]) == set(sigs)

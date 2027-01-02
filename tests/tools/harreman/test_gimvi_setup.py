"""gimVI -> imputed counts with posterior draws -> combined communication tests."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from scvi.data import synthetic_iid

import scviva.tools.harreman as harreman
from scviva.model import GIMVI

N_DRAWS = 3
M = 40


@pytest.fixture(scope="module")
def gimvi():
    np.random.seed(0)
    seq = synthetic_iid(n_genes=60, n_batches=2, n_labels=3, sparse_format=None)
    seq.layers["counts"] = seq.X.copy()
    st = synthetic_iid(n_genes=40, n_batches=1, n_labels=3, sparse_format=None, batch_size=300)
    st.var_names = seq.var_names[:40]
    st.layers["counts"] = st.X.copy()
    st.X = np.log1p(st.X)  # the measured counts must come from the registered layer
    st.obs_names = [f"cell{i}" for i in range(st.n_obs)]
    side = int(np.ceil(np.sqrt(st.n_obs)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    st.obsm["spatial"] = (np.c_[gx.ravel(), gy.ravel()] * 10.0)[: st.n_obs]
    st.obs["ct"] = st.obs["labels"].astype("category")
    GIMVI.setup_anndata(seq, layer="counts", batch_key="batch")
    GIMVI.setup_anndata(st, layer="counts")
    model = GIMVI(seq, st)
    model.train(max_epochs=2)
    return seq, st, model


def test_sample_imputed_counts(gimvi):
    seq, st, model = gimvi
    genes = list(seq.var_names[[45, 50, 3]])
    rate = model.sample_imputed_counts(gene_list=genes, sample_latent=False, sample_counts=False)[
        0
    ]
    _, expected = model.get_imputed_values(normalized=False, deterministic=True)
    np.testing.assert_allclose(rate, expected[:, [45, 50, 3]], rtol=1e-4, atol=1e-6)

    draws = model.sample_imputed_counts(gene_list=genes, n_samples=2, seed=0)
    assert draws.shape == (2, st.n_obs, 3)
    assert np.array_equal(draws, np.round(draws))
    assert (draws >= 0).all()
    assert not np.array_equal(draws[0], draws[1])
    np.testing.assert_array_equal(
        draws, model.sample_imputed_counts(gene_list=genes, n_samples=2, seed=0)
    )
    with pytest.raises(ValueError, match="not in the scRNA-seq reference"):
        model.sample_imputed_counts(gene_list=["nope"])


def test_sample_imputed_counts_uses_seq_dispersion(gimvi):
    """gene-batch: the spatial batch's dispersion (untrained for unmeasured genes) is not used."""
    seq, _, model = gimvi
    assert model.module.dispersion == "gene-batch"
    genes = list(seq.var_names[40:])
    kw = {"gene_list": genes, "sample_latent": False, "seed": 1}
    before = model.sample_imputed_counts(**kw)
    n_seq = model.adata_managers["seq"].summary_stats["n_batch"]
    with torch.no_grad():
        saved = model.module.px_r[:, n_seq:].clone()
        model.module.px_r[:, n_seq:] = -20.0  # theta ~ 2e-9: extreme counts if it were used
    try:
        after = model.sample_imputed_counts(**kw)
    finally:
        with torch.no_grad():
            model.module.px_r[:, n_seq:] = saved
    np.testing.assert_array_equal(before, after)


@pytest.fixture(scope="module")
def imputed(gimvi):
    seq, st, model = gimvi
    genes = list(seq.var_names[[0, 1, 2, 3, 41, 42, 43, 44]])  # 4 measured, 4 imputed
    return harreman.pp.setup_adata_from_gimvi(st, model, genes=genes, n_samples=N_DRAWS, seed=0)


def test_gimvi_to_harreman(gimvi, imputed):
    seq, st, model = gimvi
    genes = list(seq.var_names[[0, 1, 2, 3, 41, 42, 43, 44]])
    for kwargs in ({}, {"adata": st}):
        out = model.to_harreman(genes=genes, n_samples=N_DRAWS, seed=0, **kwargs)
        assert out.obs_names.equals(imputed.obs_names)
        assert out.var_names.equals(imputed.var_names)
        for layer in ("posterior_mean", "posterior_draw_0"):
            np.testing.assert_array_equal(_dense(out.layers[layer]), _dense(imputed.layers[layer]))


def _dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def test_setup_adata_from_gimvi(gimvi, imputed):
    seq, st, model = gimvi
    info = imputed.uns["gimvi_posterior"]
    assert info["layers"] == [f"posterior_draw_{d}" for d in range(N_DRAWS)]
    assert info["imputed_genes"] == list(seq.var_names[41:45])
    assert list(imputed.var["imputed"]) == [False] * 4 + [True] * 4
    assert list(imputed.obs_names) == list(st.obs_names)
    np.testing.assert_allclose(imputed.obsm["spatial"], st.obsm["spatial"])
    counts = st.layers["counts"][:, :4]
    for layer in ["posterior_mean", *info["layers"]]:
        values = _dense(imputed.layers[layer])
        np.testing.assert_array_equal(values[:, :4], counts)  # measured: observed counts
    np.testing.assert_allclose(_dense(imputed.X), _dense(imputed.layers["posterior_mean"]))
    rate = model.sample_imputed_counts(
        gene_list=info["imputed_genes"], sample_latent=False, sample_counts=False
    )[0]
    np.testing.assert_allclose(_dense(imputed.X)[:, 4:], rate, rtol=1e-5, atol=1e-6)
    draw = model.sample_imputed_counts(gene_list=info["imputed_genes"], seed=1)[0]
    np.testing.assert_array_equal(_dense(imputed.layers["posterior_draw_1"])[:, 4:], draw)


def test_setup_adata_from_gimvi_errors_and_database_genes(gimvi, monkeypatch):
    seq, st, model = gimvi
    with pytest.raises(ValueError, match="species"):
        harreman.pp.setup_adata_from_gimvi(st, model, n_samples=0)
    with pytest.raises(ValueError, match="neither measured"):
        harreman.pp.setup_adata_from_gimvi(st, model, genes=["nope"], n_samples=0)
    with pytest.raises(ValueError, match="not in adata.obs_names"):
        harreman.pp.setup_adata_from_gimvi(st[:10].copy(), model, genes=["nope"], n_samples=0)

    import scviva.tools.harreman.preprocessing.gimvi as mod

    picked = list(seq.var_names[[50, 2]])
    monkeypatch.setattr(mod, "_database_genes", lambda genes, species, database: picked)
    out = harreman.pp.setup_adata_from_gimvi(
        st, model, species="mouse", database="LR", n_samples=0
    )
    assert list(out.var_names) == picked
    assert list(out.var["imputed"]) == [True, False]
    assert out.uns["gimvi_posterior"]["layers"] == []


def _prepare(imputed):
    a = imputed.copy()
    harreman.tl.compute_knn_graph(
        a, compute_neighbors_on_key="spatial", n_neighbors=4, use_gpu=False
    )
    genes = list(a.var_names)
    pairs = [
        (genes[0], genes[4]),
        (genes[5], genes[6]),
        (genes[1], genes[2]),
        (genes[7], genes[7]),
    ]
    types = list(a.obs["ct"].cat.categories)
    ct_pairs = [(t, u) for i, t in enumerate(types) for u in types[i:]]
    a.uns.update(
        {
            "fix_ct": None,
            "cell_type_key": "ct",
            "gene_pairs": pairs,
            "cell_type_pairs": ct_pairs,
            "gene_pairs_per_ct_pair": {p: list(pairs) for p in ct_pairs},
            "gene_pairs_per_metabolite": {
                f"m{j}": {"gene_pair": [p], "gene_type": [("LIG", "REC")]}
                for j, p in enumerate(pairs)
            },
        }
    )
    return a


def test_point_estimates_of_imputed_genes_warn(imputed):
    a = _prepare(imputed)
    kw = {"M": M, "device": torch.device("cpu"), "test": "non-parametric"}
    with pytest.warns(UserWarning, match="imputed by gimVI"):
        harreman.tl.compute_cell_communication(a, **kw)
    with pytest.warns(UserWarning, match="imputed by gimVI"):
        harreman.tl.compute_ct_cell_communication(a, cell_type_key="ct", **kw)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*imputed by gimVI.*")
        harreman.tl.compute_cell_communication_posterior(a, **kw)
        harreman.tl.compute_ct_cell_communication_posterior(a, cell_type_key="ct", **kw)
    assert a.uns["ccc_posterior"]["layers"] == a.uns["gimvi_posterior"]["layers"]
    assert a.uns["ct_ccc_posterior"]["layers"] == a.uns["gimvi_posterior"]["layers"]
    assert a.uns["layer_key_np_test"] == "posterior_mean"
    for level in ("gp", "m"):
        v = a.uns["ccc_results"]["np"][level]
        assert v["pval_draws"].shape[0] == N_DRAWS
        assert np.nanmax(v["pval"]) <= 1


def test_no_warning_without_imputed_genes(gimvi):
    seq, st, model = gimvi
    out = harreman.pp.setup_adata_from_gimvi(st, model, genes=list(seq.var_names[:8]), n_samples=0)
    assert out.uns["gimvi_posterior"]["imputed_genes"] == []
    a = _prepare(out)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*imputed by gimVI.*")
        harreman.tl.compute_cell_communication(
            a, M=M, device=torch.device("cpu"), test="non-parametric"
        )

"""Gene-chunked pairwise local correlation (4 GB budget by default) matches the single pass;
center_counts_torch matches the models it reimplements."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from scviva.tools.harreman.hotspot import local_autocorrelation as lac
from scviva.tools.harreman.hotspot import local_correlation as lco
from scviva.tools.harreman.hotspot import models
from scviva.tools.harreman.tools import knn


def _adata(n=400, g=30, seed=0):
    rng = np.random.default_rng(seed)
    counts = sp.csr_matrix(rng.poisson(1.0, size=(n, g)).astype(np.float32))
    a = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(g)]),
    )
    a.layers["counts"] = counts
    a.obsm["spatial"] = rng.uniform(0, 100, size=(n, 2))
    knn.compute_knn_graph(a, compute_neighbors_on_key="spatial", n_neighbors=10, use_gpu=False)
    return a


def test_resolve_chunk_size_rules():
    f64 = torch.float64
    per_gene = lac._CHUNK_VECTORS_PER_GENE * 1000 * 8
    assert lac._resolve_gene_chunk_size(None, per_gene * 7 / 2**30, 1000, f64) == 7
    assert lac._resolve_gene_chunk_size(None, per_gene * 7 / 2**30, 1000, f64, n_genes=7) is None
    assert lac._resolve_gene_chunk_size(3, 4.0, 1000, f64, n_genes=100) == 3
    assert lac._resolve_gene_chunk_size(None, None, 1000, f64, n_genes=100) is None
    with pytest.raises(ValueError):
        lac._resolve_gene_chunk_size(None, 0, 1000, f64)
    with pytest.raises(ValueError):
        lac._resolve_gene_chunk_size(0, None, 1000, f64)


@pytest.mark.parametrize("model", ["danb", "bernoulli", "normal", "none"])
def test_chunked_pairwise_matches_dense(model):
    a = _adata()
    lac.compute_local_autocorrelation(a, layer_key="counts", model=model, device="cpu")
    genes = a.var_names[:17]
    lco.compute_local_correlation(a, genes=genes, device="cpu", chunk_memory_gb=None)
    ref = {k: a.uns[k].copy() for k in ("lcs", "lc_zs")}
    # a chunk_memory_gb budget only sets the block size (see test_resolve_chunk_size_rules)
    lco.compute_local_correlation(a, genes=genes, device="cpu", gene_chunk_size=5)
    for k, v in ref.items():
        np.testing.assert_allclose(np.asarray(a.uns[k]), np.asarray(v), rtol=0, atol=1e-10)


@pytest.mark.parametrize("model", ["danb", "bernoulli", "normal"])
def test_chunked_pairwise_permutations_and_samples_match_dense(model):
    a = _adata(seed=1)
    a.obs["sample"] = pd.Categorical(np.where(np.arange(a.n_obs) % 3 == 0, "s1", "s2"))
    a.uns["sample_key"] = "sample"
    lac.compute_local_autocorrelation(a, layer_key="counts", model=model, device="cpu")
    genes = a.var_names[:17]
    M = 30
    keys = ("lcs", "lc_zs", "lc_perm_pvals", "lc_perm_pvals_sym")
    kw = {"genes": genes, "device": "cpu", "permutation_test": True, "M": M}
    lco.compute_local_correlation(a, chunk_memory_gb=None, **kw)
    ref = {k: np.asarray(a.uns[k]).copy() for k in keys}
    lco.compute_local_correlation(a, gene_chunk_size=5, **kw)
    for k in ("lcs", "lc_zs"):
        np.testing.assert_allclose(np.asarray(a.uns[k]), ref[k], rtol=0, atol=1e-10)
    # The permuted statistics agree to round-off before the float16 null is stored; a value
    # on a float16 rounding boundary could move one p-value by one permutation step.
    for k in ("lc_perm_pvals", "lc_perm_pvals_sym"):
        diff = np.abs(np.asarray(a.uns[k]) - ref[k])
        assert diff.max() <= 1 / (M + 1) + 1e-6
        assert (diff == 0).mean() >= 0.99


def test_pairwise_default_single_pass_for_small_data():
    import inspect

    default = inspect.signature(lco.compute_local_correlation).parameters["chunk_memory_gb"]
    assert default.default == lac.DEFAULT_CHUNK_MEMORY_GB == 4.0
    a = _adata()
    lac.compute_local_autocorrelation(a, layer_key="counts", model="danb", device="cpu")
    genes = a.var_names[:17]
    lco.compute_local_correlation(a, genes=genes, device="cpu", chunk_memory_gb=None)
    ref = {k: np.asarray(a.uns[k]).copy() for k in ("lcs", "lc_zs")}
    lco.compute_local_correlation(a, genes=genes, device="cpu")
    for k, v in ref.items():
        np.testing.assert_array_equal(np.asarray(a.uns[k]), v)


def _reference_centering(counts, num_umi, model):
    """(x - mu) / sqrt(var) from the full models.<model>_model_torch outputs."""
    if model == "bernoulli":
        counts = (counts > 0).to(counts.dtype)
    model_fn = getattr(models, f"{model}_model_torch")
    mu, var, _ = model_fn(counts, num_umi)
    std = var.sqrt()
    std[std == 0] = 1.0
    out = (counts - mu) / std
    out[out == 0] = 0
    return out


@pytest.mark.parametrize("model", ["danb", "bernoulli", "normal", "none"])
def test_center_counts_torch_matches_models_exactly(model):
    rng = np.random.default_rng(3)
    x = rng.poisson(rng.gamma(0.5, 2.0, size=(40, 1)), size=(40, 500)).astype(np.float64)
    x[0] = 0  # all-zero gene: zero variance
    counts = torch.tensor(x)
    num_umi = counts.sum(dim=0) + torch.tensor(rng.integers(0, 50, 500), dtype=torch.float64)
    expected = _reference_centering(counts, num_umi, model)
    got = lac.center_counts_torch(counts, num_umi, model)
    assert torch.equal(counts, torch.tensor(x))  # not in place by default
    assert torch.equal(got, expected)
    # Row-chunked temporaries give the same values
    lac_chunk = lac._CENTER_CHUNK_ELEMS
    try:
        lac._CENTER_CHUNK_ELEMS = 3 * 500
        assert torch.equal(lac.center_counts_torch(counts, num_umi, model), expected)
    finally:
        lac._CENTER_CHUNK_ELEMS = lac_chunk

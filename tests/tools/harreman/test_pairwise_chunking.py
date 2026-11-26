"""Gene-chunked pairwise local correlation (4 GB budget by default) matches the single pass."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from scviva.tools.harreman.hotspot import local_autocorrelation as lac
from scviva.tools.harreman.hotspot import local_correlation as lco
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
    tiny = 4 * lac._CHUNK_VECTORS_PER_GENE * a.n_obs * 8 / 2**30  # ~4 genes per block
    for kwargs in ({"gene_chunk_size": 5}, {"chunk_memory_gb": tiny}):
        lco.compute_local_correlation(a, genes=genes, device="cpu", **kwargs)
        for k, v in ref.items():
            np.testing.assert_allclose(
                np.asarray(a.uns[k]), np.asarray(v), rtol=0, atol=1e-10, err_msg=f"{k} {kwargs}"
            )


def test_pairwise_default_is_budgeted():
    import inspect

    sig = inspect.signature(lco.compute_local_correlation)
    assert sig.parameters["chunk_memory_gb"].default == lac.DEFAULT_CHUNK_MEMORY_GB == 4.0
    assert sig.parameters["gene_chunk_size"].default is None


def test_pairwise_default_single_pass_for_small_data():
    a = _adata()
    lac.compute_local_autocorrelation(a, layer_key="counts", model="danb", device="cpu")
    genes = a.var_names[:17]
    lco.compute_local_correlation(a, genes=genes, device="cpu", chunk_memory_gb=None)
    ref = {k: np.asarray(a.uns[k]).copy() for k in ("lcs", "lc_zs")}
    lco.compute_local_correlation(a, genes=genes, device="cpu")
    for k, v in ref.items():
        np.testing.assert_array_equal(np.asarray(a.uns[k]), v)

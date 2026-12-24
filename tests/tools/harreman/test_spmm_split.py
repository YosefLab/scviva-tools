"""Sparse x dense products whose output would exceed 2**31 - 1 elements are split over columns.

torch's CPU CSR x dense kernel crashes (SIGSEGV) on such outputs; the real threshold needs
~17 GB of dense data, so these tests lower it and check the split path gives the same result.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from scviva.tools.harreman.hotspot import local_autocorrelation as lac
from scviva.tools.harreman.hotspot import local_correlation as lco
from scviva.tools.harreman.tools import knn


def test_spmm_split_matches_single_product(monkeypatch):
    rng = np.random.default_rng(0)
    w = sp.random(300, 300, density=0.05, random_state=0, format="csr")
    w_t = torch.sparse_csr_tensor(
        torch.tensor(w.indptr), torch.tensor(w.indices), torch.tensor(w.data), size=w.shape
    )
    x = torch.tensor(rng.normal(size=(37, 300)))
    ref = torch.sparse.mm(w_t, x.T)
    monkeypatch.setattr(lac, "_SPMM_MAX_OUTPUT_ELEMS", 300 * 4)  # 37 columns is above the limit
    monkeypatch.setattr(lac, "_SPMM_PIECE_ELEMS", 300 * 4)  # 4 columns per piece
    out = lac._spmm(w_t, x.T)
    assert out.shape == ref.shape
    # MKL may pick a different kernel for narrower pieces (seen on Intel Xeon: ~3e-15 apart),
    # so compare to round-off rather than bit-for-bit.
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-12)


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


@pytest.mark.parametrize("model", ["danb", "bernoulli"])
def test_hotspot_results_unchanged_by_split(monkeypatch, model):
    a, b = _adata(), _adata()
    lac.compute_local_autocorrelation(a, layer_key="counts", model=model, device="cpu")
    lco.compute_local_correlation(a, genes=a.var_names[:12], device="cpu")
    monkeypatch.setattr(lac, "_SPMM_MAX_OUTPUT_ELEMS", 400 * 3)  # force the split
    monkeypatch.setattr(lac, "_SPMM_PIECE_ELEMS", 400 * 3)  # 3-column pieces
    lac.compute_local_autocorrelation(b, layer_key="counts", model=model, device="cpu")
    lco.compute_local_correlation(b, genes=b.var_names[:12], device="cpu")
    ra, rb = a.uns["gene_autocorrelation_results"], b.uns["gene_autocorrelation_results"]
    np.testing.assert_allclose(rb["Z"].values, ra["Z"].values, rtol=0, atol=1e-10)
    np.testing.assert_allclose(b.uns["lc_zs"].values, a.uns["lc_zs"].values, rtol=0, atol=1e-10)


def test_spmm_splits_only_above_the_limit(monkeypatch):
    w = sp.random(50, 50, density=0.1, random_state=0, format="csr")
    w_t = torch.sparse_csr_tensor(
        torch.tensor(w.indptr), torch.tensor(w.indices), torch.tensor(w.data), size=w.shape
    )
    x = torch.ones(50, 10, dtype=torch.float64)
    calls = []
    real_mm = torch.sparse.mm
    monkeypatch.setattr(torch.sparse, "mm", lambda a, b: calls.append(b.shape[1]) or real_mm(a, b))
    monkeypatch.setattr(lac, "_SPMM_PIECE_ELEMS", 50 * 4)
    monkeypatch.setattr(lac, "_SPMM_MAX_OUTPUT_ELEMS", 50 * 10)  # at the limit: one call
    lac._spmm(w_t, x)
    assert calls == [10]
    calls.clear()
    monkeypatch.setattr(lac, "_SPMM_MAX_OUTPUT_ELEMS", 50 * 10 - 1)  # above: 4 + 4 + 2 columns
    lac._spmm(w_t, x)
    assert calls == [4, 4, 2]

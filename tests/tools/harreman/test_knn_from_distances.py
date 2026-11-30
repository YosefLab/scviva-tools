"""compute_neighbors_from_distances: COO assembly equals the previous lil_matrix construction
(explicit zero distances kept with and without ``sample_key``)."""

import itertools

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.sparse import csr_matrix

from scviva.tools.harreman.tools import knn


def _reference(adata, key, sample_key):
    """The previous implementation (lil_matrix), kept as the reference.

    One deliberate change: with ``sample_key`` the within-sample entries are now selected from
    the COO triplets instead of a ``lil_matrix`` block assignment, which silently dropped explicit
    zero distances (neighbours at identical coordinates) while the no-sample path kept them.
    """
    distances_raw = adata.obsp[key]
    distances_raw = (
        csr_matrix(distances_raw) if isinstance(distances_raw, np.ndarray) else distances_raw
    )
    n_cells = adata.shape[0]
    if sample_key is not None:
        coo = distances_raw.tocoo()
        s = adata.obs[sample_key].to_numpy()
        same = s[coo.row] == s[coo.col]
        distances = csr_matrix(
            (coo.data[same], (coo.row[same], coo.col[same])), shape=(n_cells, n_cells)
        ).tolil()  # explicit zeros kept
    else:
        distances = distances_raw.copy().tolil()
    if adata.uns.get("deconv_data", False) and "barcodes" in adata.obs:
        for _b, inds in adata.obs.groupby("barcodes").indices.items():
            if len(inds) <= 1:
                continue
            for i, j in itertools.permutations(inds, 2):
                distances[i, j] = adata.uns["spot_diameter"] / 2
    return distances.tocsr()


def _adata(n=120, seed=0, deconv=False):
    rng = np.random.default_rng(seed)
    d = sp.random(n, n, density=0.08, random_state=seed, format="csr") * 10
    d.setdiag(0)
    d = d.tocsr()
    d.data[:5] = 0.0  # explicit zeros
    obs = pd.DataFrame(
        {"sample": rng.choice(["a", "b", "c"], n)}, index=[f"c{i}" for i in range(n)]
    )
    a = ad.AnnData(X=sp.csr_matrix((n, 2)), obs=obs)
    a.obsp["dist_in"] = d
    if deconv:
        a.obs["barcodes"] = [f"spot{i // 3}" for i in range(n)]
        a.uns["deconv_data"] = True
        a.uns["spot_diameter"] = 55.0
    return a


@pytest.mark.parametrize("sample_key", [None, "sample"])
@pytest.mark.parametrize("deconv", [False, True])
def test_from_distances_matches_lil_reference(sample_key, deconv):
    a = _adata(deconv=deconv)
    ref = _reference(a, "dist_in", sample_key)
    knn.compute_neighbors_from_distances(a, "dist_in", sample_key=sample_key)
    got = sp.csr_matrix(a.obsp["distances"])
    ref = sp.csr_matrix(ref)
    ref.sum_duplicates()
    got.sum_duplicates()
    assert got.dtype == ref.dtype
    assert np.array_equal(got.indptr, ref.indptr)
    assert np.array_equal(got.indices, ref.indices)
    assert np.array_equal(got.data, ref.data)

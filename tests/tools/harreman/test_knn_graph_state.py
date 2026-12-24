"""compute_knn_graph state handling and the get_non_redundant_weights cache."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scviva.tools.harreman.tools import knn


def _adata(n=60, seed=0):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame(
        {"sample": np.repeat(["a", "b"], n // 2), "barcodes": [f"spot{i // 3}" for i in range(n)]},
        index=[f"c{i}" for i in range(n)],
    )
    return ad.AnnData(
        X=sp.csr_matrix((n, 2)), obs=obs, obsm={"spatial": rng.uniform(0, 100, (n, 2))}
    )


# ── get_non_redundant_weights cache ───────────────────────────────────────────


def _weights_adata():
    w = sp.random(30, 30, density=0.2, format="csr", random_state=0)
    w.setdiag(0)
    w.eliminate_zeros()
    a = ad.AnnData(np.zeros((30, 2)))
    a.obsp["weights"] = w
    return a


def test_non_redundant_cache_hit_is_read_only():
    a = _weights_adata()
    first = knn.get_non_redundant_weights(a)
    assert knn.get_non_redundant_weights(a) is first
    expected = knn.make_weights_non_redundant(a.obsp["weights"]).toarray()
    np.testing.assert_array_equal(first.toarray(), expected)
    for arr in (first.data, first.indices, first.indptr):
        assert not arr.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        first.data[0] = 1.0


@pytest.mark.parametrize("edit", ["reverse_data", "move_entries", "scale"])
def test_non_redundant_cache_invalidated_by_in_place_edit(edit):
    a = _weights_adata()
    w = a.obsp["weights"]
    stale = knn.get_non_redundant_weights(a).toarray()
    if edit == "reverse_data":  # same multiset of values: sums are unchanged
        w.data[:] = w.data[::-1].copy()
    elif edit == "move_entries":  # same data and indices, rows shifted via indptr only
        row0 = w.indptr[1] - w.indptr[0]
        assert row0 > 0
        w.indptr[1:-1] -= row0
        w.indptr[0] = 0
    else:
        w.data *= 2.0
    assert a.obsp["weights"] is w
    got = knn.get_non_redundant_weights(a).toarray()
    np.testing.assert_array_equal(got, knn.make_weights_non_redundant(w).toarray())
    assert not np.array_equal(got, stale)


def test_non_redundant_cache_replaced_weights():
    a = _weights_adata()
    old = knn.get_non_redundant_weights(a)
    new = sp.random(30, 30, density=0.1, format="csr", random_state=1)
    a.obsp["weights"] = new
    got = knn.get_non_redundant_weights(a)
    assert got is not old
    np.testing.assert_array_equal(got.toarray(), knn.make_weights_non_redundant(new).toarray())


# ── compute_knn_graph state ───────────────────────────────────────────────────


def test_sample_key_cleared_when_not_given():
    a = _adata()
    knn.compute_knn_graph(
        a, compute_neighbors_on_key="spatial", n_neighbors=5, sample_key="sample", use_gpu=False
    )
    assert a.uns["sample_key"] == "sample"
    knn.compute_knn_graph(a, compute_neighbors_on_key="spatial", n_neighbors=5, use_gpu=False)
    assert "sample_key" not in a.uns


def test_weights_not_recomputed_from_stale_distances():
    a = _adata()
    # a pre-existing obsp["distances"] (e.g. sc.pp.neighbors) and weights from elsewhere
    a.obsp["distances"] = sp.random(60, 60, density=0.5, format="csr", random_state=0)
    sentinel = sp.identity(60, format="csr")
    a.obsp["weights"] = sentinel
    # no input to build a graph from: raises, rather than reusing obsp["distances"]
    with pytest.raises(ValueError, match="compute_neighbors_on_key"):
        knn.compute_knn_graph(a, n_neighbors=5, use_gpu=False)
    assert a.obsp["weights"] is sentinel


@pytest.mark.parametrize(
    "kwargs",
    [
        {"distances_obsp_key": "not_there"},
        {"compute_neighbors_on_key": "spatial", "algorithm": "annoy"},
        {},
    ],
    ids=["missing_distances", "bad_algorithm", "no_input"],
)
def test_failed_call_keeps_sample_key(kwargs):
    # the per-sample graph stays, so its sample key must stay with it
    a = _adata()
    knn.compute_knn_graph(
        a, compute_neighbors_on_key="spatial", n_neighbors=5, sample_key="sample", use_gpu=False
    )
    weights = a.obsp["weights"]
    with pytest.raises((KeyError, ValueError)):
        knn.compute_knn_graph(a, n_neighbors=5, use_gpu=False, **kwargs)
    assert a.uns["sample_key"] == "sample"
    assert a.obsp["weights"] is weights


def test_missing_distances_obsp_key_raises():
    with pytest.raises(KeyError, match="not_there"):
        knn.compute_knn_graph(_adata(), distances_obsp_key="not_there", n_neighbors=5)


def _deconv_adata():
    # 3 cells per spot, jittered around well-separated spot centres: intra-spot pairs are
    # kNN neighbours at a small positive distance
    a = _adata()
    rng = np.random.default_rng(1)
    centres = np.repeat(np.arange(20)[:, None] * 100.0, 3, axis=0) * [1, 0]
    a.obsm["spatial"] = centres + rng.uniform(0, 1, (60, 2))
    a.uns["deconv_data"] = True
    a.uns["spot_diameter"] = 55.0
    return a


def test_intra_spot_distances_overwrite_in_both_builders():
    # an intra-spot distance is replaced by spot_diameter / 2, not added to
    a = _deconv_adata()
    knn.compute_neighbors(a, compute_neighbors_on_key="spatial", n_neighbors=5, use_gpu=False)
    d = sp.csr_matrix(a.obsp["distances"])
    for spot in range(20):
        i, j = 3 * spot, 3 * spot + 1
        assert d[i, j] == 27.5
        assert d[j, i] == 27.5
    b = _deconv_adata()
    b.obsp["full"] = sp.csr_matrix(
        np.linalg.norm(b.obsm["spatial"][:, None] - b.obsm["spatial"][None], axis=-1)
    )
    knn.compute_neighbors_from_distances(b, "full")
    db = sp.csr_matrix(b.obsp["distances"])
    for spot in range(20):
        assert db[3 * spot, 3 * spot + 1] == 27.5


def _coincident_deconv_adata(seed=0):
    """Spots on a line, 1-4 cell types per spot at the spot's exact coordinates."""
    rng = np.random.default_rng(seed)
    rows = [
        (f"s{s}", f"t{ct}", s * 100.0)
        for s in range(30)
        for ct in rng.choice(4, rng.integers(1, 5), replace=False)
    ]
    obs = pd.DataFrame(rows, columns=["barcodes", "ct", "x"])
    obs.index = [f"{b}_{c}" for b, c, _ in rows]
    a = ad.AnnData(
        X=sp.csr_matrix((len(obs), 2)),
        obs=obs[["barcodes", "ct"]],
        obsm={"spatial": np.c_[obs["x"].to_numpy(), np.zeros(len(obs))]},
    )
    a.uns.update({"deconv_data": True, "spot_diameter": 55.0})
    return a


@pytest.mark.parametrize("intra", [True, False])
def test_deconv_graph_searches_neighbouring_spots(intra):
    # observations at the same coordinates must not use up the kNN slots: every observation is
    # connected to all observations of its n_neighbors nearest spots
    a = _coincident_deconv_adata()
    knn.compute_knn_graph(
        a, compute_neighbors_on_key="spatial", n_neighbors=2, use_gpu=False, intra_spot_edges=intra
    )
    d = a.obsp["distances"].tocoo()
    b = a.obs["barcodes"].to_numpy()
    same = b[d.row] == b[d.col]
    nbr = pd.DataFrame({"r": d.row[~same], "s": b[d.col[~same]]}).groupby("r")["s"].nunique()
    assert (nbr.reindex(range(a.n_obs), fill_value=0) == 2).all()
    sizes = pd.Series(b).value_counts()
    deg = pd.DataFrame({"r": d.row[~same], "s": b[d.col[~same]]}).groupby("r").size()
    expect = [
        sizes[nbrs].sum()
        for nbrs in pd.DataFrame({"r": d.row[~same], "s": b[d.col[~same]]})
        .groupby("r")["s"]
        .unique()
    ]
    assert (deg.to_numpy() == np.array(expect)).all()
    assert set(np.unique(d.data[~same])) <= {100.0, 200.0}
    assert a.uns["intra_spot_edges"] is intra
    if intra:
        assert same.sum() == sum(n * (n - 1) for n in sizes)
        assert (d.data[same] == 27.5).all()
    else:
        assert same.sum() == 0
    assert (a.obsp["weights"].diagonal() == 0).all()


def test_from_distances_can_drop_intra_spot_entries():
    b = _deconv_adata()
    b.obsp["full"] = sp.csr_matrix(
        np.linalg.norm(b.obsm["spatial"][:, None] - b.obsm["spatial"][None], axis=-1)
    )
    knn.compute_neighbors_from_distances(b, "full", intra_spot_edges=False)
    d = b.obsp["distances"].tocoo()
    bc = b.obs["barcodes"].to_numpy()
    assert not (bc[d.row] == bc[d.col]).any()

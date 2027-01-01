"""DestVI -> deconvolved AnnData with posterior draws -> combined cell type-aware test."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from scvi.data import synthetic_iid
from scvi.model import CondSCVI

import scviva.tools.harreman as harreman
from scviva.model import DestVI
from scviva.tools.harreman.preprocessing import proportion_thresholds
from scviva.tools.harreman.tools.cell_communication import rubin_z

N_DRAWS = 3
M = 60


@pytest.fixture(scope="module")
def destvi():
    sc_adata = synthetic_iid(n_labels=3, n_genes=30)
    sc_adata.layers["counts"] = sc_adata.X.copy()
    st = synthetic_iid(n_labels=3, n_genes=30, n_batches=1, batch_size=400)
    st.layers["counts"] = st.X.copy()
    side = int(np.ceil(np.sqrt(st.n_obs)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    st.obsm["spatial"] = (np.c_[gx.ravel(), gy.ravel()] * 100.0)[: st.n_obs]
    st.obs["sample"] = np.where(st.obsm["spatial"][:, 0] < side * 50, "a", "b")
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=2)
    DestVI.setup_anndata(st, layer="counts")
    model = DestVI.from_rna_model(st, sc_model, n_latent_amortization=4)
    model.train(max_epochs=2)
    return st, model


@pytest.fixture(scope="module")
def deconv(destvi):
    st, model = destvi
    return harreman.pp.setup_deconv_adata_from_destvi(
        st,
        model,
        compute_neighbors_on_key="spatial",
        cell_type_key="ct",
        sample_key="sample",
        n_samples=N_DRAWS,
        proportion_threshold=0.2,
        spot_diameter=55.0,
        seed=0,
    )


def test_destvi_to_harreman(destvi, deconv):
    st, model = destvi
    settings = {
        "cell_type_key": "ct",
        "sample_key": "sample",
        "n_samples": N_DRAWS,
        "proportion_threshold": 0.2,
        "spot_diameter": 55.0,
    }
    for kwargs in ({}, {"adata": st}):
        out = model.to_harreman("spatial", **settings, **kwargs)
        assert out.obs.equals(deconv.obs)
        for layer in ("posterior_mean", "posterior_draw_0"):
            np.testing.assert_array_equal(
                out.layers[layer].toarray(), deconv.layers[layer].toarray()
            )


def test_deconv_adata_structure(destvi, deconv):
    st, model = destvi
    assert deconv.uns["deconv_data"]
    assert deconv.uns["barcode_key"] == "barcodes"
    layers = deconv.uns["deconv_posterior"]["layers"]
    assert layers == [f"posterior_draw_{d}" for d in range(N_DRAWS)]
    # one observation per (spot, cell type) above the threshold, same set in every layer
    assert not deconv.obs[["barcodes", "ct"]].duplicated().any()
    assert (deconv.obs["proportion"] > 0.2).all()
    assert set(deconv.obs["barcodes"]) <= set(st.obs_names)
    np.testing.assert_allclose(
        deconv.obsm["spatial"], st[deconv.obs["barcodes"].to_numpy()].obsm["spatial"]
    )
    assert (deconv.obs["sample"].to_numpy() == st.obs.loc[deconv.obs["barcodes"], "sample"]).all()
    np.testing.assert_allclose(deconv.X.toarray(), deconv.layers["posterior_mean"].toarray())
    x = st.layers["counts"]
    x = x.toarray() if sp.issparse(x) else np.asarray(x)
    spot_pos = st.obs_names.get_indexer(deconv.obs["barcodes"])
    for layer in layers:
        draw = deconv.layers[layer].toarray()
        assert np.array_equal(draw, np.round(draw))
        # the retained cell types of a spot never get more than the spot's counts
        per_spot = pd.DataFrame(draw).groupby(spot_pos).sum()
        assert (per_spot.to_numpy() <= x[per_spot.index.to_numpy()] + 1e-6).all()
    assert not np.array_equal(
        deconv.layers[layers[0]].toarray(), deconv.layers[layers[1]].toarray()
    )


def test_draws_reproducible_with_seed(destvi):
    st, model = destvi
    kw = {"compute_neighbors_on_key": "spatial", "n_samples": 2, "proportion_threshold": 0.2}
    a = harreman.pp.setup_deconv_adata_from_destvi(st, model, seed=7, **kw)
    b = harreman.pp.setup_deconv_adata_from_destvi(st, model, seed=7, **kw)
    for layer in a.uns["deconv_posterior"]["layers"]:
        assert (a.layers[layer] != b.layers[layer]).nnz == 0


def test_proportion_thresholds():
    props = pd.DataFrame({"A": [0.1, 0.3, 0.5], "B": [0.0, 0.0, 0.6]})
    assert proportion_thresholds(props) == {"A": 0.05, "B": 0.05}
    th = proportion_thresholds(props, "mean_std")
    assert th["A"] == pytest.approx(props["A"].mean() + props["A"].std())
    assert proportion_thresholds(props, 0.25) == {"A": 0.25, "B": 0.25}
    assert proportion_thresholds(props, None) == {"A": 0.0, "B": 0.0}
    with pytest.raises(ValueError, match="No proportion threshold"):
        proportion_thresholds(props, {"A": 0.1})


def _prepare(deconv):
    a = deconv.copy()
    harreman.tl.compute_knn_graph(
        a, compute_neighbors_on_key="spatial", n_neighbors=4, sample_key="sample", use_gpu=False
    )
    genes = list(a.var_names)
    pairs = [(genes[i], genes[i + 1]) for i in range(0, 10, 2)] + [(genes[12], genes[12])]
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


def test_posterior_analysis_end_to_end(deconv):
    a = _prepare(deconv)
    harreman.tl.compute_ct_cell_communication_posterior(
        a, cell_type_key="ct", M=M, device=torch.device("cpu")
    )
    res = a.uns["ct_ccc_results"]
    for level, table in (("gp", "cell_com_df_gp"), ("m", "cell_com_df_m")):
        v = res["np"][level]
        assert v["pval_draws"].shape[0] == N_DRAWS
        for key in ("pval", "pval_rubin", "pval_mean_statistic"):
            assert np.nanmin(v[key]) >= 0
            assert np.nanmax(v[key]) <= 1
        df = res[table]
        for col in (
            "pval_np",
            "FDR_np",
            "pval_np_rubin",
            "pval_np_mean_statistic",
            "frac_draws_sig",
        ):
            assert col in df
            assert df[col].notna().all()
        np.testing.assert_allclose(df["pval_np"], df["pval_np_rubin"])
    assert a.uns["ct_ccc_posterior"]["layers"] == a.uns["deconv_posterior"]["layers"]


def test_identical_draws_reduce_to_one_run(deconv):
    a = _prepare(deconv)
    kw = {"cell_type_key": "ct", "M": M, "device": torch.device("cpu")}
    harreman.tl.compute_ct_cell_communication(
        a, layer_key_np_test="posterior_mean", test="non-parametric", **kw
    )
    single = a.uns["ct_ccc_results"]["np"]["gp"]
    p_single, perm = single["pval"].copy(), single["perm_cs"].copy()
    est = single["cs"] - perm.mean(-1)
    harreman.tl.compute_ct_cell_communication_posterior(
        a, layers=["posterior_mean"] * 3, combine="mean_statistic", **kw
    )
    v = a.uns["ct_ccc_results"]["np"]["gp"]
    np.testing.assert_allclose(v["pval_mean_statistic"], p_single)  # same permutations
    np.testing.assert_allclose(v["pval"], p_single)
    z = np.where(perm.var(-1, ddof=1) > 0, est / np.sqrt(perm.var(-1, ddof=1)), 0.0)
    np.testing.assert_allclose(v["z_rubin"], z, atol=1e-10)  # no between-draw variance


def test_rubin_z():
    est = np.array([[1.0], [1.0]])
    assert rubin_z(est, np.array([[4.0], [4.0]]))[0] == pytest.approx(0.5)
    spread = np.array([[0.0], [2.0]])  # same mean, between-draw variance 2
    assert rubin_z(spread, np.array([[4.0], [4.0]]))[0] == pytest.approx(1 / np.sqrt(4 + 1.5 * 2))
    assert rubin_z(np.zeros((3, 1)), np.zeros((3, 1)))[0] == 0.0


def test_posterior_validations(deconv):
    a = _prepare(deconv)
    with pytest.raises(ValueError, match="layer_key"):
        harreman.tl.compute_ct_cell_communication_posterior(a, layer_key_np_test="x")
    with pytest.raises(ValueError, match="combine"):
        harreman.tl.compute_ct_cell_communication_posterior(a, combine="median")
    b = a.copy()
    del b.uns["deconv_posterior"]
    with pytest.raises(ValueError, match="No posterior layers"):
        harreman.tl.compute_ct_cell_communication_posterior(b)

"""Cell type-agnostic communication over posterior draws, combined (Rubin / mean statistic)."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from anndata import AnnData

import scviva.tools.harreman as harreman

N_DRAWS = 3
M = 60


@pytest.fixture(scope="module")
def corrected():
    """Counts on a grid with binomially thinned draws, stored as the DestVI setup does."""
    rng = np.random.default_rng(0)
    n_obs, n_genes = 300, 20
    counts = rng.poisson(3.0, size=(n_obs, n_genes)).astype(np.float32)
    side = int(np.ceil(np.sqrt(n_obs)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    xy = (np.c_[gx.ravel(), gy.ravel()] * 10.0)[:n_obs]
    adata = AnnData(sp.csr_matrix(counts * 0.7))
    adata.var_names = [f"g{i}" for i in range(n_genes)]
    adata.obsm["spatial"] = xy
    adata.obs["sample"] = np.where(xy[:, 0] < side * 5, "a", "b")
    adata.obs["ct"] = pd.Categorical([f"t{c}" for c in rng.integers(0, 3, n_obs)])
    adata.layers["posterior_mean"] = adata.X.copy()
    layers = []
    for d in range(N_DRAWS):
        layers.append(f"posterior_draw_{d}")
        adata.layers[layers[-1]] = sp.csr_matrix(rng.binomial(counts.astype(int), 0.7))
    adata.uns["deconv_posterior"] = {"layers": layers, "mean_layer": "posterior_mean"}
    return adata


def _prepare(corrected):
    a = corrected.copy()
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


def test_store_permutations_reproduces_pvalues(corrected):
    a = _prepare(corrected)
    harreman.tl.compute_cell_communication(
        a,
        layer_key_np_test="posterior_mean",
        test="non-parametric",
        M=M,
        device=torch.device("cpu"),
        store_permutations=True,
    )
    for level in ("gp", "m"):
        r = a.uns["ccc_results"]["np"][level]
        cs = r["cs"]
        p = [((r[f"perm_cs_{s}"] > cs[:, None]).sum(1) + 1) / (M + 1) for s in ("a", "b")]
        np.testing.assert_allclose(np.maximum(*p), r["pval"], rtol=1e-6)
    harreman.tl.compute_cell_communication(
        a, layer_key_np_test="posterior_mean", test="non-parametric", M=M, device="cpu"
    )
    assert "perm_cs_a" not in a.uns["ccc_results"]["np"]["gp"]


def test_cell_communication_posterior_end_to_end(corrected):
    a = _prepare(corrected)
    harreman.tl.compute_cell_communication_posterior(a, M=M, device=torch.device("cpu"))
    res = a.uns["ccc_results"]
    for level in ("gp", "m"):
        v = res["np"][level]
        assert v["pval_draws"].shape[0] == N_DRAWS
        for key in ("pval", "pval_rubin", "pval_mean_statistic", "FDR"):
            assert np.nanmin(v[key]) >= 0
            assert np.nanmax(v[key]) <= 1
        df = res[f"cell_com_df_{level}"]
        for col in ("pval_np", "FDR_np", "pval_np_rubin", "pval_np_mean_statistic"):
            assert df[col].notna().all()
        np.testing.assert_allclose(df["pval_np"], df["pval_np_rubin"])
        assert "perm_cs_a" not in v
    assert a.uns["ccc_posterior"]["layers"] == a.uns["deconv_posterior"]["layers"]
    assert a.uns["layer_key_np_test"] == "posterior_mean"


def test_cell_communication_posterior_parametric(corrected):
    a = _prepare(corrected)
    harreman.tl.compute_cell_communication_posterior(
        a, test="both", model="danb", M=M, device=torch.device("cpu")
    )
    res = a.uns["ccc_results"]
    for level in ("gp", "m"):
        assert np.isfinite(res["p"][level]["Z"]).all()
    assert {"Z", "Z_pval", "Z_FDR", "pval_np"} <= set(res["cell_com_df_gp"].columns)


def test_identical_draws_reduce_to_one_run(corrected):
    a = _prepare(corrected)
    kw = {"M": M, "device": torch.device("cpu")}
    harreman.tl.compute_cell_communication(
        a,
        layer_key_np_test="posterior_mean",
        test="non-parametric",
        store_permutations=True,
        **kw,
    )
    single = {k: np.array(v) for k, v in a.uns["ccc_results"]["np"]["gp"].items()}
    harreman.tl.compute_cell_communication_posterior(
        a, layers=["posterior_mean"] * 3, combine="mean_statistic", **kw
    )
    v = a.uns["ccc_results"]["np"]["gp"]
    np.testing.assert_allclose(v["pval_mean_statistic"], single["pval"], rtol=1e-6)
    np.testing.assert_allclose(v["pval"], single["pval"], rtol=1e-6)
    zs = []
    for s in ("a", "b"):
        perm = single[f"perm_cs_{s}"].astype(np.float64)
        var = perm.var(-1, ddof=1)
        est = single["cs"] - perm.mean(-1)
        zs.append(np.where(var > 0, est / np.sqrt(np.where(var > 0, var, 1.0)), 0.0))
    np.testing.assert_allclose(v["z_rubin"], np.minimum(*zs), rtol=1e-5, atol=1e-8)


def test_ct_posterior_reads_default_layers(corrected):
    a = _prepare(corrected)
    harreman.tl.compute_ct_cell_communication_posterior(
        a, cell_type_key="ct", M=M, device=torch.device("cpu")
    )
    assert a.uns["ct_ccc_posterior"]["layers"] == a.uns["deconv_posterior"]["layers"]
    assert a.uns["layer_key_np_test"] == "posterior_mean"


def test_cell_communication_posterior_validations(corrected):
    a = _prepare(corrected)
    with pytest.raises(ValueError, match="store_permutations"):
        harreman.tl.compute_cell_communication_posterior(a, store_permutations=False)
    with pytest.raises(ValueError, match="combine"):
        harreman.tl.compute_cell_communication_posterior(a, combine="median")
    b = a.copy()
    del b.uns["deconv_posterior"]
    with pytest.raises(ValueError, match="No posterior layers"):
        harreman.tl.compute_cell_communication_posterior(b)

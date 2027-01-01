"""Per-group (per cell type) VISION signature autocorrelation, and DestVI inputs."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from scvi.data import synthetic_iid
from scvi.model import CondSCVI

import scviva.tools.vision as vision
from scviva.model import DestVI

N_GENES = 40
SPATIAL_GENES = [f"g{i}" for i in range(8)]
RANDOM_GENES = [f"g{i}" for i in range(8, 16)]


@pytest.fixture(scope="module")
def grid_adata():
    """Two groups on a grid. In group "A", genes g0-g7 follow a spatial gradient; in "B" all
    genes are noise. A covariate "comp_B" tracks A's gradient (leakage)."""
    rng = np.random.default_rng(0)
    side = 20
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    coords = np.c_[gx.ravel(), gy.ravel()].astype(float)
    n = len(coords)
    groups = np.where(rng.random(n) < 0.5, "A", "B")
    lam = rng.gamma(5.0, 1.0, size=(n, N_GENES))
    gradient = coords[:, 0] / side
    lam[np.ix_(groups == "A", np.arange(8))] *= np.exp(3 * gradient[groups == "A"])[:, None]
    counts = rng.poisson(lam).astype(np.float32)
    x = counts / counts.sum(1, keepdims=True) * 1e4
    adata = ad.AnnData(
        X=sp.csr_matrix(x),
        obs=pd.DataFrame({"ct": pd.Categorical(groups)}, index=[f"o{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(N_GENES)]),
    )
    adata.layers["copy"] = adata.X.copy()
    adata.obsm["spatial"] = coords
    adata.obsm["props"] = pd.DataFrame(
        {"A": rng.random(n), "B": gradient + 0.05 * rng.normal(size=n), "C": rng.random(n)},
        index=adata.obs_names,
    )
    adata.obsm["latent"] = np.c_[gradient, rng.random(n)]
    vision.load_signatures(adata, dicts=[{"SPATIAL": SPATIAL_GENES, "RANDOM": RANDOM_GENES}])
    return adata


@pytest.fixture(scope="module")
def grid_results(grid_adata):
    return vision.compute_signatures_per_group(
        grid_adata,
        "ct",
        compute_neighbors_on_key="spatial",
        num_neighbors=8,
        leakage_obsm_key="props",
        numeric_obsm_key="latent",
        device="cpu",
    )


def test_per_group_finds_group_specific_signal(grid_results):
    sig = grid_results[grid_results["kind"] == "signature"].set_index(["group", "variable"])
    assert sig.loc[("A", "SPATIAL"), "fdr"] < 0.01
    assert sig.loc[("A", "SPATIAL"), "c_prime"] > sig.loc[("A", "RANDOM"), "c_prime"]
    assert sig.loc[("B", "SPATIAL"), "pvals"] > 0.01
    assert sig.loc[("A", "RANDOM"), "pvals"] > 0.01
    assert set(grid_results["group"]) == {"A", "B"}
    assert (grid_results["layer"] == "X").all()
    assert {"fdr", "fdr_group", "n_obs", "n_neighbors"} <= set(grid_results.columns)


def test_per_group_leakage_excludes_own_group(grid_results):
    sig = grid_results[grid_results["kind"] == "signature"].set_index(["group", "variable"])
    # A's spatial signature tracks covariate "B"; the column named after the group is never used
    assert sig.loc[("A", "SPATIAL"), "leakage_with"] == "B"
    assert sig.loc[("A", "SPATIAL"), "leakage_r"] > 0.5
    assert sig.loc[("B", "SPATIAL"), "leakage_with"] != "B"


def test_per_group_numeric_obsm(grid_results):
    num = grid_results[grid_results["kind"] == "latent"].set_index(["group", "variable"])
    assert set(num.index.get_level_values("variable")) == {"latent_0", "latent_1"}
    assert num.loc[("A", "latent_0"), "pvals"] < 0.01
    assert num.loc[("A", "latent_1"), "pvals"] > 0.01


def test_per_group_layers_and_summary(grid_adata, grid_results):
    res = vision.compute_signatures_per_group(
        grid_adata,
        "ct",
        norm_data_key=[None, "copy"],
        num_neighbors=8,
        groups=["A"],
        device="cpu",
    )
    assert set(res["layer"]) == {"X", "copy"}
    by_layer = res.pivot_table(index="variable", columns="layer", values="c_prime")
    np.testing.assert_allclose(by_layer["X"], by_layer["copy"])
    ref = grid_results.query("group == 'A' and kind == 'signature'").set_index("variable")
    np.testing.assert_allclose(by_layer["X"], ref.loc[by_layer.index, "c_prime"])
    summary = vision.summarize_layers(res)
    assert (summary["n_layers"] == 2).all()
    row = summary.set_index("variable").loc["SPATIAL"]
    assert row["frac_significant"] == 1.0
    assert row["c_prime_sd"] == pytest.approx(0.0, abs=1e-12)


def test_per_group_min_obs_and_errors(grid_adata):
    with pytest.raises(ValueError, match="min_obs"):
        vision.compute_signatures_per_group(grid_adata, "ct", min_obs=10_000, device="cpu")
    with pytest.raises(KeyError):
        vision.compute_signatures_per_group(grid_adata, "missing", device="cpu")
    with pytest.raises(KeyError):
        vision.compute_signatures_per_group(grid_adata, "ct", norm_data_key="nope", device="cpu")


@pytest.fixture(scope="module")
def destvi_models():
    sc_adata = synthetic_iid(n_labels=3, n_genes=30)
    sc_adata.layers["counts"] = sc_adata.X.copy()
    st = synthetic_iid(n_labels=3, n_genes=30, n_batches=1, batch_size=400)
    st.layers["counts"] = st.X.copy()
    side = int(np.ceil(np.sqrt(st.n_obs)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    st.obsm["spatial"] = (np.c_[gx.ravel(), gy.ravel()] * 100.0)[: st.n_obs]
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=2)
    DestVI.setup_anndata(st, layer="counts")
    amortized = DestVI.from_rna_model(st, sc_model, n_latent_amortization=4)
    amortized.train(max_epochs=2)
    fixed = DestVI.from_rna_model(st, sc_model, amortization="none", prior_mode="normal")
    fixed.train(max_epochs=2)
    return st, amortized, fixed


def _setup(st, model, **kwargs):
    return vision.setup_adata_from_destvi(
        st, model, compute_neighbors_on_key="spatial", cell_type_key="ct", **kwargs
    )


@pytest.fixture(scope="module")
def vision_destvi(destvi_models):
    st, model, _ = destvi_models
    return _setup(st, model, n_samples=2)


def test_setup_adata_from_destvi_structure(destvi_models, vision_destvi):
    st, model, _ = destvi_models
    out = vision_destvi
    meta = out.uns["vision_destvi"]
    assert meta["draw_layers"] == ["attributed_draw_0", "attributed_draw_1"]
    # anndata >= 0.13 also lists X under the key None
    layers = {key for key in out.layers if key is not None}
    assert layers == {"scale", "attributed", "attributed_draw_0", "attributed_draw_1"}
    assert "deconv_posterior" not in out.uns
    assert list(out.var_names) == list(model.adata.var_names)
    assert not out.obs[["barcodes", "ct"]].duplicated().any()
    assert (out.obs["proportion"] > 0.05).all()
    for layer in layers:
        totals = np.asarray(out.layers[layer].sum(1)).ravel()
        assert np.allclose(totals[totals > 0], 1e4, rtol=1e-4)
    spot_pos = st.obs_names.get_indexer(out.obs["barcodes"])
    np.testing.assert_allclose(out.obsm["spatial"], st.obsm["spatial"][spot_pos])
    assert out.obsm["gamma"].shape == (out.n_obs, model.module.n_latent)
    assert list(out.obsm["proportions"].columns) == list(model.cell_type_mapping)
    np.testing.assert_allclose(out.obsm["proportions"].sum(1), 1.0, rtol=1e-5)
    # the observation's own proportion is the one used for the threshold (renormalized)
    own = out.obsm["proportions"].to_numpy()[np.arange(out.n_obs), out.obs["ct"].cat.codes]
    assert np.corrcoef(own, out.obs["proportion"])[0, 1] > 0.99


def test_destvi_to_vision(destvi_models, vision_destvi):
    st, model, _ = destvi_models
    for kwargs in ({}, {"adata": st}):
        out = model.to_vision("spatial", cell_type_key="ct", **kwargs)
        assert out.obs.equals(vision_destvi.obs)
        np.testing.assert_array_equal(
            out.layers["scale"].toarray(), vision_destvi.layers["scale"].toarray()
        )
        np.testing.assert_array_equal(out.X.toarray(), vision_destvi.X.toarray())


def test_setup_adata_from_destvi_deterministic(destvi_models, vision_destvi):
    st, model, _ = destvi_models
    again = _setup(st, model, n_samples=0)
    for key in ("scale", "attributed"):
        np.testing.assert_array_equal(
            again.layers[key].toarray(), vision_destvi.layers[key].toarray()
        )
    np.testing.assert_array_equal(again.obsm["gamma"], vision_destvi.obsm["gamma"])
    np.testing.assert_array_equal(
        again.obsm["proportions"].to_numpy(), vision_destvi.obsm["proportions"].to_numpy()
    )


def test_setup_adata_from_destvi_matches_accessors(destvi_models):
    # Without amortization the model accessors are deterministic and must agree.
    st, _, model = destvi_models
    out = _setup(st, model, genes=list(st.var_names[5:25]))
    spot_pos = st.obs_names.get_indexer(out.obs["barcodes"])
    gamma = model.get_gamma()
    # The generative model mixes cell types with softmax(V) (get_proportions uses softplus(V)
    # without amortization); the proportions are those of the generative model.
    v = torch.softmax(model.module.V.detach().cpu(), dim=0).T.numpy()[
        :, : len(model.cell_type_mapping)
    ]
    props = v / v.sum(1, keepdims=True)
    np.testing.assert_allclose(out.obsm["proportions"].to_numpy(), props[spot_pos], rtol=1e-5)
    for ct in out.obs["ct"].cat.categories:
        rows = np.flatnonzero(out.obs["ct"].to_numpy() == ct)
        if len(rows) == 0:
            continue
        np.testing.assert_allclose(
            out.obsm["gamma"][rows], gamma[ct].to_numpy()[spot_pos[rows]], rtol=1e-5, atol=1e-6
        )
        scale = model.get_scale_for_ct(ct)[list(out.var_names)].to_numpy()[spot_pos[rows]]
        expected = scale / scale.sum(1, keepdims=True) * 1e4
        np.testing.assert_allclose(
            out.layers["scale"][rows].toarray(), expected, rtol=1e-4, atol=1e-3
        )


def test_destvi_per_cell_type_end_to_end(vision_destvi):
    out = vision_destvi
    vision.load_signatures(
        out,
        dicts=[{"S1": list(out.var_names[:6]), "S2": list(out.var_names[6:12])}],
    )
    meta = out.uns["vision_destvi"]
    res = vision.compute_signatures_per_group(
        out,
        "ct",
        norm_data_key=["scale", meta["mean_layer"], *meta["draw_layers"]],
        leakage_obsm_key="proportions",
        numeric_obsm_key="gamma",
        min_obs=10,
        device="cpu",
    )
    sig = res[res["kind"] == "signature"]
    assert set(sig["layer"]) == {"scale", "attributed", "attributed_draw_0", "attributed_draw_1"}
    assert sig["pvals"].between(0, 1).all()
    assert (sig["leakage_with"] != sig["group"]).all()
    assert (res.loc[res["kind"] == "gamma", "layer"] == "scale").all()
    summary = vision.summarize_layers(sig)
    assert (summary["n_layers"] == 4).all()


def test_knn_weights_by_sample_block_diagonal():
    from scviva.tools.vision.tools.per_group import _knn_weights_by_sample

    rng = np.random.default_rng(1)
    coords = rng.random((60, 2))  # two samples in the same coordinate frame
    samples = np.repeat(["s1", "s2"], 30)
    w = _knn_weights_by_sample(coords, samples, k=5, exact=True).tocoo()
    assert (samples[w.row] == samples[w.col]).all()
    np.testing.assert_allclose(np.asarray(w.tocsr().sum(1)).ravel(), 1.0)
    assert np.all(np.diff(w.tocsr().indptr) == 5)


def test_per_group_sample_key(grid_adata):
    adata = grid_adata.copy()
    sig_cols = list(adata.varm["signatures"].columns)
    adata.obs["section"] = np.where(np.arange(adata.n_obs) % 2 == 0, "s1", "s2")
    adata.obs.loc[adata.obs_names[(adata.obs["ct"] == "A").to_numpy()][:1], "section"] = "lone"
    res = vision.compute_signatures_per_group(
        adata,
        "ct",
        sample_key="section",
        num_neighbors=8,
        leakage_obsm_key="props",
        device="cpu",
    )
    sig = res[res["kind"] == "signature"].set_index(["group", "variable"])
    n_a = int((adata.obs["ct"] == "A").sum())
    assert sig.loc[("A", "SPATIAL"), "n_obs"] == n_a - 1  # the lone observation is left out
    assert sig.loc[("A", "SPATIAL"), "fdr"] < 0.01
    # inputs are not modified
    assert list(adata.varm["signatures"].columns) == sig_cols
    assert list(adata.obsm["props"].columns) == ["A", "B", "C"]
    with pytest.raises(KeyError):
        vision.compute_signatures_per_group(adata, "ct", sample_key="nope", device="cpu")


def test_residualize_removes_covariates():
    from scviva.tools.vision.tools.signature import _residualize

    rng = np.random.default_rng(2)
    cov = rng.random((200, 3))
    scores = cov @ rng.normal(size=(3, 4)) + 0.1 * rng.normal(size=(200, 4)) + 5.0
    res = _residualize(scores, cov)
    design = np.column_stack([np.ones(200), cov])
    np.testing.assert_allclose(design.T @ res, 0.0, atol=1e-8)
    assert _residualize(scores, None) is scores
    with pytest.raises(ValueError, match="covariates"):
        _residualize(scores, cov[:10])


@pytest.fixture(scope="module")
def composition_adata():
    """One group on a grid. Genes g0-g7 follow the x gradient, which is also the proportion of
    another cell type ("other"); genes g8-g15 follow the y gradient (state, not a covariate).
    400 genes: with few genes, VISION's per-cell z-normalization lets the state genes shift the
    composition score, which then follows y even after the adjustment."""
    n_genes = 400
    rng = np.random.default_rng(3)
    side = 22
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    coords = np.c_[gx.ravel(), gy.ravel()].astype(float)
    n = len(coords)
    x, y = coords[:, 0] / side, coords[:, 1] / side
    lam = rng.gamma(5.0, 1.0, size=(n, n_genes))
    lam[:, :8] *= np.exp(3 * x)[:, None]
    lam[:, 8:16] *= np.exp(3 * y)[:, None]
    counts = rng.poisson(lam).astype(np.float32)
    adata = ad.AnnData(
        X=sp.csr_matrix(counts / counts.sum(1, keepdims=True) * 1e4),
        obs=pd.DataFrame({"ct": pd.Categorical(["T"] * n)}, index=[f"o{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]),
    )
    adata.obsm["spatial"] = coords
    other = np.clip(x + 0.02 * rng.normal(size=n), 0, 1)
    adata.obsm["props"] = pd.DataFrame(
        {"T": 1 - other, "other": other, "absent": np.zeros(n)}, index=adata.obs_names
    )
    vision.load_signatures(
        adata,
        dicts=[
            {"COMPOSITION": [f"g{i}" for i in range(8)], "STATE": [f"g{i}" for i in range(8, 16)]}
        ],
    )
    return adata


def test_per_group_regress_out_composition(composition_adata):
    kwargs = {"num_neighbors": 8, "leakage_obsm_key": "props", "device": "cpu"}
    plain = vision.compute_signatures_per_group(composition_adata, "ct", **kwargs)
    adj = vision.compute_signatures_per_group(
        composition_adata, "ct", regress_out_obsm_key="props", **kwargs
    )
    plain = plain.set_index("variable")
    adj = adj.set_index("variable")
    # without the control both gradients are called; with it only the state signal survives
    assert plain.loc["COMPOSITION", "fdr"] < 0.01
    assert plain.loc["STATE", "fdr"] < 0.01
    assert adj.loc["COMPOSITION", "pvals"] > 0.01
    assert adj.loc["COMPOSITION", "c_prime"] < 0.3 * plain.loc["COMPOSITION", "c_prime"]
    assert adj.loc["STATE", "fdr"] < 0.01
    assert adj.loc["STATE", "c_prime"] > 0.9 * plain.loc["STATE", "c_prime"]
    # leakage is reported on the adjusted scores
    assert abs(plain.loc["COMPOSITION", "leakage_r"]) > 0.8
    assert abs(adj.loc["COMPOSITION", "leakage_r"]) < 0.3
    with pytest.raises(KeyError):
        vision.compute_signatures_per_group(
            composition_adata, "ct", regress_out_obsm_key="nope", device="cpu"
        )

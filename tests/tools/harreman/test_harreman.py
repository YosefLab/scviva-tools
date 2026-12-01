import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData

from scviva.tools import HarremanAnalysis
from scviva.tools.harreman.hotspot import group_modules_by_correlation
from scviva.tools.harreman.preprocessing import read_h5ad, write_h5ad
from scviva.tools.harreman.preprocessing.anndata import counts_from_anndata


def _ha(adata: AnnData) -> HarremanAnalysis:
    return HarremanAnalysis(adata)


@pytest.fixture
def adata_spatial():
    n_obs = 50
    n_vars = 20
    rng = np.random.default_rng(42)
    X = rng.poisson(1.0, size=(n_obs, n_vars)).astype(float)
    obs = pd.DataFrame(
        {"sample": pd.Categorical(rng.choice(["s1", "s2"], size=n_obs))},
        index=[f"cell{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"gene{i}" for i in range(n_vars)])
    obsm = {"spatial": rng.random((n_obs, 2)) * 100}
    return AnnData(X=X, obs=obs, var=var, obsm=obsm)


@pytest.fixture
def adata_blob_modules():
    """Three spatial programs (two overlapping) of five genes each, plus five iid genes, with
    graph, autocorrelation, pairwise correlation and modules computed (min_gene_threshold=3)."""
    rng = np.random.default_rng(0)
    n_obs = 300
    xy = rng.random((n_obs, 2)) * 100

    def blob(cx, cy, width):
        return np.exp(-((xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2) / width)

    programs = [blob(25, 25, 400), blob(75, 75, 400), blob(25, 30, 500)]
    rates = [0.2 + 5 * programs[g // 5] for g in range(15)] + [np.ones(n_obs)] * 5
    adata = AnnData(
        X=rng.poisson(np.column_stack(rates)).astype(float),
        obs=pd.DataFrame(index=[f"cell{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"gene{i}" for i in range(20)]),
        obsm={"spatial": xy},
    )
    ha = _ha(adata)
    ha.tl.compute_knn_graph(compute_neighbors_on_key="spatial", n_neighbors=10)
    ha.hs.compute_local_autocorrelation(model="danb")
    ha.hs.compute_local_correlation(genes=adata.var_names.tolist())
    ha.hs.create_modules(min_gene_threshold=3)
    return adata


@pytest.fixture
def adata_with_graph(adata_spatial):
    _ha(adata_spatial).tl.compute_knn_graph(compute_neighbors_on_key="spatial", n_neighbors=5)
    return adata_spatial


@pytest.fixture
def adata_with_autocorrelation(adata_with_graph):
    _ha(adata_with_graph).hs.compute_local_autocorrelation(model="danb")
    return adata_with_graph


# ── KNN graph ─────────────────────────────────────────────────────────────────


# Graph contents (k per row, radius, weighted, samples, coincident cells, GPU dispatch) are
# tested in test_knn_*.py; these cover the accessor entry points.


def test_compute_knn_graph_from_distances(adata_spatial):
    _ha(adata_spatial).tl.compute_knn_graph(compute_neighbors_on_key="spatial", n_neighbors=5)
    adata2 = adata_spatial.copy()
    del adata2.obsp["weights"]
    _ha(adata2).tl.compute_knn_graph(distances_obsp_key="distances", n_neighbors=5)
    np.testing.assert_allclose(
        adata2.obsp["weights"].toarray(), adata_spatial.obsp["weights"].toarray()
    )


def test_compute_knn_graph_missing_key(adata_spatial):
    with pytest.raises(ValueError, match="not found in adata.obsm"):
        _ha(adata_spatial).tl.compute_knn_graph(
            compute_neighbors_on_key="nonexistent_key", n_neighbors=5
        )


def test_compute_knn_graph_no_neighbors_raises(adata_spatial):
    with pytest.raises(ValueError, match="Either 'n_neighbors' or 'neighborhood_radius'"):
        _ha(adata_spatial).tl.compute_knn_graph(compute_neighbors_on_key="spatial")


# ── Local autocorrelation ──────────────────────────────────────────────────────


def test_compute_local_autocorrelation(adata_with_graph):
    _ha(adata_with_graph).hs.compute_local_autocorrelation(model="danb")
    assert "gene_autocorrelation_results" in adata_with_graph.uns
    results = adata_with_graph.uns["gene_autocorrelation_results"]
    assert len(results) == adata_with_graph.n_vars


def test_compute_local_autocorrelation_accepts_torch_device_string(adata_with_graph):
    _ha(adata_with_graph).hs.compute_local_autocorrelation(model="danb", device="cpu")

    assert "gene_autocorrelation_results" in adata_with_graph.uns


def test_compute_local_autocorrelation_accelerator_is_deprecated(adata_with_graph):
    with pytest.warns(FutureWarning, match="accelerator"):
        _ha(adata_with_graph).hs.compute_local_autocorrelation(
            model="danb", device="cpu", accelerator="gpu"
        )


@pytest.mark.parametrize("model", ["none", "normal", "bernoulli"])
def test_compute_local_autocorrelation_models(adata_with_graph, model):
    _ha(adata_with_graph).hs.compute_local_autocorrelation(model=model)
    results = adata_with_graph.uns["gene_autocorrelation_results"]
    assert len(results) == adata_with_graph.n_vars


def test_compute_local_autocorrelation_result_columns(adata_with_graph):
    _ha(adata_with_graph).hs.compute_local_autocorrelation(model="danb")
    cols = adata_with_graph.uns["gene_autocorrelation_results"].columns.tolist()
    assert cols == ["C", "Z", "Z_Pval", "Z_FDR"]


def test_compute_local_autocorrelation_with_explicit_genes(adata_with_graph):
    genes = adata_with_graph.var_names[:8].tolist()
    _ha(adata_with_graph).hs.compute_local_autocorrelation(model="danb", genes=genes)
    results = adata_with_graph.uns["gene_autocorrelation_results"]
    assert len(results) == 8
    assert set(results.index).issubset(set(genes))


def test_compute_local_autocorrelation_restricted_library_size_warning(adata_with_graph):
    import warnings

    def library_size_warnings(**kwargs):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            _ha(adata_with_graph).hs.compute_local_autocorrelation(model="danb", **kwargs)
        return [w for w in rec if "library size" in str(w.message)]

    # All genes, even when listed explicitly: the per-cell sum is the full library size
    assert library_size_warnings(genes=adata_with_graph.var_names.tolist()) == []
    rec = library_size_warnings(genes=adata_with_graph.var_names[:8].tolist())
    assert len(rec) == 1
    assert rec[0].filename == __file__  # attributed to the caller, not to scviva internals


def test_compute_local_autocorrelation_validates_before_writing(adata_with_graph):
    with pytest.raises(ValueError, match="model must be one of"):
        _ha(adata_with_graph).hs.compute_local_autocorrelation()  # model defaults to None
    with pytest.raises(KeyError, match="umi_counts_obs_key"):
        _ha(adata_with_graph).hs.compute_local_autocorrelation(
            model="danb", umi_counts_obs_key="missing"
        )
    assert "model" not in adata_with_graph.uns
    assert "umi_counts" not in adata_with_graph.uns
    assert "local_autocorrelation" not in adata_with_graph.var


def test_compute_local_autocorrelation_sample_specific(adata_spatial):
    _ha(adata_spatial).tl.compute_knn_graph(
        compute_neighbors_on_key="spatial", n_neighbors=5, sample_key="sample"
    )
    _ha(adata_spatial).hs.compute_local_autocorrelation(model="danb")
    assert "gene_autocorrelation_results" in adata_spatial.uns
    assert len(adata_spatial.uns["gene_autocorrelation_results"]) == adata_spatial.n_vars


def test_compute_local_autocorrelation_permutation_test(adata_with_graph):
    _ha(adata_with_graph).hs.compute_local_autocorrelation(
        model="danb", permutation_test=True, M=5
    )
    cols = adata_with_graph.uns["gene_autocorrelation_results"].columns.tolist()
    assert "Perm_Pval" in cols
    assert "Perm_FDR" in cols


def test_compute_local_autocorrelation_sorted_by_z(adata_with_graph):
    _ha(adata_with_graph).hs.compute_local_autocorrelation(model="danb")
    z_vals = adata_with_graph.uns["gene_autocorrelation_results"]["Z"].values
    assert (z_vals[:-1] >= z_vals[1:]).all()


# ── Local correlation ──────────────────────────────────────────────────────────


def test_compute_local_correlation(adata_with_autocorrelation):
    genes = adata_with_autocorrelation.var_names[:5].tolist()
    _ha(adata_with_autocorrelation).hs.compute_local_correlation(genes=genes)
    for key in ["lcs", "lc_zs", "lc_z_pvals", "lc_z_FDR"]:
        assert key in adata_with_autocorrelation.uns
    lc_zs = adata_with_autocorrelation.uns["lc_zs"]
    assert lc_zs.shape == (5, 5)
    assert list(lc_zs.index) == genes
    assert list(lc_zs.columns) == genes
    np.testing.assert_allclose(lc_zs.to_numpy(), lc_zs.to_numpy().T)


def test_compute_local_correlation_permutation_test(adata_with_autocorrelation):
    genes = adata_with_autocorrelation.var_names[:4].tolist()
    _ha(adata_with_autocorrelation).hs.compute_local_correlation(
        genes=genes, permutation_test=True, M=5
    )
    assert "lc_perm_pvals" in adata_with_autocorrelation.uns
    assert "lc_perm_pvals_sym" in adata_with_autocorrelation.uns


# ── Modules ────────────────────────────────────────────────────────────────────


def test_create_modules(adata_with_autocorrelation):
    genes = adata_with_autocorrelation.var_names.tolist()
    _ha(adata_with_autocorrelation).hs.compute_local_correlation(genes=genes)
    _ha(adata_with_autocorrelation).hs.create_modules(min_gene_threshold=2)
    for key in ["modules", "gene_modules_dict", "linkage"]:
        assert key in adata_with_autocorrelation.uns


def _set_modules(adata):
    """Assign fixed gene modules (random data gives none from create_modules)."""
    genes = adata.var_names.tolist()
    adata.uns["gene_modules_dict"] = {"1": genes[:5], "2": genes[5:12], "-1": genes[12:]}
    adata.uns["modules"] = pd.Series([1] * 5 + [2] * 7 + [-1] * (len(genes) - 12), index=genes)


def _reference_module_score(adata, genes, _lambda=0.9):
    """Module score from scratch: danb centering, dense (W + W^T) smoothing, PCA."""
    from sklearn.decomposition import PCA

    from scviva.tools.harreman.hotspot import models
    from scviva.tools.harreman.tools.knn import get_non_redundant_weights

    x = torch.tensor(adata[:, genes].X.T, dtype=torch.float64)
    mu, var, _ = models.danb_model_torch(x, torch.tensor(adata.uns["umi_counts"]))
    z = ((x - mu) / var.sqrt()).numpy()
    w = get_non_redundant_weights(adata).toarray()
    w_sum = w.sum(axis=0) + w.sum(axis=1)
    smooth = _lambda * ((w + w.T) @ z.T / w_sum[:, None]) + (1 - _lambda) * z.T
    pca = PCA(n_components=1, random_state=0)
    scores = pca.fit_transform(smooth)[:, 0]
    return -scores if pca.components_.mean() < 0 else scores


def test_calculate_module_scores(adata_with_autocorrelation):
    from scviva.tools.harreman.hotspot.modules import compute_scores

    adata = adata_with_autocorrelation
    _set_modules(adata)
    _ha(adata).hs.calculate_module_scores(device="cpu")  # exact comparison below
    scores = adata.obsm["module_scores"]
    assert list(scores.columns) == ["Module 1", "Module 2"]
    assert scores.index.equals(adata.obs_names)
    assert adata.varm["gene_loadings"]["Module 1"].notna().sum() == 5
    for mod, genes in [("1", adata.var_names[:5]), ("2", adata.var_names[5:12])]:
        np.testing.assert_allclose(
            scores[f"Module {mod}"], _reference_module_score(adata, genes), rtol=1e-8, atol=1e-10
        )
        # The shared graph operators give the same scores as building them per module
        own, _ = compute_scores(
            adata, list(genes), None, "danb", adata.uns["umi_counts"], torch.device("cpu")
        )
        np.testing.assert_array_equal(scores[f"Module {mod}"], own)


def test_calculate_super_module_scores_matches_per_call_smoothing(adata_with_autocorrelation):
    from scviva.tools.harreman.hotspot.modules import compute_scores

    adata = adata_with_autocorrelation
    _set_modules(adata)
    # CPU on both sides: the scores are compared exactly with a CPU reference.
    _ha(adata).hs.calculate_module_scores(device="cpu")
    _ha(adata).hs.calculate_super_module_scores(
        super_module_dict={1: [1, 2], 2: [2]}, device="cpu"
    )
    sm_scores = adata.obsm["super_module_scores"]
    assert list(sm_scores.columns) == ["Module 1", "Module 2"]
    for sm, genes in [(1, adata.var_names[:12]), (2, adata.var_names[5:12])]:
        own, _ = compute_scores(
            adata, list(genes), None, "danb", adata.uns["umi_counts"], torch.device("cpu")
        )
        np.testing.assert_array_equal(sm_scores[f"Module {sm}"], own)
    # A super-module of one module scores the same as that module
    np.testing.assert_array_equal(sm_scores["Module 2"], adata.obsm["module_scores"]["Module 2"])


def test_create_modules_core_only(adata_blob_modules):
    """core_only=True assigns no more genes than the default, and splits no default module."""
    adata = adata_blob_modules
    full = adata.uns["modules"].copy()
    _ha(adata).hs.create_modules(min_gene_threshold=3, core_only=True)
    core = adata.uns["modules"]
    assert core.index.equals(full.index)
    assigned = core != -1
    assert assigned.sum() >= 15  # the three planted programs keep their genes
    assert (full[assigned] != -1).all()
    for module in sorted(set(core[assigned])):
        assert full[core == module].nunique() == 1
    # the planted five-gene programs stay together
    for start in (0, 5, 10):
        assert core.iloc[start : start + 5].nunique() == 1
        assert core.iloc[start] != -1


def test_compute_top_scoring_modules(adata_with_autocorrelation):
    adata = adata_with_autocorrelation
    _set_modules(adata)
    _ha(adata).hs.calculate_module_scores()
    top = _ha(adata).hs.compute_top_scoring_modules()
    assert top.index.equals(adata.obs_names)

    scores = adata.obsm["module_scores"]
    z = (scores - scores.mean()) / scores.std(ddof=0)
    for cell, row in z.iterrows():
        if (row > 1).any():  # strongest of the clearly activated modules
            expected = row[row > 1].idxmax()
        elif (row > 0).any():
            expected = row.idxmax()
        else:
            expected = np.nan
        assert top[cell] == expected or (pd.isna(expected) and pd.isna(top[cell]))
    assert top.notna().any()
    assert top.isna().any()  # cells with no positive module z-score


def test_module_scores_follow_planted_programs(adata_blob_modules):
    adata = adata_blob_modules
    module_ids = sorted(m for m in adata.uns["modules"].unique() if m != -1)
    assert len(module_ids) >= 2
    _ha(adata).hs.calculate_module_scores()
    scores = adata.obsm["module_scores"]
    assert list(scores.columns) == [f"Module {m}" for m in module_ids]
    assert scores.shape == (adata.n_obs, len(module_ids))
    assert np.isfinite(scores.to_numpy()).all()
    assert "gene_loadings" in adata.varm
    # a module of planted-program genes (gene0-gene14) scores high where its genes are high
    program_genes = {f"gene{g}" for g in range(15)}
    checked = 0
    for m in module_ids:
        genes = adata.uns["modules"].index[adata.uns["modules"] == m]
        if not set(genes) <= program_genes:
            continue
        expr = np.asarray(adata[:, genes].X.sum(axis=1)).ravel()
        assert np.corrcoef(scores[f"Module {m}"], expr)[0, 1] > 0.5
        checked += 1
    assert checked >= 2


def _adata_with_module_scores(scores: np.ndarray, module_ids: list[int]) -> AnnData:
    names = [f"cell{i}" for i in range(scores.shape[0])]
    adata = AnnData(X=np.zeros((scores.shape[0], 1)), obs=pd.DataFrame(index=names))
    adata.obsm["module_scores"] = pd.DataFrame(
        scores, index=names, columns=[f"Module {m}" for m in module_ids]
    )
    return adata


@pytest.fixture
def chained_module_scores():
    """Chain 1-2-3: r(1, 2) = r(2, 3) ~ 0.80, r(1, 3) ~ 0.26; module 4 is independent."""
    rng = np.random.default_rng(0)
    a, b, c = rng.standard_normal((3, 2000))
    m1 = a + 0.6 * c
    m3 = b + 0.6 * c
    m2 = m1 + m3
    return np.column_stack([m1, m2, m3, rng.standard_normal(2000)])


def test_group_modules_by_correlation_linkage_methods(chained_module_scores):
    adata = _adata_with_module_scores(chained_module_scores, [1, 2, 3, 4])
    cor = adata.obsm["module_scores"].corr().to_numpy()
    r12, r13, r23 = cor[0, 1], cor[0, 2], cor[1, 2]
    threshold = 0.6
    assert min(r12, r23) > threshold > (r12 + r13) / 2 > r13

    # single linkage chains 1-2-3 even though 1 and 3 barely correlate
    single = group_modules_by_correlation(adata, threshold, linkage_method="single")
    assert single == {1: [1, 2, 3], 2: [4]}
    # average linkage merges the most correlated pair, but not the third module
    average = group_modules_by_correlation(adata, threshold, linkage_method="average")
    assert average in ({1: [1, 2], 2: [3], 3: [4]}, {1: [1], 2: [2, 3], 3: [4]})
    complete = group_modules_by_correlation(adata, threshold, linkage_method="complete")
    assert len(complete) == 3


def test_group_modules_by_correlation_matches_threshold_rule():
    """Average linkage: groups merge iff their mean pairwise correlation >= threshold."""
    rng = np.random.default_rng(1)
    base = rng.standard_normal((3, 1000))
    scores = np.column_stack(
        [base[0], base[0] + 0.3 * rng.standard_normal(1000), base[1], base[2]]
    )
    adata = _adata_with_module_scores(scores, [5, 2, 9, 7])
    assert group_modules_by_correlation(adata, 0.8) == {1: [2, 5], 2: [7], 3: [9]}
    assert group_modules_by_correlation(adata, 1.0) == {1: [2], 2: [5], 3: [7], 4: [9]}
    assert group_modules_by_correlation(adata, -1.0) == {1: [2, 5, 7, 9]}


def test_group_modules_by_correlation_order_independent(chained_module_scores):
    ids = [1, 2, 3, 4]
    expected = group_modules_by_correlation(_adata_with_module_scores(chained_module_scores, ids))
    perm = [2, 0, 3, 1]
    shuffled = _adata_with_module_scores(chained_module_scores[:, perm], [ids[i] for i in perm])
    assert group_modules_by_correlation(shuffled) == expected


def test_group_modules_by_correlation_edge_cases():
    rng = np.random.default_rng(2)
    one = _adata_with_module_scores(rng.standard_normal((20, 1)), [3])
    assert group_modules_by_correlation(one) == {1: [3]}

    constant = np.column_stack([np.ones(20), rng.standard_normal(20), rng.standard_normal(20)])
    adata = _adata_with_module_scores(constant, [1, 2, 3])
    assert group_modules_by_correlation(adata, 0.99, cor_method="spearman") == {
        1: [1],
        2: [2],
        3: [3],
    }

    with pytest.raises(ValueError, match="threshold"):
        group_modules_by_correlation(adata, 1.5)
    with pytest.raises(KeyError, match="calculate_module_scores"):
        group_modules_by_correlation(AnnData(X=np.zeros((2, 2))))


def test_group_modules_by_correlation_feeds_super_module_scores(adata_blob_modules):
    """End to end: two overlapping spatial programs give correlated modules that are grouped."""
    adata = adata_blob_modules
    ha = _ha(adata)
    ha.hs.calculate_module_scores()

    super_module_dict = ha.hs.group_modules_by_correlation()
    module_ids = sorted(int(m.split(" ")[1]) for m in adata.obsm["module_scores"])
    assert sorted(m for mods in super_module_dict.values() for m in mods) == module_ids
    assert 1 < len(super_module_dict) < len(module_ids)  # some, but not all, modules merged

    ha.hs.calculate_super_module_scores(super_module_dict=super_module_dict)
    assert list(adata.obsm["super_module_scores"].columns) == [
        f"Module {sm}" for sm in super_module_dict
    ]
    module_to_sm = {m: sm for sm, mods in super_module_dict.items() for m in mods}
    assigned = adata.uns["modules"] != -1
    expected = adata.uns["modules"][assigned].map(module_to_sm)
    pd.testing.assert_series_equal(
        adata.uns["super_modules"][assigned], expected, check_dtype=False, check_names=False
    )


@pytest.mark.parametrize("use_super", [False, True])
def test_module_plots_render(adata_blob_modules, use_super):
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    ha = _ha(adata_blob_modules)
    ha.hs.calculate_module_scores()
    sm = ha.hs.group_modules_by_correlation()
    ha.hs.calculate_super_module_scores(super_module_dict=sm)
    kw = {"use_super_modules": True} if use_super else {}
    for plot in (
        lambda: ha.pl.local_correlation_plot(show=False, **kw),
        lambda: ha.pl.average_local_correlation_plot(show=False, super_module_dict=sm),
        lambda: ha.pl.module_score_correlation_plot(show=False, **kw),
    ):
        plt.close("all")
        plot()
        texts = [t for ax in plt.gcf().axes for t in ax.texts]
        assert texts, "module labels missing"
        assert all(np.isfinite(t.get_position()).all() for t in texts)
    plt.close("all")


# ── Interaction/module correlation ─────────────────────────────────────────────


def test_compute_interaction_module_correlation_uses_ct_scores_when_standard_scores_absent():
    adata = AnnData(
        X=np.ones((4, 2)),
        obs=pd.DataFrame(index=[f"cell{i}" for i in range(4)]),
        var=pd.DataFrame(index=["gene0", "gene1"]),
    )
    adata.obsm["module_scores"] = pd.DataFrame(
        {
            "Module 0": [0.0, 1.0, 2.0, 3.0],
            "Module 1": [3.0, 2.0, 1.0, 0.0],
        },
        index=adata.obs_names,
    )
    adata.obsm["ct_interacting_cell_results_np_m_cs_df"] = pd.DataFrame(
        {
            "B cells - T cells: Lactate": [0.0, 1.0, 2.0, 3.0],
            "T cells - B cells: Glucose": [3.0, 2.0, 1.0, 0.0],
        },
        index=adata.obs_names,
    )

    _ha(adata).tl.compute_interaction_module_correlation(
        cor_method="pearson",
        interaction_type="metabolite",
        test="non-parametric",
    )

    coefs = adata.uns["interaction_module_correlation_coefs"]
    assert coefs.index.tolist() == ["Module 0", "Module 1"]
    assert coefs.columns.tolist() == [
        "B cells - T cells: Lactate",
        "T cells - B cells: Glucose",
    ]
    assert coefs.loc["Module 0", "B cells - T cells: Lactate"] == pytest.approx(1.0)
    assert coefs.loc["Module 1", "T cells - B cells: Glucose"] == pytest.approx(1.0)


# ── Preprocessing ──────────────────────────────────────────────────────────────


def test_counts_from_anndata_default_layer(adata_spatial):
    counts = counts_from_anndata(adata_spatial, dense=True)
    assert counts.shape == (adata_spatial.n_vars, adata_spatial.n_obs)


def test_counts_from_anndata_explicit_layer(adata_spatial):
    adata_spatial.layers["counts"] = adata_spatial.X.copy()
    counts = counts_from_anndata(adata_spatial, layer_key="counts", dense=True)
    assert counts.shape == (adata_spatial.n_vars, adata_spatial.n_obs)


def test_write_read_h5ad_roundtrip(adata_with_autocorrelation, tmp_path):
    genes = adata_with_autocorrelation.var_names[:5].tolist()
    _ha(adata_with_autocorrelation).hs.compute_local_correlation(genes=genes)
    # index tables of the cell-type-aware results: gene indices, lists for complexes
    index_pairs = {("a", "b"): [(0, 1), ([2, 3], 4)], ("b", "a"): [(5, [0, 1])]}
    adata_with_autocorrelation.uns["gene_pairs_ind_per_ct_pair"] = dict(index_pairs)
    adata_with_autocorrelation.uns["gene_pairs_ind_per_ct_pair_sig"] = dict(index_pairs)
    path = str(tmp_path / "harreman.h5ad")
    write_h5ad(adata_with_autocorrelation, filename=path)
    recovered = read_h5ad(path)
    assert "gene_autocorrelation_results" in recovered.uns
    assert "lc_zs" in recovered.uns
    assert recovered.uns["gene_pairs_ind_per_ct_pair"] == index_pairs
    assert recovered.uns["gene_pairs_ind_per_ct_pair_sig"] == index_pairs


def test_write_h5ad_no_filename_raises(adata_spatial):
    with pytest.raises(ValueError, match="path to save"):
        write_h5ad(adata_spatial)


def test_standardize_ct_counts_sample_specific_with_barcode_index():
    """Per-sample centering selects cell types by position, also for a barcode-indexed Series.

    Regression test: ``cell_types[subset]`` with integer positions raised a ``KeyError`` under
    pandas 3, so cell-type-mode communication failed whenever ``sample_key`` was set.
    """
    import pandas as pd
    import torch
    from anndata import AnnData

    from scviva.tools.harreman.tools.cell_communication._ct_ccc_scoring import (
        center_ct_counts_torch,
        standardize_ct_counts,
    )

    rng = np.random.default_rng(0)
    n_cells, n_genes = 40, 6
    obs = pd.DataFrame(
        {"sample": np.repeat(["s1", "s2"], n_cells // 2), "ct": np.tile(["a", "b"], n_cells // 2)},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    adata = AnnData(np.zeros((n_cells, n_genes)), obs=obs)
    adata.uns["sample_key"] = "sample"
    counts = torch.tensor(rng.poisson(3.0, size=(n_genes, n_cells)), dtype=torch.float64)
    num_umi = counts.sum(0)
    cell_types = adata.obs["ct"]

    out = standardize_ct_counts(adata, counts.clone(), "normal", num_umi, True, cell_types)

    assert out.shape == counts.shape
    for sample in ["s1", "s2"]:
        subset = np.where(adata.obs["sample"] == sample)[0]
        expected = center_ct_counts_torch(
            counts[:, subset], num_umi[subset], "normal", cell_types.iloc[subset]
        )
        np.testing.assert_allclose(out[:, subset].numpy(), expected.numpy())

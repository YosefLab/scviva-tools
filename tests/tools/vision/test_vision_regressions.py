from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData
from scipy.sparse import csr_matrix

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba_cache"))

from scviva.tools.harreman._analysis import HarremanAnalysis
from scviva.tools.vision import phylo as vision_phylo
from scviva.tools.vision._analysis import VisionAnalysis
from scviva.tools.vision._constants import (
    CLUSTERS_OBS_KEY,
    META_DIFFERENTIAL_UNS_KEY,
    SIGNATURE_SCORES_UNS_KEY,
    STEP_SETUP,
    STEP_SIGNATURES,
)
from scviva.tools.vision._results import VisionResults
from scviva.tools.vision.preprocessing.normalization import get_normalized_copy
from scviva.tools.vision.tools import diffexp as vision_diffexp
from scviva.tools.vision.tools import knn as vision_knn
from scviva.tools.vision.tools import microclusters as vision_microclusters
from scviva.tools.vision.tools import projections as vision_projections
from scviva.tools.vision.tools import signature as vision_signature


def _make_adata(n_obs: int = 8, n_vars: int = 6, *, obs: pd.DataFrame | None = None) -> AnnData:
    rng = np.random.default_rng(0)
    X = rng.poisson(2.0, size=(n_obs, n_vars)).astype(float)
    if obs is None:
        obs = pd.DataFrame(index=[f"cell{i}" for i in range(n_obs)])
    var = pd.DataFrame(index=[f"gene{i}" for i in range(n_vars)])
    return AnnData(X=X, obs=obs, var=var)


def _row_normalized_complete_graph(n_obs: int) -> csr_matrix:
    weights = np.ones((n_obs, n_obs), dtype=float)
    np.fill_diagonal(weights, 0.0)
    weights /= weights.sum(axis=1, keepdims=True)
    return csr_matrix(weights)


def _signature_matrix(adata: AnnData, columns: list[str] | None = None) -> pd.DataFrame:
    if columns is None:
        columns = ["sig0", "sig1"]
    data = np.zeros((adata.n_vars, len(columns)), dtype=float)
    for i, _ in enumerate(columns):
        data[i % adata.n_vars, i] = 1.0
        data[(i + 1) % adata.n_vars, i] = 1.0
    return pd.DataFrame(data, index=adata.var_names, columns=columns)


def test_compute_signature_scores_restores_signature_varm_key(monkeypatch):
    adata = _make_adata()
    adata.obsp["weights"] = _row_normalized_complete_graph(adata.n_obs)
    adata.varm["signatures"] = _signature_matrix(adata)
    adata.obsm["vision_signatures"] = pd.DataFrame(
        np.arange(adata.n_obs * 2).reshape(adata.n_obs, 2),
        index=adata.obs_names,
        columns=["sig0", "sig1"],
    )
    adata.uns["norm_data_key"] = None
    adata.uns["signature_varm_key"] = "signatures"

    def fake_gearys_c(_weights, ranked):
        return np.zeros(ranked.shape[0], dtype=float)

    def fake_generate_null(_adata, _norm_data_key, _signature_varm_key, random_state=0):
        random_sig = pd.DataFrame(
            {"RANDOM_BG_0_0": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]},
            index=_adata.var_names,
        )
        clusters = pd.Series([0, 0], index=["sig0", "sig1"])
        random_clusters = pd.Series([0], index=["RANDOM_BG_0_0"])
        return random_sig, clusters, random_clusters

    monkeypatch.setattr(vision_signature, "_gearys_c", fake_gearys_c)
    monkeypatch.setattr(vision_signature, "generate_permutations_null", fake_generate_null)

    vision_signature.compute_signature_scores(adata, None, "signatures")

    assert adata.uns["signature_varm_key"] == "signatures"
    assert "random_signatures" not in adata.varm
    assert list(adata.obsm["vision_signatures"].columns) == ["sig0", "sig1"]


def test_infer_obs_columns_ignores_plain_identifier_strings():
    obs = pd.DataFrame(
        {
            "barcode": [f"AAAC{i}" for i in range(6)],
            "condition": pd.Categorical(["ctrl", "stim", "ctrl", "stim", "ctrl", "stim"]),
            "score": np.arange(6, dtype=float),
        },
        index=[f"cell{i}" for i in range(6)],
    )
    adata = _make_adata(n_obs=6, obs=obs)

    categorical, numeric = VisionAnalysis._infer_obs_columns(adata)

    assert categorical == ["condition"]
    assert numeric == ["score"]


def test_compute_de_uses_obs_columns_added_after_init(monkeypatch):
    adata = _make_adata()
    va = VisionAnalysis(adata)
    adata.obs[CLUSTERS_OBS_KEY] = pd.Categorical(["0", "0", "0", "0", "1", "1", "1", "1"])
    va._completed_steps.add(STEP_SETUP)

    def fake_obs_scores(_adata):
        return pd.DataFrame(
            {"c_prime": [0.0], "pvals": [1.0], "fdr": [1.0]},
            index=[CLUSTERS_OBS_KEY],
        )

    monkeypatch.setattr(vision_signature, "compute_obs_df_scores", fake_obs_scores)

    va.compute_differential_expression()

    assert CLUSTERS_OBS_KEY in adata.uns[META_DIFFERENTIAL_UNS_KEY]


def test_harreman_compute_vision_signatures_uses_default_signature_keys(monkeypatch):
    adata = _make_adata()
    calls = []

    def fake_compute(adata_arg, norm_data_key, signature_varm_key, signature_names_uns_key=None):
        calls.append((adata_arg, norm_data_key, signature_varm_key, signature_names_uns_key))
        return pd.DataFrame(index=adata_arg.obs_names)

    monkeypatch.setattr(vision_signature, "compute_signatures_anndata", fake_compute)

    HarremanAnalysis(adata).vs.compute_vision_signatures()

    assert calls == [(adata, None, "signatures", None)]


def test_harreman_analyze_vision_runs_full_signature_pipeline_without_de(monkeypatch):
    adata = _make_adata()
    adata.obsp["weights"] = _row_normalized_complete_graph(adata.n_obs)
    adata.varm["signatures"] = _signature_matrix(adata)

    def fake_signature_scores(
        _adata,
        _norm_data_key,
        _signature_varm_key,
        sig_norm_method="znorm_columns",
        random_state=0,
        device="auto",
    ):
        return pd.DataFrame(
            {"c_prime": [0.0, 0.0], "pvals": [1.0, 1.0], "fdr": [1.0, 1.0]},
            index=["sig0", "sig1"],
        )

    monkeypatch.setattr(vision_signature, "compute_signature_scores", fake_signature_scores)

    HarremanAnalysis(adata).vs.analyze_vision(scores_only=False, signature_varm_key="signatures")

    assert "vision_signatures" in adata.obsm
    assert SIGNATURE_SCORES_UNS_KEY in adata.uns
    assert META_DIFFERENTIAL_UNS_KEY not in adata.uns


def test_vision_analysis_load_signatures_honors_custom_varm_key():
    adata = _make_adata()

    VisionAnalysis(adata).load_signatures(
        dicts=[{"custom_sig": ["gene0", "gene1"]}],
        min_signature_genes=1,
        varm_key="custom_signatures",
    )

    assert "custom_signatures" in adata.varm
    assert list(adata.varm["custom_signatures"].columns) == ["custom_sig"]


def test_load_signatures_use_raw_stores_raw_aligned_signatures():
    adata = _make_adata(n_vars=3)
    raw = AnnData(
        X=np.ones((adata.n_obs, 5)),
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=["gene0", "gene1", "gene2", "gene3", "gene4"]),
    )
    adata.raw = raw

    vision_signature.load_signatures(
        adata,
        use_raw=True,
        dicts=[{"raw_sig": ["gene0", "gene1", "gene2", "gene3"]}],
        min_signature_genes=1,
    )

    assert "signatures" in adata.raw.varm
    assert list(adata.raw.varm["signatures"].index) == adata.raw.var_names.tolist()


_SIGNED_DICTS = [
    {
        # 5 up genes and 2 down genes: kept as a signed signature, only the up half is large
        "mixed_up": [f"gene{i}" for i in range(5)],
        "mixed_down": ["gene5", "gene6"],
        # 5 genes in each direction
        "balanced_up": [f"gene{i}" for i in range(5)],
        "balanced_down": [f"gene{i}" for i in range(5, 10)],
    }
]


def test_split_signed_signatures_applies_min_signature_genes():
    adata = _make_adata(n_obs=20, n_vars=12)
    vision_signature.load_signatures(adata, dicts=_SIGNED_DICTS, min_signature_genes=5)
    assert list(adata.varm["signatures"].columns) == ["mixed", "balanced"]
    # up and down genes stay merged in one signed signature
    assert (adata.varm["signatures"]["mixed"] > 0).sum() == 5
    assert (adata.varm["signatures"]["mixed"] < 0).sum() == 2

    # default: every half is added, as before
    unfiltered = adata.copy()
    vision_signature.split_signed_signatures(unfiltered)
    assert list(unfiltered.varm["signatures"].columns) == [
        "mixed",
        "balanced",
        "mixed_UP",
        "mixed_DOWN",
        "balanced_UP",
        "balanced_DOWN",
    ]

    for _ in range(2):  # a second call adds nothing
        vision_signature.split_signed_signatures(adata, min_signature_genes=5)
        sig = adata.varm["signatures"]
        assert list(sig.columns) == [
            "mixed",
            "balanced",
            "mixed_UP",
            "balanced_UP",
            "balanced_DOWN",
        ]
        assert ((sig != 0).sum(axis=0) >= 5).all()

    # a later call with a lower threshold adds the missing half only
    completed = adata.copy()
    vision_signature.split_signed_signatures(completed, min_signature_genes=2)
    completed_sig = completed.varm["signatures"]
    assert list(completed_sig.columns) == [
        "mixed",
        "balanced",
        "mixed_UP",
        "balanced_UP",
        "balanced_DOWN",
        "mixed_DOWN",
    ]
    assert (completed_sig["mixed_DOWN"] < 0).sum() == 2
    pd.testing.assert_series_equal(completed_sig["mixed_UP"], sig["mixed_UP"])

    # also when only the down half was kept by an earlier call: the up half is added, the
    # existing down half is left as is
    down_only = completed.copy()
    down_only.varm["signatures"] = completed_sig.drop(columns="mixed_UP")
    vision_signature.split_signed_signatures(down_only, min_signature_genes=5)
    down_only_sig = down_only.varm["signatures"]
    assert list(down_only_sig.columns) == [
        "mixed",
        "balanced",
        "balanced_UP",
        "balanced_DOWN",
        "mixed_DOWN",
        "mixed_UP",
    ]
    pd.testing.assert_series_equal(down_only_sig["mixed_UP"], sig["mixed_UP"])
    pd.testing.assert_series_equal(down_only_sig["mixed_DOWN"], completed_sig["mixed_DOWN"])


@pytest.mark.parametrize(
    "load",
    [
        lambda adata, **kw: VisionAnalysis(adata).load_signatures(**kw),
        lambda adata, **kw: HarremanAnalysis(adata).vs.load_signatures(**kw),
    ],
    ids=["VisionAnalysis", "HarremanAnalysis.vs"],
)
def test_load_signatures_filters_split_halves(load):
    adata = _make_adata(n_obs=20, n_vars=12)
    load(adata, dicts=_SIGNED_DICTS)  # min_signature_genes=5
    assert "mixed_UP" in adata.varm["signatures"]
    assert "mixed_DOWN" not in adata.varm["signatures"]

    adata = _make_adata(n_obs=20, n_vars=12)
    load(adata, dicts=_SIGNED_DICTS, min_signature_genes=2)
    assert "mixed_DOWN" in adata.varm["signatures"]


def test_compute_differential_expression_reports_mean_differences_not_nan():
    """Signature scores, numeric obs columns and proteins are not log-normalized expression."""
    n_obs, n_vars = 120, 30
    rng = np.random.default_rng(42)
    X = rng.poisson(2.0, size=(n_obs, n_vars)).astype(np.float32)
    X[:40, :10] += 3  # SIG_A is higher in group "a"
    obs = pd.DataFrame(
        {
            "group": pd.Categorical(np.repeat(["a", "b", "c"], 40)),
            "signed_covariate": rng.normal(size=n_obs),
        },
        index=[f"cell{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"gene{i}" for i in range(n_vars)])
    adata = AnnData(X=csr_matrix(np.log1p(X)), obs=obs, var=var)
    adata.obsm["X_pca"] = rng.normal(size=(n_obs, 5)).astype(np.float32)
    adata.obsm["protein"] = pd.DataFrame(
        rng.poisson(900, size=(n_obs, 3)).astype(float),
        index=adata.obs_names,
        columns=["p0", "p1", "p2"],
    )

    va = VisionAnalysis(adata, protein_obsm_key="protein")
    va.load_signatures(
        dicts=[
            {
                "SIG_A": [f"gene{i}" for i in range(10)],
                "SIG_B": [f"gene{i}" for i in range(10, 20)],
            }
        ]
    )
    va.setup(compute_neighbors_on_key="X_pca", num_neighbors=15, exact_knn=True)
    va.compute_signatures()
    va.compute_differential_expression()

    in_group = (adata.obs["group"] == "a").to_numpy()
    tables = {
        "signature": (
            adata.uns["vision_signature_differential"]["group"],
            adata.obsm["vision_signatures"],
        ),
        "meta": (
            adata.uns[META_DIFFERENTIAL_UNS_KEY]["group"]["numeric"],
            adata.obs[["signed_covariate"]],
        ),
        "protein": (adata.uns["vision_protein_differential"]["group"], adata.obsm["protein"]),
    }
    for name, (table, values) in tables.items():
        assert not table["logfoldchanges"].isna().any(), name
        observed = table[table["group"] == "a"].set_index("names")["logfoldchanges"]
        expected = values[in_group].mean(axis=0) - values[~in_group].mean(axis=0)
        np.testing.assert_allclose(
            observed[expected.index].to_numpy(), expected.to_numpy(), rtol=1e-4, atol=1e-5
        )

    # the scores are z-scores with negative values, for which a fold change is undefined
    assert (adata.obsm["vision_signatures"].to_numpy() < 0).any()
    sig_a = tables["signature"][0].query("group == 'a' and names == 'SIG_A'")
    assert sig_a["logfoldchanges"].item() > 0

    # gene-level differential expression on log-normalized data keeps the log2 fold change
    de = va.compute_one_vs_one_de("group", "a", "b").set_index("names")
    dense = adata.X.toarray()
    mean_a = dense[in_group].mean(axis=0)
    mean_b = dense[(adata.obs["group"] == "b").to_numpy()].mean(axis=0)
    expected = np.log2((np.expm1(mean_a) + 1e-9) / (np.expm1(mean_b) + 1e-9))
    np.testing.assert_allclose(
        de.loc[adata.var_names, "logfoldchanges"].to_numpy(), expected, rtol=1e-4
    )


def test_generate_permutations_null_matches_small_signature_clusters():
    adata = _make_adata(n_vars=6)
    adata.varm["signatures"] = _signature_matrix(adata, columns=["sig0"])

    _, clusters, random_clusters = vision_signature.generate_permutations_null(
        adata, None, "signatures"
    )

    for cluster in clusters:
        assert (random_clusters == cluster).any()


def _signed_signatures(adata: AnnData, n_up_down: list[tuple[int, int]]) -> pd.DataFrame:
    """One signature per (number of up genes, number of down genes)."""
    sigs = np.zeros((adata.n_vars, len(n_up_down)))
    for j, (up, down) in enumerate(n_up_down):
        sigs[:up, j] = 1
        sigs[up : up + down, j] = -1
    names = [f"up{up}_down{down}" for up, down in n_up_down]
    return pd.DataFrame(sigs, index=adata.var_names, columns=names)


@pytest.mark.parametrize("random_state", range(3))
def test_permutation_null_separates_two_sided_signatures(random_state):
    """All-down signatures count as all-up ones, so they do not take up a k-means cluster."""
    adata = _make_adata(n_vars=200)
    one_sided = [(n, 0) for n in range(10, 170, 4)] + [(0, 36), (0, 82)]
    adata.varm["signatures"] = _signed_signatures(adata, [*one_sided, (64, 36), (80, 82)])

    random_sigs, clusters, random_clusters = vision_signature.generate_permutations_null(
        adata, None, "signatures", random_state=random_state
    )

    clusters = np.asarray(clusters)
    assert clusters[-1] == clusters[-2]
    assert clusters[-1] not in clusters[:-2]
    background = random_sigs.loc[:, (random_clusters == clusters[-1]).to_numpy()]
    up_fraction = ((background > 0).sum() / (background != 0).sum()).mean()
    assert up_fraction == pytest.approx((0.64 + 82 / 162) / 2, abs=0.01)


def test_permutation_null_number_of_up_genes():
    # 0.57 * 100 is 56.99999999999999 in floating point
    adata = _make_adata(n_vars=200)
    adata.varm["signatures"] = _signed_signatures(adata, [(57, 43)])

    random_sigs, _, _ = vision_signature.generate_permutations_null(adata, None, "signatures")

    assert ((random_sigs > 0).sum() == 57).all()
    assert ((random_sigs < 0).sum() == 43).all()


@pytest.mark.parametrize("use_raw", [False, True])
def test_compute_signatures_scores_the_background_like_the_signatures(monkeypatch, use_raw):
    """``device`` and ``sig_norm_method`` apply to the real and to the random signatures."""
    adata = _make_adata(n_obs=30, n_vars=20)
    adata.X = csr_matrix(adata.X)
    if use_raw:
        adata.raw = adata.copy()
    calls = []
    score, normalize = (
        vision_signature._batch_sig_eval_norm,
        vision_signature.get_normalized_copy_sparse,
    )

    def spy_score(norm_data, sig_matrix, device="auto", batch_size=1200):
        calls.append(("device", device))
        return score(norm_data, sig_matrix, device="cpu", batch_size=batch_size)

    def spy_normalize(data, method="znorm_columns"):
        calls.append(("method", method))
        return normalize(data, method)

    monkeypatch.setattr(vision_signature, "_batch_sig_eval_norm", spy_score)
    monkeypatch.setattr(vision_signature, "get_normalized_copy_sparse", spy_normalize)

    va = VisionAnalysis(adata, norm_data_key="use_raw" if use_raw else None)
    signature = {"sig": dict.fromkeys(adata.var_names[:6], 1.0)}
    va.load_signatures(dicts=[signature], use_raw=use_raw)
    adata.obsp["weights"] = _row_normalized_complete_graph(adata.n_obs)
    va._completed_steps.add(STEP_SETUP)
    va.compute_signatures(device="mps", sig_norm_method="znorm_rows")

    assert calls == [("method", "znorm_rows"), ("device", "mps")] * 2


def test_compute_obs_df_scores_ignores_constant_numeric_column():
    adata = _make_adata(n_obs=10)
    adata.obs["in_tissue"] = 1  # constant, e.g. every spot passed a QC flag
    adata.obs["score"] = np.arange(10, dtype=float)
    adata.obsp["weights"] = _row_normalized_complete_graph(adata.n_obs)

    result = vision_signature.compute_obs_df_scores(adata)

    assert result.loc["in_tissue", "pvals"] == 1.0
    assert result.loc["in_tissue", "c_prime"] == 0.0
    assert np.isfinite(result.loc["score", "c_prime"])


def test_has_signatures_reflects_completed_steps():
    va = VisionAnalysis(_make_adata())

    assert va.has_signatures is False

    va._completed_steps.add(STEP_SIGNATURES)

    assert va.has_signatures is True


def test_norm_data_key_property_returns_constructor_value():
    adata = _make_adata(n_vars=4)
    adata.layers["mylayer"] = adata.X.copy()

    va = VisionAnalysis(adata, norm_data_key="mylayer")

    assert va.norm_data_key == "mylayer"
    assert VisionAnalysis(adata).norm_data_key is None


def test_results_property_requires_setup_first():
    adata = _make_adata()
    va = VisionAnalysis(adata)

    with pytest.raises(RuntimeError, match="setup"):
        _ = va.results

    va._completed_steps.add(STEP_SETUP)

    results = va.results

    assert isinstance(results, VisionResults)
    assert results.signature_scores is None


def test_repr_reflects_setup_state():
    va = VisionAnalysis(_make_adata())

    assert repr(va) == "VisionAnalysis(is_set_up=False, completed_steps=[])"

    va._completed_steps.add(STEP_SETUP)

    assert repr(va) == f"VisionAnalysis(is_set_up=True, completed_steps=['{STEP_SETUP}'])"


def test_get_normalized_copy_znorm_columns_produces_row_zscores():
    rng = np.random.default_rng(0)
    X = rng.poisson(5.0, size=(4, 10)).astype(float)

    normalized = get_normalized_copy(X, method="znorm_columns")

    assert normalized.shape == X.shape
    np.testing.assert_allclose(normalized.mean(axis=1), 0.0, atol=1e-8)
    np.testing.assert_allclose(normalized.std(axis=1, ddof=1), 1.0, atol=1e-8)


def test_compute_one_vs_one_de_returns_wilcoxon_results_between_two_groups():
    adata = _make_adata(n_obs=8, n_vars=6)
    adata.obs["grp"] = pd.Categorical(["A", "A", "A", "A", "B", "B", "B", "B"])

    result = VisionAnalysis(adata).compute_one_vs_one_de("grp", "A", "B")

    assert isinstance(result, pd.DataFrame)
    assert "names" in result.columns
    assert set(result["names"]) == set(adata.var_names)


def test_vision_tl_accessor_delegates_to_underlying_functions(monkeypatch):
    adata = _make_adata()
    va = VisionAnalysis(adata)
    calls: dict[str, tuple] = {}

    def _recorder(name):
        def _fake(adata_arg, **kwargs):
            calls[name] = (adata_arg, kwargs)
            return f"{name}-result"

        return _fake

    monkeypatch.setattr(
        vision_knn, "compute_knn_weights_anndata", _recorder("compute_knn_weights")
    )
    monkeypatch.setattr(
        vision_phylo, "compute_plasticity_scores", _recorder("compute_plasticity_scores")
    )
    monkeypatch.setattr(vision_phylo, "cluster_cells_tree", _recorder("cluster_cells_tree"))
    monkeypatch.setattr(
        vision_microclusters, "apply_micro_clustering", _recorder("apply_micro_clustering")
    )
    monkeypatch.setattr(vision_microclusters, "pool_matrix_anndata", _recorder("pool_matrix"))
    monkeypatch.setattr(vision_microclusters, "pool_metadata_anndata", _recorder("pool_metadata"))
    monkeypatch.setattr(
        vision_projections, "generate_projections", _recorder("generate_projections")
    )
    monkeypatch.setattr(vision_diffexp, "rank_genes_groups", _recorder("rank_genes_groups"))

    va.tl.compute_knn_weights(K=5)
    va.tl.compute_plasticity_scores(newick="newick")
    va.tl.cluster_cells_tree(newick="newick")
    va.tl.apply_micro_clustering(cells_per_partition=10)
    va.tl.pool_matrix()
    va.tl.pool_metadata()
    va.tl.generate_projections(projection_methods=["tSNE30"])
    va.tl.rank_genes_groups(groupby="condition")

    assert calls["compute_knn_weights"] == (adata, {"K": 5})
    assert calls["compute_plasticity_scores"] == (adata, {"newick": "newick"})
    assert calls["cluster_cells_tree"] == (adata, {"newick": "newick"})
    assert calls["apply_micro_clustering"] == (adata, {"cells_per_partition": 10})
    assert calls["pool_matrix"] == (adata, {})
    assert calls["pool_metadata"] == (adata, {})
    assert calls["generate_projections"] == (adata, {"projection_methods": ["tSNE30"]})
    assert calls["rank_genes_groups"] == (adata, {"groupby": "condition"})

    # An explicit adata argument should override the session's own adata.
    other_adata = _make_adata()
    va.tl.compute_knn_weights(other_adata, K=3)
    assert calls["compute_knn_weights"] == (other_adata, {"K": 3})


def test_cluster_neighbors_are_read_from_the_weight_graph(monkeypatch):
    """setup() searches the neighbors once: clustering reads the nearest ones off the weights."""
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(400, 5))
    weights = vision_knn.compute_knn_weights(latent, K=20, exact=True)
    expected, _ = vision_knn.find_knn(latent, 7, exact=True)
    np.testing.assert_array_equal(vision_knn.nearest_neighbors_from_weights(weights, 7), expected)
    assert vision_knn.nearest_neighbors_from_weights(weights, 21) is None

    adata = _make_adata(n_obs=400)
    adata.obsm["X_pca"] = latent
    searches = []
    find_knn = vision_knn.find_knn
    monkeypatch.setattr(
        vision_knn,
        "find_knn",
        lambda *args, **kwargs: searches.append(1) or find_knn(*args, **kwargs),
    )
    VisionAnalysis(adata).setup(compute_neighbors_on_key="X_pca", exact_knn=True)
    assert len(searches) == 1
    assert adata.obs[CLUSTERS_OBS_KEY].nunique() > 1


def test_find_knn_is_exact_in_low_dimensions(monkeypatch):
    """Up to 3 dimensions the tree search is used even with exact=False (it is faster)."""
    import pynndescent

    def no_approximate_search(*args, **kwargs):
        raise AssertionError("pynndescent used for low-dimensional data")

    monkeypatch.setattr(pynndescent, "NNDescent", no_approximate_search)
    coords = np.random.default_rng(0).random((200, 2))
    idx, dist = vision_knn.find_knn(coords, 5, exact=False)
    expected_idx, expected_dist = vision_knn.find_knn(coords, 5, exact=True)
    np.testing.assert_array_equal(idx, expected_idx)
    np.testing.assert_array_equal(dist, expected_dist)
    with pytest.raises(AssertionError, match="pynndescent"):
        vision_knn.find_knn(np.random.default_rng(0).random((200, 4)), 5, exact=False)


def test_rank_cols_averages_ties():
    """Signature scores are ranked as R VISION's colRanks(ties.method="average")."""
    from scipy.stats import rankdata

    rng = np.random.default_rng(0)
    scores = rng.integers(0, 6, size=(300, 4)).astype(float)  # heavily tied
    scores[:, 3] = rng.normal(size=300)  # no ties
    ranked = vision_signature._rank_cols(scores)
    assert ranked.shape == (4, 300)
    for j in range(4):
        np.testing.assert_array_equal(ranked[j], rankdata(scores[:, j], method="average"))


@pytest.mark.parametrize("dense_fits", [True, False], ids=["dense", "sparse"])
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_signature_scores_on_mps_match_scipy(monkeypatch, dense_fits):
    """On MPS the expression matrix is dense while it fits in the memory budget and sparse COO
    beyond (no CSR support there); both must match the scipy path."""
    from scipy import sparse

    import scviva.utils._device as device_utils
    from scviva.tools.vision.preprocessing.normalization import NormData
    from scviva.tools.vision.tools import signature

    monkeypatch.setattr(signature, "_dense_fits_on_mps", lambda n_bytes: dense_fits)
    sparse_calls = []
    to_sparse = device_utils.to_torch_sparse
    monkeypatch.setattr(
        device_utils,
        "to_torch_sparse",
        lambda *args, **kwargs: sparse_calls.append(1) or to_sparse(*args, **kwargs),
    )

    rng = np.random.default_rng(0)
    n_cells, n_genes = 50, 30
    norm = NormData(
        data=sparse.random(n_cells, n_genes, density=0.3, format="csr", random_state=0),
        gene_offsets=rng.normal(size=n_genes),
        gene_scale_factors=rng.uniform(0.5, 2, size=n_genes),
        cell_offsets=rng.normal(size=n_cells),
        cell_scale_factors=rng.uniform(0.5, 2, size=n_cells),
    )
    sig = rng.choice([-1.0, 0.0, 1.0], size=(n_genes, 5))
    on_mps = signature._batch_sig_eval_norm_torch(norm, sig, "mps", batch_size=2)
    assert bool(sparse_calls) is not dense_fits
    np.testing.assert_allclose(
        on_mps,
        signature._batch_sig_eval_norm_scipy(norm, sig, batch_size=2),
        rtol=1e-4,
        atol=1e-5,
    )


def test_dense_fits_on_mps_budget(monkeypatch):
    """Dense on MPS up to a quarter of the recommended memory limit; sparse when it is unknown."""
    from scviva.tools.vision.tools import signature

    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 1000)
    assert signature._dense_fits_on_mps(250)
    assert not signature._dense_fits_on_mps(251)

    def unavailable():
        raise RuntimeError("MPS not available")

    monkeypatch.setattr(torch.mps, "recommended_max_memory", unavailable)
    assert not signature._dense_fits_on_mps(1)

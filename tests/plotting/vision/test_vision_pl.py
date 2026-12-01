from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scviva.plotting.vision import (
    plot_selection_histplot,
    plot_signature_for_selection,
    plot_vision_autocorrelation,
    plot_vision_de_results,
)


@pytest.fixture
def adata_with_vision_results():
    n_obs, n_sigs = 20, 2
    rng = np.random.default_rng(0)
    X = rng.poisson(1.0, size=(n_obs, 5)).astype(float)
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(n_obs)])
    var = pd.DataFrame(index=[f"gene{i}" for i in range(5)])
    sig_cols = [f"sig{i}" for i in range(n_sigs)]
    obsm = {
        "spatial": rng.random((n_obs, 2)) * 100,
        "vision_signatures": pd.DataFrame(
            rng.normal(size=(n_obs, n_sigs)), columns=sig_cols, index=obs.index
        ),
    }
    adata = AnnData(X=X, obs=obs, var=var, obsm=obsm)

    adata.uns["vision_signature_scores"] = pd.DataFrame(
        {"c_prime": [0.8, -0.3], "fdr": [0.01, 0.2]}, index=sig_cols
    )
    adata.uns["vision_obs_df_scores"] = pd.DataFrame(
        {"c_prime": [0.5], "fdr": [0.04]}, index=["some_obs_col"]
    )

    return adata


def test_plot_signature_for_selection_returns_scatter_artifacts(adata_with_vision_results):
    p, ax, points = plot_signature_for_selection(
        adata_with_vision_results,
        signature="sig0",
        coords_obsm_key="spatial",
        s=10,
        vmin=None,
        vmax=None,
        figsize=(3, 3),
        cmap="viridis",
        colorbar=False,
    )
    assert points.shape == (adata_with_vision_results.n_obs, 2)
    assert ax is not None
    plt.close("all")


def test_plot_selection_histplot_runs_without_error(adata_with_vision_results, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    group = np.zeros(adata_with_vision_results.n_obs, dtype=int)
    group[:10] = 1
    plot_selection_histplot(adata_with_vision_results, signature="sig0", group=group)
    plt.close("all")


@pytest.mark.parametrize("plot_type", ["signatures", "observations"])
def test_plot_vision_autocorrelation_runs_without_error(
    adata_with_vision_results, monkeypatch, plot_type
):
    monkeypatch.setattr(plt, "show", lambda: None)
    plot_vision_autocorrelation(adata_with_vision_results, type=plot_type)
    plt.close("all")


def test_plot_vision_autocorrelation_rejects_invalid_type(adata_with_vision_results):
    with pytest.raises(ValueError, match="observations.*signatures"):
        plot_vision_autocorrelation(adata_with_vision_results, type="bogus")


def test_plot_vision_de_results_reads_the_computed_tables(monkeypatch):
    """The plot reads what ``compute_differential_expression`` writes."""
    from scviva.tools.vision import VisionAnalysis

    rng = np.random.default_rng(0)
    n_obs, n_vars = 120, 30
    obs = pd.DataFrame(
        {
            "group": pd.Categorical(np.tile(["g0", "g1", "g2"], n_obs // 3)),
            "depth": rng.random(n_obs),
        },
        index=[f"cell{i}" for i in range(n_obs)],
    )
    adata = AnnData(
        X=rng.poisson(2.0, size=(n_obs, n_vars)).astype(np.float32),
        obs=obs,
        var=pd.DataFrame(index=[f"gene{i}" for i in range(n_vars)]),
    )
    adata.obsm["X_pca"] = rng.normal(size=(n_obs, 5)).astype(np.float32)
    va = VisionAnalysis(adata)
    va.load_signatures(
        dicts=[{"SIG_A": list(adata.var_names[:10]), "SIG_B": list(adata.var_names[10:20])}]
    )
    va.setup(compute_neighbors_on_key="X_pca", num_neighbors=15, exact_knn=True)
    va.compute_signatures(device="cpu")
    va.compute_differential_expression()

    monkeypatch.setattr(plt, "show", lambda: None)
    for type_, rows in (("signatures", {"SIG_A", "SIG_B"}), ("observations", {"depth"})):
        plt.close("all")
        plot_vision_de_results(adata, type=type_, var="group")
        heatmap = plt.gcf().axes[0]
        assert {t.get_text() for t in heatmap.get_yticklabels()} == rows
        assert [t.get_text() for t in heatmap.get_xticklabels()] == ["g0", "g1", "g2"]
    plt.close("all")

    with pytest.raises(KeyError, match="compute_differential_expression"):
        plot_vision_de_results(adata, type="signatures", var="not_a_column")


def test_plot_vision_de_results_requires_var(adata_with_vision_results):
    with pytest.raises(ValueError, match="var"):
        plot_vision_de_results(adata_with_vision_results, type="signatures", var=None)

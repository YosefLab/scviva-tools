"""Harreman plots and the tables they read."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.stats import pearsonr

import scviva.plotting.harreman.plots as plots
from scviva.tools.harreman.tools.cell_communication import compute_interaction_module_correlation


def _adata(n_obs: int = 6) -> AnnData:
    rng = np.random.default_rng(0)
    adata = AnnData(
        X=np.ones((n_obs, 2)),
        obs=pd.DataFrame(index=[f"spot{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=["gene0", "gene1"]),
    )
    adata.obsm["spatial"] = rng.random((n_obs, 2))
    return adata


def _adata_with_scores() -> AnnData:
    adata = _adata(8)
    rng = np.random.default_rng(1)
    cs = rng.random((8, 2))
    cs_sig = cs.copy()
    cs_sig[:3, 0] = np.nan  # Lactate: significant in the last 5 cells
    cs_sig[:6, 1] = np.nan  # Glucose: significant in 2 cells only
    adata.uns["metabolites"] = ["Lactate", "Glucose"]
    adata.uns["gene_pairs_sig_names"] = ["L_R"]
    adata.uns["interacting_cell_results"] = {
        "p": {
            "m": {"cs": cs, "cs_sig_FDR": cs_sig},
            "gp": {"cs": cs[:, :1], "cs_sig_FDR": cs_sig[:, :1]},
        }
    }
    adata.obsm["module_scores"] = pd.DataFrame(
        {"Module 1": cs[:, 0] + 0.05 * rng.random(8), "Module 2": -cs[:, 1]},
        index=adata.obs_names,
    )
    return adata


def test_interacting_cell_scores_figsize(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(plt, "close", lambda *args: None)
    adata = _adata_with_scores()
    plots.plot_interacting_cell_scores(
        adata,
        interactions=["Lactate"],
        coords_obsm_key="spatial",
        test="parametric",
        figsize=(3, 2),
        s=5,
    )
    assert tuple(plt.gcf().get_size_inches()) == (3, 2)
    matplotlib.pyplot.close("all")


def test_ct_interacting_cell_scores_sums_deconvolved_rows_per_spot(monkeypatch):
    adata = _adata(3)
    # two cell types per spot; spot2 was dropped from the deconvolved data
    deconv = AnnData(
        X=np.ones((4, 2)),
        obs=pd.DataFrame(
            {"barcodes": ["spot0", "spot0", "spot1", "spot1"]},
            index=["spot0_A", "spot0_B", "spot1_A", "spot1_B"],
        ),
    )
    column = "A - B: Lactate"
    for level in ("gp", "m"):
        deconv.obsm[f"ct_interacting_cell_results_p_{level}_cs_df"] = pd.DataFrame(
            {column: [1.0, 2.0, 3.0, 4.0]} if level == "m" else {}, index=deconv.obs_names
        )
    plotted = {}

    def record(adata, scores, interaction, *args):
        plotted[interaction] = scores[interaction]

    monkeypatch.setattr(plots, "plot_interaction", record)
    monkeypatch.setattr(plt, "show", lambda: None)
    uns_before = set(adata.uns)
    plots.plot_ct_interacting_cell_scores(
        adata,
        deconv_adata=deconv,
        interactions=["Lactate"],
        coords_obsm_key="spatial",
        test="parametric",
    )
    assert plotted[column].index.equals(adata.obs_names)
    assert plotted[column].tolist() == [3.0, 7.0, 0.0]
    assert set(adata.uns) == uns_before

    del deconv.obs["barcodes"]
    with pytest.raises(KeyError, match="barcodes"):
        plots.plot_ct_interacting_cell_scores(
            adata,
            deconv_adata=deconv,
            interactions=["Lactate"],
            coords_obsm_key="spatial",
            test="parametric",
        )


def test_interaction_module_correlation_over_significant_cells():
    adata = _adata_with_scores()
    compute_interaction_module_correlation(adata, test="parametric", only_sig_values=True)
    coefs = adata.uns["interaction_module_correlation_coefs"]
    pvals = adata.uns["interaction_module_correlation_pvals"]
    assert coefs.columns.tolist() == ["Lactate", "Glucose"]

    cs = adata.uns["interacting_cell_results"]["p"]["m"]["cs"]
    module = adata.obsm["module_scores"]["Module 1"].to_numpy()
    r, p = pearsonr(cs[3:, 0], module[3:])
    assert coefs.loc["Module 1", "Lactate"] == pytest.approx(r)
    assert pvals.loc["Module 1", "Lactate"] == pytest.approx(p)
    # fewer than 3 significant cells: not tested
    assert (coefs["Glucose"] == 0).all()
    assert (pvals["Glucose"] == 1).all()


def test_correlation_method_is_stored_per_analysis(monkeypatch):
    adata = _adata_with_scores()
    # as left by integrate_vision_hotspot_results(cor_method="pearson")
    adata.uns["sig_mod_correlation_method"] = "pearson"
    compute_interaction_module_correlation(adata, test="parametric", cor_method="spearman")
    assert adata.uns["interaction_module_correlation_method"] == "spearman"
    assert adata.uns["sig_mod_correlation_method"] == "pearson"
    assert "cor_method" not in adata.uns

    monkeypatch.setattr(plt, "show", lambda: None)
    plots.plot_interaction_module_correlation(adata)
    labels = [ax.get_ylabel() for ax in plt.gcf().axes]
    assert "Spearman R" in labels
    assert "Pearson R" not in labels
    plt.close("all")


@pytest.mark.parametrize(
    ("plot", "key", "stat"),
    [
        (plots.plot_sig_mod_correlation, "sig_mod_correlation", "coefs"),
        (plots.plot_sig_mod_enrichment, "sig_mod_enrichment", "stats"),
    ],
)
def test_signature_module_plots(monkeypatch, plot, key, stat):
    """The plots of integrate_vision_hotspot_results draw its signatures x modules tables."""
    monkeypatch.setattr(plt, "show", lambda: None)
    adata = _adata()
    with pytest.raises(ValueError, match="integrate_vision_hotspot_results"):
        plot(adata)

    signatures, modules = ["SIG_A", "SIG_B", "SIG_C"], ["Module 1", "Module 2"]
    values = pd.DataFrame(
        [[0.9, -0.2], [-0.7, 0.1], [0.3, 0.8]], index=signatures, columns=modules
    )
    fdr = pd.DataFrame(
        [[0.001, 0.9], [0.01, 0.8], [0.7, 0.0001]], index=signatures, columns=modules
    )
    adata.uns[f"{key}_{stat}"] = values
    adata.uns[f"{key}_FDR"] = fdr
    adata.uns["sig_mod_correlation_method"] = "spearman"
    plot(adata)
    stars = sorted(t.get_text() for ax in plt.gcf().axes for t in ax.texts if t.get_text())
    assert stars == ["*", "**", "***"]
    plt.close("all")

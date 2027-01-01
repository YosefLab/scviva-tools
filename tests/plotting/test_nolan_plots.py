from __future__ import annotations

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.patches import Wedge

import scviva
from scviva.plotting.nolan import _contact_fractions


@pytest.fixture
def adata():
    """Two overlapping slides with the bands A | B | C (C is absent from slide 2)."""
    grid = np.stack(np.meshgrid(np.arange(12.0), np.arange(12.0)), -1).reshape(-1, 2)
    band = np.array(["A", "B", "C"])[(grid[:, 0] // 4).astype(int)]
    second = np.where(band == "C", "B", band)
    adata = ad.AnnData(np.zeros((2 * len(grid), 1), dtype=np.float32))
    adata.obsm["spatial"] = np.concatenate([grid, grid])
    adata.obs["nolan_niche"] = pd.Categorical(np.r_[band, second])
    adata.obs["slide"] = pd.Categorical(["s1"] * len(grid) + ["s2"] * len(grid))
    adata.uns["nolan_niche"] = {"spatial_key": "spatial", "sample_key": "slide"}
    yield adata
    plt.close("all")


def test_composition_heatmap_and_bars(adata):
    ax = scviva.pl.nolan.niche_composition(adata, "slide", normalize="category")
    np.testing.assert_allclose(
        ax.collections[0].get_array().reshape(2, 3), [[1 / 3, 1 / 3, 1 / 3], [1 / 3, 2 / 3, 0]]
    )
    adata.uns["nolan_niche_colors"] = ["#ff0000", "#00ff00", "#0000ff"]
    ax = scviva.pl.nolan.niche_composition(adata, "slide", normalize="category", kind="bar")
    assert [to_hex(c[0].get_facecolor()) for c in ax.containers] == [
        "#ff0000",
        "#00ff00",
        "#0000ff",
    ]
    with pytest.raises(KeyError, match="missing"):
        scviva.pl.nolan.niche_composition(adata, "missing")


def test_contacts_follow_the_tissue_and_do_not_cross_slides(adata):
    niches = adata.obs["nolan_niche"]
    xy, slide = adata.obsm["spatial"], np.asarray(adata.obs["slide"])
    first = slide == "s1"
    alone = _contact_fractions(niches[first], xy[first], slide[first], 4)
    assert alone[0, 1] == 1  # A only touches B
    assert alone[0, 2] == 0
    np.testing.assert_allclose(alone[1, [0, 2]].sum(), 1)
    # The slides overlap: moving one away must not change the contacts.
    moved = xy + np.where(slide == "s2", 1e3, 0)[:, None]
    np.testing.assert_allclose(
        _contact_fractions(niches, xy, slide, 4), _contact_fractions(niches, moved, slide, 4)
    )


@pytest.mark.parametrize("category_key", [None, "slide"])
def test_niche_graph(adata, category_key):
    ax = scviva.pl.nolan.niche_graph(adata, category_key=category_key, n_neighbors=4)
    assert len(ax.lines) == 2  # A-B and B-C
    assert {text.get_text() for text in ax.texts} == {"A", "B", "C"}
    # Pies: A and B are on both slides, C on one.
    n_wedges = sum(isinstance(patch, Wedge) for patch in ax.patches)
    assert n_wedges == (3 if category_key is None else 5)


def test_niche_graph_without_edges(adata):
    ax = scviva.pl.nolan.niche_graph(adata, min_fraction=1.1)
    assert len(ax.lines) == 0
    assert np.isfinite([text.xy for text in ax.texts]).all()


def test_niche_graph_with_many_niches():
    # The category codes of pandas are int8, whose products overflow from 12 niches on.
    n = 20
    xy = np.stack(np.meshgrid(np.arange(4.0 * n), np.arange(4.0)), -1).reshape(-1, 2)
    adata = ad.AnnData(np.zeros((len(xy), 1), dtype=np.float32))
    adata.obsm["spatial"] = xy
    adata.obs["nolan_niche"] = pd.Categorical((xy[:, 0] // 4).astype(int).astype(str))
    ax = scviva.pl.nolan.niche_graph(adata, n_neighbors=4)
    assert len(ax.lines) == n - 1
    plt.close("all")

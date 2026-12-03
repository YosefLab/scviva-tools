"""Micro-pooling, 2-D projections and the permutation PCA of VisionAnalysis, run for real."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba_cache"))

from scviva.tools.vision._analysis import VisionAnalysis
from scviva.tools.vision.tools import microclusters


@pytest.fixture
def adata():
    rng = np.random.default_rng(0)
    n_obs, n_vars = 240, 40
    centers = rng.normal(size=(4, 6)) * 5
    labels = np.repeat(np.arange(4), n_obs // 4)
    obs = pd.DataFrame(
        {"group": pd.Categorical(labels.astype(str)), "depth": rng.random(n_obs)},
        index=[f"cell{i}" for i in range(n_obs)],
    )
    adata = AnnData(
        X=csr_matrix(rng.poisson(2.0, size=(n_obs, n_vars)).astype(np.float32)),
        obs=obs,
        var=pd.DataFrame(index=[f"gene{i}" for i in range(n_vars)]),
    )
    adata.obsm["X_pca"] = (centers[labels] + rng.normal(size=(n_obs, 6))).astype(np.float32)
    return adata


def test_pool_cells_partitions_every_cell_once(adata):
    va = VisionAnalysis(adata)
    va.pool_cells(cells_per_partition=10, filter_input=False, latent_space_key="X_pca")
    pools = adata.uns["micro_clusters"]
    members = np.sort(np.concatenate([np.asarray(cells) for cells in pools.values()]))
    assert members.tolist() == sorted(adata.obs_names)
    assert 10 <= len(pools) <= adata.n_obs // 3  # about n_obs / cells_per_partition pools

    pooled = va.tl.pool_matrix()
    assert pooled.shape == (len(pools), adata.n_vars)
    first = next(iter(pools.values()))
    expected = np.asarray(adata[list(first)].X.mean(axis=0)).ravel()
    np.testing.assert_allclose(np.asarray(pooled)[0], expected, rtol=1e-5)

    meta = va.tl.pool_metadata()
    assert len(meta) == len(pools)
    assert {"group", "depth"} <= set(meta.columns)


def test_micro_clusters_keep_separated_groups_apart(adata):
    pools = microclusters.apply_micro_clustering(
        adata, cells_per_partition=10, filter_input=False, latent_space_key="X_pca"
    )
    group = adata.obs["group"]
    purity = [
        group.loc[list(cells)].value_counts(normalize=True).iloc[0] for cells in pools.values()
    ]
    assert np.mean(purity) > 0.95


@pytest.mark.parametrize("method", ["tSNE10", "ISOMap", "ICA", "RBFPCA"])
def test_generate_projections(adata, method):
    VisionAnalysis(adata).generate_projections(methods=[method])
    coords = np.asarray(
        adata.obsm[f"X_{method}"] if f"X_{method}" in adata.obsm else adata.obsm[method]
    )
    assert coords.shape == (adata.n_obs, 2)
    assert np.isfinite(coords).all()
    assert coords.std(axis=0).min() > 0


def test_generate_projections_rejects_unknown_method(adata):
    with pytest.raises(ValueError, match="nope"):
        VisionAnalysis(adata).generate_projections(methods=["nope"])


def test_compute_latent_space_with_permutation_wpca(adata):
    del adata.obsm["X_pca"]
    # filters=("threshold",): the Fano filter keeps no gene of this unstructured Poisson data
    VisionAnalysis(adata).compute_latent_space(
        max_components=5, use_permutation_wpca=True, filters=("threshold",)
    )
    pca = adata.obsm["X_pca"]
    assert pca.shape[0] == adata.n_obs
    assert 1 <= pca.shape[1] <= 5
    assert np.isfinite(pca).all()

"""Golden-output (characterization) tests for the AnnData-based CCC entry points.

These tests lock in the numeric output of `compute_cell_communication` and
`compute_ct_cell_communication` (which run `run_cell_communication_analysis` and
`run_ct_cell_communication_analysis` internally) on a small seeded dataset, against the
checked-in snapshot `data/cell_communication_golden.npz`.

If an assertion fails, the output changed: do not regenerate the snapshot unless the change is
intentional and documented in the changelog.

`model="none"` (no centering) is used throughout, so the snapshot does not depend on the count
models.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scviva.tools import HarremanAnalysis
from scviva.tools.harreman.tools.cell_communication import (
    compute_cell_communication,
    compute_ct_cell_communication,
    compute_gene_pairs,
)

GOLDEN_PATH = Path(__file__).parent / "data" / "cell_communication_golden.npz"


def _ccc_ready_adata(ct_specific: bool) -> AnnData:
    """8 genes (2 LR pairs), 40 cells, 2 cell types, deterministic kNN graph."""
    n_obs = 40
    gene_names = [f"gene{i}" for i in range(8)]
    rng = np.random.default_rng(0)
    X = rng.poisson(2.0, size=(n_obs, len(gene_names))).astype(float)
    obs = pd.DataFrame(
        {"cell_type": pd.Categorical(["A", "B"] * (n_obs // 2))},
        index=[f"cell{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=gene_names)
    obsm = {"spatial": rng.uniform(0, 100, size=(n_obs, 2))}
    adata = AnnData(X=X, obs=obs, var=var, obsm=obsm)

    database = pd.DataFrame(0.0, index=gene_names, columns=["pair0", "pair1"])
    database.loc["gene0", "pair0"] = 1.0  # ligand
    database.loc["gene1", "pair0"] = -1.0  # receptor
    database.loc["gene2", "pair1"] = 1.0  # ligand
    database.loc["gene3", "pair1"] = -1.0  # receptor
    adata.varm["database"] = database
    adata.uns["database"] = "LR"
    adata.uns["ligand"] = pd.DataFrame({0: ["gene0", "gene2"]}, index=["pair0", "pair1"])
    adata.uns["receptor"] = pd.DataFrame({0: ["gene1", "gene3"]}, index=["pair0", "pair1"])

    HarremanAnalysis(adata).tl.compute_knn_graph(compute_neighbors_on_key="spatial", n_neighbors=5)

    compute_gene_pairs(
        adata,
        cell_type_key="cell_type" if ct_specific else None,
        ct_specific=ct_specific,
        verbose=False,
    )
    return adata


@pytest.fixture(scope="module")
def golden_snapshots():
    return np.load(GOLDEN_PATH, allow_pickle=True)


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)


def test_compute_cell_communication_golden(golden_snapshots):
    adata = _ccc_ready_adata(ct_specific=False)
    compute_cell_communication(
        adata,
        model="none",
        M=20,
        seed=0,
        test="both",
        check_analytic_null=False,
        device="cpu",
        verbose=False,
    )
    p_gp = adata.uns["ccc_results"]["p"]["gp"]
    _close(p_gp["cs"], golden_snapshots["compute_cell_communication_p_scores"])
    _close(p_gp["Z_FDR"], golden_snapshots["compute_cell_communication_p_fdr"])
    # gene x gene Z-score matrix written by run_cell_communication_analysis
    _close(adata.uns["lc_zs"].values, golden_snapshots["run_cell_communication_analysis_lc_zs"])


def test_compute_ct_cell_communication_golden(golden_snapshots):
    """compute_ct_cell_communication (which runs run_ct_cell_communication_analysis): the
    parametric gene-pair scores and the per-cell-type-pair node degrees uns["D"]."""
    adata = _ccc_ready_adata(ct_specific=True)
    compute_ct_cell_communication(
        adata,
        model="none",
        cell_type_key="cell_type",
        M=20,
        seed=0,
        test="both",
        check_analytic_null=False,
        device="cpu",
        verbose=False,
    )
    _close(
        adata.uns["ct_ccc_results"]["p"]["gp"]["cs"],
        golden_snapshots["compute_ct_cell_communication_p_scores"],
    )
    # per-cell-type-pair node degrees written by run_ct_cell_communication_analysis
    _close(adata.uns["D"], golden_snapshots["run_ct_cell_communication_analysis_D"])

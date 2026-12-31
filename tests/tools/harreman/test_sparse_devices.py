"""Harreman on devices without sparse CSR support (MPS).

There the spatial weights are held as sparse COO instead of CSR (``scviva.utils._device``). Every
entry point that builds them runs on CPU, then (a) on CPU forced onto the COO path, which runs on
every platform, and (b) on MPS when available, and must give the same parametric results. MPS
computes in float32, hence the looser tolerance.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData

import scviva.tools.harreman as harreman
import scviva.utils._device as device_utils
from scviva.tools import HarremanAnalysis

MPS = torch.backends.mps.is_available()
TARGETS = [
    pytest.param("coo", id="cpu-coo"),
    pytest.param("mps", id="mps", marks=pytest.mark.skipif(not MPS, reason="requires MPS")),
]


@pytest.fixture
def target(request, monkeypatch):
    """The device to compare against CPU; ``"coo"`` is CPU without sparse CSR support."""
    if request.param == "coo":
        monkeypatch.setattr(device_utils, "_supports_sparse_csr", lambda device_type: False)
        return "cpu"
    return "mps"


def _close(actual, expected, device):
    rtol, atol = (1e-3, 1e-4) if device == "mps" else (1e-10, 1e-12)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=rtol, atol=atol)


def _adata(ct_specific=False):
    """40 cells, 8 genes (2 ligand-receptor pairs), 2 cell types, 5-NN spatial graph."""
    rng = np.random.default_rng(0)
    genes = [f"gene{i}" for i in range(8)]
    adata = AnnData(
        X=rng.poisson(2.0, size=(40, 8)).astype(float),
        obs=pd.DataFrame(
            {"cell_type": pd.Categorical(["A", "B"] * 20)}, index=[f"c{i}" for i in range(40)]
        ),
        var=pd.DataFrame(index=genes),
        obsm={"spatial": rng.uniform(0, 100, size=(40, 2))},
    )
    db = pd.DataFrame(0.0, index=genes, columns=["pair0", "pair1"])
    db.loc[["gene0", "gene2"], ["pair0", "pair1"]] = np.diag([1.0, 1.0])
    db.loc[["gene1", "gene3"], ["pair0", "pair1"]] = np.diag([-1.0, -1.0])
    adata.varm["database"] = db
    adata.uns["database"] = "LR"
    adata.uns["ligand"] = pd.DataFrame({0: ["gene0", "gene2"]}, index=["pair0", "pair1"])
    adata.uns["receptor"] = pd.DataFrame({0: ["gene1", "gene3"]}, index=["pair0", "pair1"])
    HarremanAnalysis(adata).tl.compute_knn_graph(compute_neighbors_on_key="spatial", n_neighbors=5)
    harreman.tl.compute_gene_pairs(
        adata,
        cell_type_key="cell_type" if ct_specific else None,
        ct_specific=ct_specific,
        verbose=False,
    )
    return adata


def _hotspot(device):
    adata = _adata()
    ha = HarremanAnalysis(adata)
    ha.hs.compute_local_autocorrelation(model="danb", device=device)
    ha.hs.compute_local_correlation(genes=adata.var_names.tolist(), device=device)
    return adata


@pytest.mark.parametrize("target", TARGETS, indirect=True)
def test_local_autocorrelation_and_correlation(target):
    ref, out = _hotspot("cpu"), _hotspot(target)
    cols = ["C", "Z"]
    _close(
        out.uns["gene_autocorrelation_results"][cols],
        ref.uns["gene_autocorrelation_results"][cols],
        target,
    )
    _close(out.uns["lc_zs"], ref.uns["lc_zs"], target)


@pytest.mark.parametrize("target", TARGETS, indirect=True)
def test_module_scores(target):
    adata = _hotspot("cpu")
    HarremanAnalysis(adata).hs.create_modules(min_gene_threshold=2)
    scores = {}
    for device in ("cpu", target):
        HarremanAnalysis(adata).hs.calculate_module_scores(device=device)
        scores[device] = adata.obsm["module_scores"].copy()
    _close(scores[target], scores["cpu"], target)


def _ccc(device, ct_specific):
    adata = _adata(ct_specific)
    kwargs = {"model": "none", "M": 20, "seed": 0, "test": "both", "device": device}
    if ct_specific:
        harreman.tl.compute_ct_cell_communication(adata, cell_type_key="cell_type", **kwargs)
    else:
        harreman.tl.compute_cell_communication(adata, **kwargs)
    harreman.tl.select_significant_interactions(
        adata, ct_aware=ct_specific, test="parametric", use_FDR=False, threshold=1.01
    )
    if ct_specific:
        harreman.tl.compute_ct_interacting_cell_scores(
            adata, test="parametric", restrict_significance="both", device=device
        )
        return adata.uns["ct_ccc_results"], adata.uns["ct_interacting_cell_results"]
    harreman.tl.compute_interacting_cell_scores(
        adata, test="parametric", compute_significance=None, device=device
    )
    return adata.uns["ccc_results"], adata.uns["interacting_cell_results"]


@pytest.mark.parametrize("ct_specific", [False, True], ids=["agnostic", "cell_type"])
@pytest.mark.parametrize("target", TARGETS, indirect=True)
def test_cell_communication_and_interacting_cell_scores(target, ct_specific):
    (ref_ccc, ref_ics), (out_ccc, out_ics) = _ccc("cpu", ct_specific), _ccc(target, ct_specific)
    for key in ("cs", "Z"):
        _close(out_ccc["p"]["gp"][key], ref_ccc["p"]["gp"][key], target)
    _close(out_ics["p"]["gp"]["cs"], ref_ics["p"]["gp"]["cs"], target)

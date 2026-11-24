"""Calibration of the cell-type-aware parametric test (fix_ct) against its own permutation null.

With ``fix_ct``, gene a is held fixed in the sender type t and gene b is permuted within the
receiver type u (``compute_ct_cell_communication(test="both", center_counts_for_np_test=True)``
runs exactly that permutation). With c_j = sum_i w_ij x_{a,i}, the score is sum_j c_j x_{b,j}, so
its variance given x_a is sum_j c_j^2. The data below are chosen so that the earlier diagonal,
column-indexed second moment fails: gene a is spatially autocorrelated (cross terms) or expressed
only in the sender type (the column formula is then 0).
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from scipy.stats import norm

import scviva.tools.harreman as harreman
from scviva.tools.harreman.tools.cell_communication._ct_ccc_scoring import standardize_ct_counts

N_CELLS = 1500
M = 400
CT_PAIRS = [("T", "T"), ("T", "U"), ("U", "T"), ("U", "U")]


def _data(seed=0, fix_ct="all"):
    rng = np.random.default_rng(seed)
    radius = np.sqrt(N_CELLS * 100.0 / np.pi)
    r = radius * np.sqrt(rng.random(N_CELLS))
    theta = 2 * np.pi * rng.random(N_CELLS)
    xy = np.c_[r * np.cos(theta), r * np.sin(theta)]

    def field(length):
        omega = rng.normal(0, 1 / length, size=(100, 2))
        phase = rng.uniform(0, 2 * np.pi, 100)
        f = np.cos(xy @ omega.T + phase).sum(1)
        return (f - f.mean()) / f.std()

    is_t = rng.random(N_CELLS) < 0.2
    cols, names, pairs, metabolites = [], [], [], {}
    for k in range(4):
        shared = field(30.0)
        for kind in ("smooth", "tonly"):
            if kind == "smooth":  # both a genes of the metabolite follow one spatial field
                a1, a2 = (rng.poisson(np.exp(0.8 * shared)) for _ in range(2))
            else:  # sender-only gene a
                a1, a2 = (np.where(is_t, rng.poisson(2.0, N_CELLS), 0) for _ in range(2))
            b = rng.poisson(1.0, N_CELLS)
            base = f"{kind}{k}"
            cols += [a1, a2, b]
            names += [f"{base}_A1", f"{base}_A2", f"{base}_B"]
            p1, p2 = (f"{base}_A1", f"{base}_B"), (f"{base}_A2", f"{base}_B")  # share gene b
            pairs += [p1, p2]
            metabolites[base] = {"gene_pair": [p1, p2], "gene_type": [("LIG", "REC")] * 2}
    for k in range(4):  # both orientations of one LR pair in a metabolite (as with ct_specific)
        lig, rec = rng.poisson(np.exp(0.5 * field(30.0))), rng.poisson(1.0, N_CELLS)
        base = f"rev{k}"
        cols += [lig, rec]
        names += [f"{base}_L", f"{base}_R"]
        p1, p2 = (f"{base}_L", f"{base}_R"), (f"{base}_R", f"{base}_L")
        pairs += [p1, p2]
        metabolites[base] = {"gene_pair": [p1, p2], "gene_type": [("LIG", "REC"), ("REC", "LIG")]}
    x = np.column_stack(cols).astype(float)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame(
            {"lab": pd.Categorical(np.where(is_t, "T", "U"))},
            index=[f"c{i}" for i in range(N_CELLS)],
        ),
        var=pd.DataFrame(index=names),
    )
    adata.layers["counts"] = x.copy()
    adata.obsm["spatial"] = xy
    harreman.tl.compute_knn_graph(
        adata,
        compute_neighbors_on_key="spatial",
        distances_obsp_key=None,
        weighted_graph=False,
        neighborhood_radius=15.0,
        n_neighbors=None,
        neighborhood_factor=3,
        sample_key=None,
        tree=None,
    )
    adata.uns.update(
        {
            "fix_ct": fix_ct,
            "cell_type_key": "lab",
            "gene_pairs": pairs,
            "cell_type_pairs": list(CT_PAIRS),
            "gene_pairs_per_ct_pair": {ct: list(pairs) for ct in CT_PAIRS},
            "gene_pairs_per_metabolite": metabolites,
        }
    )
    harreman.tl.compute_ct_cell_communication(
        adata,
        layer_key_p_test="counts",
        layer_key_np_test="counts",
        model="normal",
        cell_type_key="lab",
        center_counts_for_np_test=True,
        M=M,
        seed=seed,
        test="both",
        check_analytic_null=True,
        device=torch.device("cpu"),
    )
    return adata


@pytest.fixture(scope="module")
def adata():
    return _data()


@pytest.fixture(scope="module")
def adata_joint():
    """fix_ct=None: both genes' cells permuted jointly within each cell type."""
    return _data(fix_ct=None)


def _level(adata, level):
    res = adata.uns["ct_ccc_results"]
    cs = np.asarray(res["p"][level]["cs"], dtype=float)
    z = np.asarray(res["p"][level]["Z"], dtype=float)
    perm = np.asarray(res["np"][level]["perm_cs"], dtype=float)
    zperm = np.asarray(res["np"]["analytic_null"][f"{level}_zs_perm"], dtype=float)
    keep = np.abs(perm).max(axis=2) > 1e-9  # drop identically-zero scores
    with np.errstate(divide="ignore", invalid="ignore"):
        eg2 = (cs / z) ** 2
    return cs, eg2, perm, zperm, keep


def test_gene_pair_second_moment_is_full_conditional_variance(adata):
    """EG2 equals sum_j (sum_i w_ij x_{a,i})^2, with gene a at the sender (row) cell."""
    cells, genes = adata.uns["cells"], adata.uns["genes"]
    counts = torch.tensor(adata[cells, genes].layers["counts"], dtype=torch.float64).T.contiguous()
    cell_types = adata.obs["lab"].loc[cells]
    x_a = torch.stack([counts[i] for i, _ in adata.uns["gene_pairs_ind"]])
    x_a = standardize_ct_counts(adata, x_a, "normal", counts.sum(dim=0), False, cell_types).numpy()
    weights = adata.obsp["weights"].tocsr()
    labels = cell_types.to_numpy().astype(str)
    cs, eg2, *_ = _level(adata, "gp")
    for k, (t, u) in enumerate(CT_PAIRS):
        w_tu = sp.csr_matrix(
            weights.multiply((labels == t)[:, None]).multiply((labels == u)[None, :])
        )
        expected = np.asarray(w_tu.T @ x_a.T) ** 2
        expected = expected.sum(axis=0)
        ok = expected > 0
        # cs is stored in float32, so EG2 recovered from (cs / Z)^2 carries ~1e-7 relative error
        np.testing.assert_allclose(eg2[k, ok], expected[ok], rtol=1e-4)


def test_gene_pair_test_is_calibrated(adata):
    _, eg2, perm, zperm, keep = _level(adata, "gp")
    ratio = perm.var(axis=2, ddof=1)[keep] / eg2[keep]
    assert 0.85 < np.median(ratio) < 1.18, np.median(ratio)
    assert np.all((ratio > 0.6) & (ratio < 1.6)), (ratio.min(), ratio.max())
    false_pos_rate = (zperm[keep] > norm.isf(0.05)).mean()
    assert 0.03 < false_pos_rate < 0.075, false_pos_rate


def test_metabolite_test_is_calibrated(adata):
    """Each metabolite sums two gene pairs that share gene b and have co-expressed a genes, so the
    metabolite variance needs the covariance between its gene pairs, not only their sum."""
    _, eg2, perm, zperm, keep = _level(adata, "m")
    ratio = perm.var(axis=2, ddof=1)[keep] / eg2[keep]
    assert 0.85 < np.median(ratio) < 1.18, np.median(ratio)
    assert np.all((ratio > 0.6) & (ratio < 1.6)), (ratio.min(), ratio.max())
    false_pos_rate = (zperm[keep] > norm.isf(0.05)).mean()
    assert 0.03 < false_pos_rate < 0.075, false_pos_rate


def test_gene_pair_test_is_calibrated_joint_permutation(adata_joint):
    _, eg2, perm, zperm, keep = _level(adata_joint, "gp")
    ratio = perm.var(axis=2, ddof=1)[keep] / eg2[keep]
    assert 0.85 < np.median(ratio) < 1.18, np.median(ratio)
    false_pos_rate = (zperm[keep] > norm.isf(0.05)).mean()
    assert 0.03 < false_pos_rate < 0.075, false_pos_rate


def test_metabolite_test_is_calibrated_joint_permutation(adata_joint):
    """With fix_ct=None the metabolite variance needs Wtot2 * corr_t(a_p, a_q) * corr_u(b_p, b_q)
    between its gene pairs (here: shared gene b, co-expressed a genes)."""
    _, eg2, perm, zperm, keep = _level(adata_joint, "m")
    ratio = perm.var(axis=2, ddof=1)[keep] / eg2[keep]
    assert 0.85 < np.median(ratio) < 1.18, np.median(ratio)
    assert np.all((ratio > 0.6) & (ratio < 1.6)), (ratio.min(), ratio.max())
    false_pos_rate = (zperm[keep] > norm.isf(0.05)).mean()
    assert 0.03 < false_pos_rate < 0.075, false_pos_rate

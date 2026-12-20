"""Calibration of the cell-type-aware parametric test (fix_ct) against its own permutation null.

With ``fix_ct``, gene a is held fixed in the sender type t and gene b is permuted within the
receiver type u (``compute_ct_cell_communication(test="both", center_counts_for_np_test=True)``
runs exactly that permutation). With c_j = sum_i w_ij x_{a,i}, the score is sum_j c_j x_{b,j}, so
its null mean is mean_u(x_b) * sum_j c_j and its variance var_u(x_b) * sum_j (c_j - cbar)^2 (sample
variance over the n_u receiver cells). The data below are chosen so that the earlier diagonal,
column-indexed second moment fails: gene a is spatially autocorrelated (cross terms) or expressed
only in the sender type (the column formula is then 0). With the bernoulli model the standardised
values are not mean 0 within a cell type, so the null mean is not 0 either.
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


def _data(seed=0, fix_ct="all", model="normal"):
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
        model=model,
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
def adata_bernoulli():
    return _data(model="bernoulli")


@pytest.fixture(scope="module")
def adata_joint():
    """fix_ct=None: both genes' cells permuted jointly within each cell type."""
    return _data(fix_ct=None)


@pytest.fixture(scope="module")
def adata_joint_bernoulli():
    """fix_ct=None with the bernoulli model: the standardised values are not mean 0 / variance 1
    within a cell type, so the null mean of a score is not 0 and its variance is not Wtot2."""
    return _data(fix_ct=None, model="bernoulli")


def _perm_z(adata, level):
    """Z-scores of the permutation scores under the parametric moments, nonzero scores only."""
    res = adata.uns["ct_ccc_results"]
    perm = np.asarray(res["np"][level]["perm_cs"], dtype=float)
    zperm = np.asarray(res["np"]["analytic_null"][f"{level}_zs_perm"], dtype=float)
    keep = np.abs(perm).max(axis=2) > 1e-9  # drop identically-zero scores
    return zperm[keep]


def _assert_calibrated(zperm, all_ratios=True):
    """Permutation Z has mean ~0 and variance ~1 per test, and a nominal tail rate overall."""
    ratio = zperm.var(axis=1, ddof=1)  # var(perm) / EG2
    bias = np.abs(zperm.mean(axis=1))  # |mean(perm) - EG| / sqrt(EG2)
    assert 0.85 < np.median(ratio) < 1.18, np.median(ratio)
    if all_ratios:
        assert np.all((ratio > 0.6) & (ratio < 1.6)), (ratio.min(), ratio.max())
    # M = 400 permutations: the standard error of a mean is 0.05
    assert bias.max() < 0.25, bias.max()
    false_pos_rate = (zperm > norm.isf(0.05)).mean()
    assert 0.03 < false_pos_rate < 0.075, false_pos_rate


def _standardized(adata, rows, model):
    cells, genes = adata.uns["cells"], adata.uns["genes"]
    counts = torch.tensor(adata[cells, genes].layers["counts"], dtype=torch.float64).T.contiguous()
    x = torch.stack([counts[i] for i in rows])
    return standardize_ct_counts(
        adata, x, model, counts.sum(dim=0), False, adata.obs["lab"].loc[cells]
    ).numpy()


@pytest.mark.parametrize(
    ("fixture", "model"), [("adata", "normal"), ("adata_bernoulli", "bernoulli")]
)
def test_gene_pair_z_uses_exact_permutation_moments(fixture, model, request):
    """Z = (cs - EG) / sqrt(EG2) with the exact permutation moments, gene a at the sender:
    EG = mean_u(x_b) sum_j c_j, EG2 = var_u(x_b) sum_j (c_j - cbar)^2 (sample variance)."""
    adata = request.getfixturevalue(fixture)
    pairs_ind = adata.uns["gene_pairs_ind"]
    x_a = _standardized(adata, [i for i, _ in pairs_ind], model)
    x_b = _standardized(adata, [j for _, j in pairs_ind], model)
    weights = adata.obsp["weights"].tocsr()
    labels = adata.obs["lab"].loc[adata.uns["cells"]].to_numpy().astype(str)
    res = adata.uns["ct_ccc_results"]["p"]["gp"]
    cs, z = np.asarray(res["cs"], dtype=float), np.asarray(res["Z"], dtype=float)
    for k, (t, u) in enumerate(CT_PAIRS):
        w_tu = sp.csr_matrix(
            weights.multiply((labels == t)[:, None]).multiply((labels == u)[None, :])
        )
        c = np.asarray(w_tu.T @ x_a.T)[labels == u]  # receiver cells x gene pairs
        y = x_b[:, labels == u]
        c_c, y_c = c - c.mean(axis=0), y - y.mean(axis=1, keepdims=True)
        var = y.var(axis=1, ddof=1) * (c_c**2).sum(axis=0)
        ok = var > 1e-12
        np.testing.assert_allclose(
            cs[k], (x_a * (w_tu @ x_b.T).T).sum(axis=1), rtol=1e-9, atol=1e-9
        )
        # cs - EG = sum_j (c_j - cbar)(y_j - ybar) = cs - mean_u(y) * sum_j c_j
        num = (c_c * y_c.T).sum(axis=0)
        np.testing.assert_allclose(cs[k] - y.mean(axis=1) * c.sum(axis=0), num, atol=1e-9)
        np.testing.assert_allclose(z[k, ok], num[ok] / np.sqrt(var[ok]), rtol=1e-6)


def test_gene_pair_test_is_calibrated(adata):
    _assert_calibrated(_perm_z(adata, "gp"))


def test_metabolite_test_is_calibrated(adata):
    """Each metabolite sums two gene pairs that share gene b and have co-expressed a genes, so the
    metabolite variance needs the covariance between its gene pairs, not only their sum."""
    _assert_calibrated(_perm_z(adata, "m"))


@pytest.mark.parametrize("level", ["gp", "m"])
def test_bernoulli_test_is_calibrated(adata_bernoulli, level):
    """Binarised sender-only genes have a nonzero standardised value in the other type, and the
    binarised b genes are not mean 0 within a type: the null mean of the score is not 0."""
    _assert_calibrated(_perm_z(adata_bernoulli, level))


def test_gene_pair_test_is_calibrated_joint_permutation(adata_joint):
    _assert_calibrated(_perm_z(adata_joint, "gp"))


def test_metabolite_test_is_calibrated_joint_permutation(adata_joint):
    """With fix_ct=None the metabolite variance needs Wtot2 * corr_t(a_p, a_q) * corr_u(b_p, b_q)
    between its gene pairs (here: shared gene b, co-expressed a genes)."""
    _assert_calibrated(_perm_z(adata_joint, "m"))


@pytest.mark.parametrize("level", ["gp", "m"])
def test_bernoulli_test_is_calibrated_joint_permutation(adata_joint_bernoulli, level):
    """The default null with the bernoulli model (Slide-seq lung in Fig S2: the z-test called 46%
    of the ct-aware gene-pair tests significant vs 10% for the permutation test)."""
    _assert_calibrated(_perm_z(adata_joint_bernoulli, level))

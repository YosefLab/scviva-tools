"""Spot-preserving permutation null of the cell type-aware test on deconvolved data.

Each spot holds one observation per cell type present (as built by ``setup_deconv_adata``). In
the null data below, gene a in type T and gene b in type U share a spot-level random effect (as
deconvolved values of one spot share its counts and latent) but have no spatial structure: there
is no communication between spots. Intra-spot edges then make the scores large under the
``"cell_type"`` permutation, which breaks the pairing within spots; ``permutation="spot"`` keeps
it and is calibrated. A spatially smooth shared field (communication between neighbouring spots)
stays detectable.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

import scviva.tools.harreman as harreman
from scviva.tools.harreman.tools.cell_communication._ct_ccc_scoring import _SpotPermutation

CT_PAIRS = [("T", "U"), ("T", "T"), ("U", "U")]
N_PAIRS = 40
M = 200


def _field(xy, rng, length):
    omega = rng.normal(0, 1 / length, size=(60, 2))
    phase = rng.uniform(0, 2 * np.pi, 60)
    f = np.cos(xy @ omega.T + phase).sum(1)
    return (f - f.mean()) / f.std()


def _deconv_data(seed=0, signal=0.0, coupling=1.0, n_side=24, two_samples=False):
    """Deconvolved toy data: spots on a grid, types T/U present in ~70% of spots each."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(n_side), np.arange(n_side))
    spot_xy = np.c_[gx.ravel(), gy.ravel()] * 100.0
    n_spots = len(spot_xy)
    has_t = rng.random(n_spots) < 0.7
    has_u = rng.random(n_spots) < 0.7
    has_u[~has_t & ~has_u] = True
    rows = [(s, "T") for s in np.flatnonzero(has_t)] + [(s, "U") for s in np.flatnonzero(has_u)]
    spot, ct = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    cols, names, pairs, metabolites = [], [], [], {}
    for j in range(N_PAIRS):
        shared = rng.normal(size=n_spots)  # spot-level effect, no spatial structure
        smooth = _field(spot_xy, rng, 300.0)  # spatial field shared by a (in T) and b (in U)
        eta = coupling * shared + signal * smooth
        a = np.where(ct == "T", rng.poisson(np.exp(0.6 * eta[spot])), rng.poisson(1.0, len(ct)))
        b = np.where(ct == "U", rng.poisson(np.exp(0.6 * eta[spot])), rng.poisson(1.0, len(ct)))
        cols += [a, b]
        names += [f"A{j}", f"B{j}"]
        pairs.append((f"A{j}", f"B{j}"))
        metabolites[f"m{j}"] = {"gene_pair": [pairs[-1]], "gene_type": [("LIG", "REC")]}
    x = np.column_stack(cols).astype(float)
    obs = pd.DataFrame(
        {
            "barcodes": [f"spot{s}" for s in spot],
            "ct": pd.Categorical(ct),
            "sample": np.where(spot_xy[spot, 0] < n_side * 50.0, "s1", "s2")
            if two_samples
            else "s1",
        },
        index=[f"spot{s}_{c}" for s, c in zip(spot, ct, strict=True)],
    )
    adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=names))
    adata.layers["counts"] = x.copy()
    adata.obsm["spatial"] = spot_xy[spot]
    adata.uns.update({"deconv_data": True, "spot_diameter": 55.0, "barcode_key": "barcodes"})
    harreman.tl.compute_knn_graph(
        adata,
        compute_neighbors_on_key="spatial",
        n_neighbors=4,
        sample_key="sample" if two_samples else None,
        use_gpu=False,
    )
    adata.uns.update(
        {
            "fix_ct": None,
            "cell_type_key": "ct",
            "gene_pairs": pairs,
            "cell_type_pairs": list(CT_PAIRS),
            "gene_pairs_per_ct_pair": {p: list(pairs) for p in CT_PAIRS},
            "gene_pairs_per_metabolite": metabolites,
        }
    )
    return adata


def _run(adata, permutation, seed=0):
    harreman.tl.compute_ct_cell_communication(
        adata,
        layer_key_np_test="counts",
        cell_type_key="ct",
        M=M,
        seed=seed,
        test="non-parametric",
        permutation=permutation,
        device=torch.device("cpu"),
    )
    res = adata.uns["ct_ccc_results"]
    k = CT_PAIRS.index(("T", "U"))
    return res["np"]["gp"]["pval"][k], res


@pytest.fixture(scope="module")
def null_data():
    return _deconv_data(seed=1)


def test_cell_type_permutation_inflated_by_intra_spot_coupling(null_data):
    p, _ = _run(null_data, "cell_type")
    assert np.mean(p < 0.05) > 0.5


def test_spot_permutation_calibrated_under_intra_spot_coupling(null_data):
    p, _ = _run(null_data, "spot")
    assert np.mean(p < 0.05) < 0.15
    assert np.mean(p < 0.5) < 0.7


def test_spot_permutation_keeps_power_for_spatial_coupling():
    p, _ = _run(_deconv_data(seed=2, signal=1.0, coupling=0.0), "spot")
    assert np.mean(p < 0.05) > 0.8


def test_spot_permutation_two_samples_calibrated():
    p, _ = _run(_deconv_data(seed=3, two_samples=True), "spot")
    assert np.mean(p < 0.05) < 0.15


def test_observed_scores_do_not_depend_on_permutation(null_data):
    _, a = _run(null_data, "cell_type")
    cs_a = a["np"]["gp"]["cs"].copy()
    _, b = _run(null_data, "spot")
    np.testing.assert_allclose(b["np"]["gp"]["cs"], cs_a)


def test_intra_spot_part_is_constant_under_spot_permutation():
    adata = _deconv_data(seed=4)
    # keep only the intra-spot edges: every spot permutation gives the observed score
    w = adata.obsp["weights"].tocoo()
    b = adata.obs["barcodes"].to_numpy()
    keep = b[w.row] == b[w.col]
    adata.obsp["weights"] = sp.csr_matrix(
        (w.data[keep], (w.row[keep], w.col[keep])), shape=w.shape
    )
    _, res = _run(adata, "spot")
    k = CT_PAIRS.index(("T", "U"))
    perm = res["np"]["gp"]["perm_cs"][k]
    np.testing.assert_allclose(perm, np.repeat(res["np"]["gp"]["cs"][k][:, None], M, 1))


def test_spot_permutation_keeps_cell_type_positions():
    adata = _deconv_data(seed=5, two_samples=True)
    cells = adata.obs_names.to_numpy()
    types = adata.obs["ct"].astype(str).to_numpy()
    type_idx = {t: torch.as_tensor(np.flatnonzero(types == t)) for t in ("T", "U")}
    perm = _SpotPermutation(
        adata.obs["barcodes"].to_numpy(),
        adata.obs["sample"].to_numpy(),
        type_idx,
        CT_PAIRS,
        "cpu",
    )
    torch.manual_seed(0)
    local = perm.draw()
    k = CT_PAIRS.index(("T", "U"))
    src_t = cells[type_idx["T"][local[k][0]]]
    src_u = cells[type_idx["U"][local[k][1]]]
    # each T cell receives a T cell's values, from a spot of the same sample and composition
    spot = adata.obs["barcodes"]
    comp = adata.obs.groupby("barcodes", observed=True)["ct"].agg(lambda s: tuple(sorted(s)))
    sample = adata.obs.groupby("barcodes", observed=True)["sample"].first()
    tgt_t = cells[type_idx["T"]]
    for tgt, src in [(tgt_t, src_t), (cells[type_idx["U"]], src_u)]:
        s_tgt, s_src = spot[tgt].to_numpy(), spot[src].to_numpy()
        assert (comp[s_tgt].to_numpy() == comp[s_src].to_numpy()).all()
        assert (sample[s_tgt].to_numpy() == sample[s_src].to_numpy()).all()
    # T and U of one spot receive the values of one source spot
    src_spot_t = dict(zip(spot[tgt_t], spot[src_t], strict=True))
    src_spot_u = dict(zip(spot[cells[type_idx["U"]]], spot[src_u], strict=True))
    shared = set(src_spot_t) & set(src_spot_u)
    assert shared
    assert all(src_spot_t[s] == src_spot_u[s] for s in shared)
    assert any(src_spot_t[s] != s for s in src_spot_t)


def test_spot_permutation_validations(null_data):
    with pytest.raises(ValueError, match="fix_gp"):
        harreman.tl.compute_ct_cell_communication(
            null_data, cell_type_key="ct", test="non-parametric", fix_gp=True, permutation="spot"
        )
    with pytest.raises(ValueError, match="permutation must be"):
        harreman.tl.compute_ct_cell_communication(
            null_data, cell_type_key="ct", test="non-parametric", permutation="spots"
        )
    no_spots = null_data.copy()
    del no_spots.obs["barcodes"]
    with pytest.raises(ValueError, match="barcode_key"):
        harreman.tl.compute_ct_cell_communication(
            no_spots, cell_type_key="ct", test="non-parametric", permutation="spot"
        )
    dup = null_data.copy()
    dup.obs["barcodes"] = "same_spot"
    with pytest.raises(ValueError, match="at most one observation"):
        harreman.tl.compute_ct_cell_communication(
            dup, cell_type_key="ct", test="non-parametric", permutation="spot", M=2
        )

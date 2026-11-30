"""Cell-type-aware CCC when cell-type pairs test different gene pairs (per-cell-type filtering).

Regression test: ``get_ct_cell_communication_results`` used to assign the (ct pairs x gene pairs)
arrays flattened to a table with one row per gene pair *of each ct pair*, raising
``ValueError: Length of values ... does not match length of index`` when the lists differed, and
mislabelling rows when ``subset_gene_pairs`` was given in another order than ``uns["gene_pairs"]``.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from statsmodels.stats.multitest import multipletests

import scviva.tools.harreman as harreman

GENE_PAIRS = [("L1", "R1"), ("L2", "R2"), ("L3", "R1")]
CT_PAIRS = [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]
KEY = ["Cell Type 1", "Cell Type 2", "Gene 1", "Gene 2"]


def _adata(per_ct_pair):
    rng = np.random.default_rng(0)
    n = 500
    genes = ["L1", "R1", "L2", "R2", "L3"]
    x = rng.poisson(1.0, (n, len(genes))).astype(float)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame(
            {"lab": pd.Categorical(rng.choice(["A", "B"], n))}, index=[f"c{i}" for i in range(n)]
        ),
        var=pd.DataFrame(index=genes),
    )
    adata.layers["counts"] = x.copy()
    adata.obsm["spatial"] = rng.random((n, 2)) * 220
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
            "fix_ct": "all",
            "cell_type_key": "lab",
            "gene_pairs": list(GENE_PAIRS),
            "cell_type_pairs": list(CT_PAIRS),
            "gene_pairs_per_ct_pair": per_ct_pair,
            "gene_pairs_per_metabolite": {
                "m1": {
                    "gene_pair": [GENE_PAIRS[0], GENE_PAIRS[2]],
                    "gene_type": [("LIG", "REC")] * 2,
                },
                "m2": {"gene_pair": [GENE_PAIRS[1]], "gene_type": [("LIG", "REC")]},
            },
        }
    )
    return adata


def _run(adata, subset_gene_pairs=None):
    harreman.tl.compute_ct_cell_communication(
        adata,
        layer_key_p_test="counts",
        layer_key_np_test="counts",
        model="normal",
        cell_type_key="lab",
        center_counts_for_np_test=True,
        subset_gene_pairs=subset_gene_pairs,
        M=50,
        seed=0,
        test="both",
        device=torch.device("cpu"),
    )
    return adata.uns["ct_ccc_results"]["cell_com_df_gp"], adata.uns["ct_ccc_results"][
        "cell_com_df_m"
    ]


def _labelled(df):
    df = df.copy()
    for col in ("Gene 1", "Gene 2"):
        df[col] = df[col].map(lambda g: tuple(g) if isinstance(g, list) else g)
    return df.set_index(KEY).sort_index()


@pytest.fixture(scope="module")
def full():
    return _run(_adata({ct: list(GENE_PAIRS) for ct in CT_PAIRS}))


def _assert_same_stats(tested, reference, cols):
    for col in cols:
        np.testing.assert_allclose(
            tested[col].to_numpy(), reference[col].to_numpy(), rtol=1e-12, atol=1e-14, err_msg=col
        )


def test_unequal_gene_pairs_per_ct_pair(full):
    per_ct_pair = {ct: list(GENE_PAIRS) for ct in CT_PAIRS}
    per_ct_pair[("A", "B")] = [GENE_PAIRS[0]]  # (A, B) tests only L1-R1
    gp, m = _run(_adata(per_ct_pair))

    # every pair tested: one row per (cell-type pair, gene pair) / (cell-type pair, metabolite)
    assert len(full[0]) == len(CT_PAIRS) * len(GENE_PAIRS)
    assert len(full[1]) == len(CT_PAIRS) * 2
    assert full[0]["Z_FDR"].notna().all()
    assert full[1]["Z_FDR"].notna().all()
    assert len(gp) == sum(len(v) for v in per_ct_pair.values())
    tested = _labelled(gp)
    reference = _labelled(full[0]).loc[tested.index]
    # per-entry statistics do not depend on which other pairs are tested (to round-off: the
    # tensors have different shapes, so BLAS may sum in a different order); permutation
    # p-values are exceedance counts and must match exactly
    _assert_same_stats(tested, reference, ["C_p", "Z", "Z_pval", "C_norm_p", "C_np", "C_norm_np"])
    np.testing.assert_array_equal(tested["pval_np"].to_numpy(), reference["pval_np"].to_numpy())
    # FDR is over the tested entries only
    np.testing.assert_allclose(gp["Z_FDR"], multipletests(gp["Z_pval"], method="fdr_bh")[1])
    np.testing.assert_allclose(gp["FDR_np"], multipletests(gp["pval_np"], method="fdr_bh")[1])
    # m2 (only L2-R2) is not tested in (A, B); m1 still is
    pairs_m = set(zip(m["Cell Type 1"], m["Cell Type 2"], m["metabolite"], strict=True))
    assert ("A", "B", "m2") not in pairs_m
    assert ("A", "B", "m1") in pairs_m
    assert len(m) == 2 * len(CT_PAIRS) - 1


def test_subset_gene_pairs_in_another_order_keeps_labels(full):
    gp, _ = _run(
        _adata({ct: list(GENE_PAIRS) for ct in CT_PAIRS}),
        subset_gene_pairs=list(reversed(GENE_PAIRS)),
    )
    tested = _labelled(gp)
    reference = _labelled(full[0]).loc[tested.index]
    _assert_same_stats(tested, reference, ["C_p", "Z", "C_norm_p"])
    np.testing.assert_array_equal(tested["pval_np"].to_numpy(), reference["pval_np"].to_numpy())

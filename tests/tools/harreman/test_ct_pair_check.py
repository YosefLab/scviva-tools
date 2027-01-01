"""Cell-type pairs that match no cell raise instead of being tested on no cells.

Regression test: with ``cell_type_key`` different from the one ``compute_gene_pairs`` used, no cell
carried a type of the stored cell-type pairs. Every score was 0, the permutation null was 0 too,
and every test was called significant (p = 1 / (M + 1)).
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

import scviva.tools.harreman as harreman

GENE_PAIRS = [("L1", "R1"), ("L2", "R2")]
CT_PAIRS = [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]


def _adata():
    rng = np.random.default_rng(0)
    n = 300
    genes = ["L1", "R1", "L2", "R2"]
    x = rng.poisson(1.0, (n, len(genes))).astype(float)
    lab = rng.choice(["A", "B"], n)
    adata = ad.AnnData(
        X=x,
        obs=pd.DataFrame(
            {
                "lab": pd.Categorical(lab),
                "fine": pd.Categorical(np.char.add(lab, rng.choice(["1", "2"], n))),
            },
            index=[f"c{i}" for i in range(n)],
        ),
        var=pd.DataFrame(index=genes),
    )
    adata.obsm["spatial"] = rng.random((n, 2)) * 200
    harreman.tl.compute_knn_graph(
        adata, compute_neighbors_on_key="spatial", n_neighbors=8, use_gpu=False
    )
    adata.uns.update(
        {
            "fix_ct": "all",
            "cell_type_key": "lab",
            "gene_pairs": list(GENE_PAIRS),
            "cell_type_pairs": list(CT_PAIRS),
            "gene_pairs_per_ct_pair": {p: list(GENE_PAIRS) for p in CT_PAIRS},
            "gene_pairs_per_metabolite": {
                "m1": {"gene_pair": [GENE_PAIRS[0]], "gene_type": [("LIG", "REC")]},
                "m2": {"gene_pair": [GENE_PAIRS[1]], "gene_type": [("LIG", "REC")]},
            },
        }
    )
    return adata


def _run(adata, cell_type_key):
    harreman.tl.compute_ct_cell_communication(
        adata,
        cell_type_key=cell_type_key,
        test="non-parametric",
        M=20,
        seed=0,
        device=torch.device("cpu"),
    )


def test_other_cell_type_key_than_the_gene_pairs_raises():
    adata = _adata()
    with pytest.raises(ValueError, match=r"cell_type_key='lab'; use the same key"):
        _run(adata, "fine")
    assert "ct_ccc_results" not in adata.uns
    assert adata.uns["cell_type_key"] == "lab"


def test_cell_type_pairs_with_unknown_types_raise():
    adata = _adata()
    adata.uns["cell_type_pairs"] = [*CT_PAIRS, ("A", "C")]
    with pytest.raises(
        ValueError, match=r"1 cell type\(s\) that are not in adata.obs\['lab'\]: 'C'"
    ):
        _run(adata, "lab")


def test_missing_cell_type_column_raises():
    with pytest.raises(KeyError, match="'nope' is not a column of adata.obs"):
        _run(_adata(), "nope")


def test_matching_cell_type_key_runs():
    adata = _adata()
    _run(adata, None)  # falls back to uns["cell_type_key"]
    df = adata.uns["ct_ccc_results"]["cell_com_df_gp"]
    assert len(df) == len(CT_PAIRS) * len(GENE_PAIRS)
    assert (df["C_np"] != 0).any()

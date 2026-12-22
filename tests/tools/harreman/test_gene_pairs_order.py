"""compute_gene_pairs returns transporter gene pairs in a fixed, database-driven order.

The pairs were built from a Python set, whose iteration order depends on PYTHONHASHSEED (random
in every new interpreter), so `uns["gene_pairs"]` and `uns["gene_pairs_per_metabolite"]` -- and
the axis order of plots built from them -- changed from run to run. The statistics did not.
"""

import itertools
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scviva.tools import HarremanAnalysis
from scviva.tools.harreman.tools.cell_communication import compute_gene_pairs

GENES = ["g0", "g1", "g2", "g3", "g4"]


def _transporter_adata() -> AnnData:
    n_obs = 30
    rng = np.random.default_rng(0)
    adata = AnnData(
        X=rng.poisson(2.0, size=(n_obs, len(GENES))).astype(float),
        obs=pd.DataFrame(
            {"cell_type": pd.Categorical(["A", "B"] * (n_obs // 2))},
            index=[f"c{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(index=GENES),
        obsm={"spatial": rng.uniform(0, 100, size=(n_obs, 2))},
    )
    # every gene imports and exports the metabolite, so every combination is a valid pair
    adata.varm["database"] = pd.DataFrame(2.0, index=GENES, columns=["m1"])
    adata.uns["database"] = "transporter"
    HarremanAnalysis(adata).tl.compute_knn_graph(compute_neighbors_on_key="spatial", n_neighbors=5)
    return adata


def _gene_pairs(ct_specific: bool):
    adata = _transporter_adata()
    compute_gene_pairs(
        adata, cell_type_key="cell_type" if ct_specific else None, ct_specific=ct_specific
    )
    return adata.uns["gene_pairs"], adata.uns["gene_pairs_per_metabolite"]["m1"]["gene_pair"]


@pytest.mark.parametrize("ct_specific", [False, True])
def test_gene_pairs_follow_database_order(ct_specific):
    expected = list(itertools.combinations_with_replacement(GENES, 2))
    if ct_specific:
        expected += [p for p in itertools.permutations(GENES, 2) if p not in expected]
    gene_pairs, per_metabolite = _gene_pairs(ct_specific)
    assert per_metabolite == expected
    if not ct_specific:
        assert gene_pairs == expected


_SCRIPT = """
import sys
sys.path.insert(0, {test_dir!r})
from test_gene_pairs_order import _gene_pairs
print(repr([_gene_pairs(False), _gene_pairs(True)]))
"""


def test_gene_pairs_order_does_not_depend_on_hash_seed():
    script = _SCRIPT.format(test_dir=os.path.dirname(os.path.abspath(__file__)))
    # Each interpreter spends several seconds importing scviva, so they run side by side.
    # Two seeds are enough: a set of these pairs iterates in a different order under each.
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for seed in ("0", "1")
    ]
    outputs = set()
    for process in processes:
        stdout, stderr = process.communicate()
        assert process.returncode == 0, stderr[-2000:]
        outputs.add(stdout.splitlines()[-1])
    assert len(outputs) == 1

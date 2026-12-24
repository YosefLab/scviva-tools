"""compute_gene_pairs gives a heterodimer one direction code when its subunits' codes differ.

With ``use_directionality=True``, HarremanDB v2 gives the SLC3A1/SLC7A9 complex mixed codes for
L-lysine (SLC3A1 import+export, SLC7A9 import) and L-ornithine (the other way round). The codes of
the subunits were returned as a list, which crashed the comparison with the other gene's code
("The truth value of an array ... is ambiguous").
"""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scviva.tools import HarremanAnalysis
from scviva.tools.harreman.tools.cell_communication import compute_gene_pairs
from scviva.tools.harreman.tools.cell_communication._gene_filtering import (
    _complex_direction_code,
)

GENES = ["Heavy", "Light", "Exporter", "Importer"]
COMPLEX = ["Heavy", "Light"]
IMP, EXP, BOTH = -1.0, 1.0, 2.0

# Codes of (Heavy, Light, Exporter, Importer) per metabolite.
DATABASE = {
    "lys": [BOTH, IMP, EXP, IMP],  # as L-lysine in HarremanDB v2
    "orn": [IMP, BOTH, EXP, IMP],  # as L-ornithine in HarremanDB v2
    "opposed": [EXP, IMP, 0.0, IMP],  # subunits with opposite directions
}


def _adata(database: pd.DataFrame) -> AnnData:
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
    adata.varm["database"] = database.copy()
    adata.uns["database"] = "transporter"
    adata.uns["heterodimer_info"] = pd.DataFrame(
        {"Metabolite": list(database.columns), "Genes": [repr(COMPLEX)] * database.shape[1]}
    )
    HarremanAnalysis(adata).tl.compute_knn_graph(compute_neighbors_on_key="spatial", n_neighbors=5)
    return adata


def _pairs_by_metabolite(database: pd.DataFrame, ct_specific: bool) -> dict:
    adata = _adata(database)
    compute_gene_pairs(
        adata, cell_type_key="cell_type" if ct_specific else None, ct_specific=ct_specific
    )
    return {
        metabolite: list(zip(d["gene_pair"], d["gene_type"], strict=True))
        for metabolite, d in adata.uns["gene_pairs_per_metabolite"].items()
    }


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        ([0, 0], 0.0),
        ([IMP, 0], IMP),
        ([EXP, EXP], EXP),
        ([BOTH, BOTH], BOTH),
        ([BOTH, IMP], IMP),
        ([EXP, BOTH], EXP),
        ([EXP, IMP], BOTH),
        ([EXP, IMP, BOTH], BOTH),
        (np.array([2, -1]), IMP),  # integer codes, as built by build_transporter_matrix
    ],
)
def test_complex_direction_code(codes, expected):
    assert _complex_direction_code(codes) == expected


def test_mixed_codes_give_complex_one_gene_type():
    database = pd.DataFrame(DATABASE, index=GENES)
    pairs = _pairs_by_metabolite(database, ct_specific=False)

    # Import+export and import resolve to import: the complex pairs with the exporter only.
    for metabolite in ("lys", "orn"):
        assert pairs[metabolite] == [
            (("Exporter", "Importer"), ("EXP", "IMP")),
            (("Exporter", COMPLEX), ("EXP", "IMP")),
        ]
    # Opposite directions resolve to import+export.
    assert pairs["opposed"] == [
        (("Importer", COMPLEX), ("IMP", "IMP-EXP")),
        ((COMPLEX, COMPLEX), ("IMP-EXP", "IMP-EXP")),
    ]


@pytest.mark.parametrize("ct_specific", [False, True])
def test_mixed_codes_match_harmonised_codes(ct_specific):
    """Same result as giving both subunits the import code before compute_gene_pairs."""
    database = pd.DataFrame(DATABASE, index=GENES)
    harmonised = database.copy()
    harmonised.loc[COMPLEX, ["lys", "orn"]] = IMP

    assert _pairs_by_metabolite(database, ct_specific) == _pairs_by_metabolite(
        harmonised, ct_specific
    )

"""GEM-derived transport direction (``Import_genes`` / ``Export_genes``) in HarremanDB."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import scviva.tools.harreman.preprocessing.database as database_mod

pooch = pytest.importorskip("pooch")

IMPORT, EXPORT, BOTH = (
    database_mod.IMPORT_METAB_KEY,
    database_mod.EXPORT_METAB_KEY,
    database_mod.BOTH_METAB_KEY,
)


def _patch_harreman_db(monkeypatch, db: pd.DataFrame):
    monkeypatch.setattr(pooch, "retrieve", lambda **kw: f"/tmp/{kw['fname']}")
    monkeypatch.setattr(pooch, "os_cache", lambda name: f"/cache/{name}")

    def read_csv(path, index_col=0):
        if "Heterodimer" in path:
            return pd.DataFrame({"Metabolite": ["Glc"], "Genes": ["['A', 'B']"]})
        return db.copy()

    monkeypatch.setattr(database_mod.pd, "read_csv", read_csv)


def _adata(genes):
    return AnnData(X=np.zeros((1, len(genes))), var=pd.DataFrame(index=genes))


DB = pd.DataFrame(
    {
        "HMDB_ID": ["HMDB0000122", "HMDB0000190"],
        "Metabolite": ["Glc", "Lac"],
        # D: curated only (no GEM direction); E: not expressed
        "Gene": ["A / B / C / D / E", "A / B"],
        "Database": ["X", "Y"],
        "Evidence": ["X", "Y"],
        "Import_genes": ["A / C / E", np.nan],  # NaN as read back from an empty cell
        "Export_genes": ["B / C", "-"],
    }
)


def test_directionality_splits_genes_by_gem_evidence(monkeypatch):
    _patch_harreman_db(monkeypatch, DB)
    adata = _adata(["A", "B", "C", "D"])

    metab = database_mod.extract_transporter_info(adata, "human", use_directionality=True)

    assert metab["Glc"] == {IMPORT: ["A"], EXPORT: ["B"], BOTH: ["C", "D"]}
    assert metab["Lac"] == {IMPORT: [], EXPORT: [], BOTH: ["A", "B"]}

    matrix = database_mod.build_transporter_matrix(adata.var_names, metab)
    assert matrix["Glc"].to_dict() == {"A": -1, "B": 1, "C": 2, "D": 2}


def test_directionality_is_off_by_default(monkeypatch):
    _patch_harreman_db(monkeypatch, DB)
    adata = _adata(["A", "B", "C", "D"])

    metab = database_mod.extract_transporter_info(adata, "human")

    assert metab["Glc"] == {IMPORT: [], EXPORT: [], BOTH: ["A", "B", "C", "D"]}
    # empty direction cells are normalized so `uns` stays h5ad-writable
    assert not adata.uns["metabolite_database"].isna().any().any()


def test_directionality_requires_direction_columns(monkeypatch):
    _patch_harreman_db(monkeypatch, DB.drop(columns=["Import_genes", "Export_genes"]))

    with pytest.raises(ValueError, match="use_directionality"):
        database_mod.extract_transporter_info(_adata(["A"]), "human", use_directionality=True)

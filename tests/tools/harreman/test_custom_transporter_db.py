"""A transporter database (and heterodimer table) supplied by the user instead of HarremanDB."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import scviva.tools.harreman.preprocessing.database as database_mod
from scviva.tools import HarremanAnalysis
from scviva.tools.harreman.preprocessing import read_h5ad, write_h5ad
from scviva.tools.harreman.tools.cell_communication import compute_gene_pairs

pooch = pytest.importorskip("pooch")

GENES = ["A", "B", "C", "D", "E", "F"]

# HarremanDB format. Gene "Z" is not in the data; NaN cells are empty CSV cells.
CUSTOM_DB = pd.DataFrame(
    {
        "HMDB_ID": ["HMDB01", np.nan, "-", "HMDB04"],
        "Metabolite": ["Glc", "Lac/Pyr", "Nothing", "Gln_imp"],
        "Gene": ["A / B / C / D / Z", "A / E", "-", "F"],
        "Database": ["X", "Y", "X", "X"],
        "Evidence": ["X", np.nan, "X", "X"],
        # Glc: A import only, B export only, C both, D neither
        "Import_genes": ["A / C", np.nan, "-", "-"],
        "Export_genes": ["B / C", "E", "-", "-"],
    }
)


def _adata(n_obs: int = 30) -> AnnData:
    rng = np.random.default_rng(0)
    return AnnData(
        X=rng.poisson(2.0, size=(n_obs, len(GENES))).astype(np.float32),
        obs=pd.DataFrame(
            {"cell_type": pd.Categorical(["A", "B"] * (n_obs // 2))},
            index=[f"c{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(index=GENES),
        obsm={"spatial": rng.uniform(0, 100, size=(n_obs, 2))},
    )


def _extract(adata=None, **kwargs) -> AnnData:
    adata = _adata() if adata is None else adata
    database_mod.extract_interaction_db(adata, species="mouse", database="transporter", **kwargs)
    return adata


def _h5ad_round_trip(adata: AnnData, tmp_path) -> AnnData:
    """Write and read back with the Harreman h5ad helpers.

    ``uns["metabolite_database"]`` and ``uns["heterodimer_info"]`` are written as they are (no
    NaN in text columns); the helpers only convert the padded importer/exporter tables.
    """
    path = str(tmp_path / "adata.h5ad")
    write_h5ad(adata, path)
    return read_h5ad(path)


def _no_download(monkeypatch):
    def retrieve(**kwargs):
        raise AssertionError(f"downloaded {kwargs['fname']} although a database was supplied")

    monkeypatch.setattr(pooch, "retrieve", retrieve)


def test_custom_db_directionality_codes(monkeypatch):
    _no_download(monkeypatch)
    adata = _extract(transporter_db=CUSTOM_DB, use_directionality=True)

    db = adata.varm["database"]
    # metabolites without genes in the data are dropped; "/" becomes "_"; "_imp" sets import
    assert list(db.columns) == ["Glc", "Lac_Pyr", "gln"]
    assert db["Glc"].to_dict() == {"A": -1, "B": 1, "C": 2, "D": 2, "E": 0, "F": 0}
    assert db["Lac_Pyr"].to_dict() == {"A": 2, "B": 0, "C": 0, "D": 0, "E": 1, "F": 0}
    assert db["gln"].to_dict() == {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0, "F": -1}

    without = _extract(transporter_db=CUSTOM_DB).varm["database"]
    assert without["Glc"].to_dict() == {"A": 2, "B": 2, "C": 2, "D": 2, "E": 0, "F": 0}


def test_custom_db_is_copied_and_uns_is_h5ad_writable(monkeypatch, tmp_path):
    _no_download(monkeypatch)
    table = CUSTOM_DB.copy()
    adata = _extract(transporter_db=table, use_directionality=True)

    pd.testing.assert_frame_equal(table, CUSTOM_DB)
    metab_db = adata.uns["metabolite_database"]
    assert not metab_db.isna().any().any()
    assert metab_db.loc[1, ["Import_genes", "HMDB_ID"]].tolist() == ["-", ""]
    assert adata.uns["heterodimer_info"].empty
    read = _h5ad_round_trip(adata, tmp_path)
    pd.testing.assert_frame_equal(read.uns["metabolite_database"], metab_db, check_dtype=False)


@pytest.mark.parametrize("index", [True, False])
def test_csv_path_matches_dataframe(monkeypatch, tmp_path, index):
    _no_download(monkeypatch)
    path = tmp_path / "db.csv"
    CUSTOM_DB.to_csv(path, index=index)
    heterodimers = pd.DataFrame({"Metabolite": ["Glc"], "Genes": [["A", "B"]]})
    het_path = tmp_path / "heterodimers.csv"
    heterodimers.to_csv(het_path, index=index)

    from_frame = _extract(
        transporter_db=CUSTOM_DB, heterodimer_info=heterodimers, use_directionality=True
    )
    from_path = _extract(transporter_db=path, heterodimer_info=het_path, use_directionality=True)
    from_str = _extract(transporter_db=str(path), use_directionality=True)

    pd.testing.assert_frame_equal(from_path.varm["database"], from_frame.varm["database"])
    pd.testing.assert_frame_equal(from_str.varm["database"], from_frame.varm["database"])
    for key in ("metabolite_database", "heterodimer_info"):
        pd.testing.assert_frame_equal(
            from_path.uns[key].reset_index(drop=True), from_frame.uns[key].reset_index(drop=True)
        )


@pytest.mark.parametrize(
    ("table", "match"),
    [
        (CUSTOM_DB.drop(columns="Gene"), r"missing the required column\(s\) \['Gene'\]"),
        (
            CUSTOM_DB.drop(columns="Metabolite"),
            r"missing the required column\(s\) \['Metabolite'\]",
        ),
        (CUSTOM_DB.assign(Metabolite=[np.nan, "x", "y", "z"]), "empty cells .* 'Metabolite'"),
    ],
)
def test_custom_db_missing_columns_raise(monkeypatch, table, match):
    _no_download(monkeypatch)
    with pytest.raises(ValueError, match=match):
        _extract(transporter_db=table)


def test_directionality_requires_direction_columns(monkeypatch):
    _no_download(monkeypatch)
    table = CUSTOM_DB.drop(columns="Export_genes")
    _extract(transporter_db=table)  # fine without directionality
    with pytest.raises(ValueError, match="use_directionality"):
        _extract(transporter_db=table, use_directionality=True)


@pytest.mark.parametrize(
    ("heterodimers", "error", "match"),
    [
        (pd.DataFrame({"Metabolite": ["Glc"]}), ValueError, r"\['Genes'\]"),
        (pd.DataFrame({"Metabolite": ["Glc"], "Genes": ["A, B"]}), ValueError, "list of gene"),
        (pd.DataFrame({"Metabolite": ["Glc"], "Genes": ["[1, 2]"]}), ValueError, "list of gene"),
        (["A", "B"], TypeError, "DataFrame or the path"),
    ],
)
def test_invalid_heterodimer_info_raises(monkeypatch, heterodimers, error, match):
    _no_download(monkeypatch)
    with pytest.raises(error, match=match):
        _extract(transporter_db=CUSTOM_DB, heterodimer_info=heterodimers)


def test_custom_db_without_heterodimers_runs_compute_gene_pairs(monkeypatch, tmp_path):
    _no_download(monkeypatch)
    adata = _adata()
    ha = HarremanAnalysis(adata)
    ha.setup(
        compute_neighbors_on_key="spatial",
        species="mouse",
        database="transporter",
        n_neighbors=5,
        cell_type_key="cell_type",
        use_directionality=True,
        use_gpu=False,
        transporter_db=CUSTOM_DB,
    )
    ha.compute_gene_pairs(cell_type_pairs=[("A", "B")])

    glc = adata.uns["gene_pairs_per_metabolite"]["Glc"]
    pairs = dict(zip(glc["gene_pair"], glc["gene_type"], strict=True))
    assert pairs[("A", "B")] == ("IMP", "EXP")
    assert ("A", "A") not in pairs  # importer-importer pairs are not tested
    assert all(isinstance(g, str) for pair in glc["gene_pair"] for g in pair)
    _h5ad_round_trip(adata, tmp_path)


def test_compute_gene_pairs_rejects_unknown_cell_types(monkeypatch):
    _no_download(monkeypatch)
    adata = _adata()
    ha = HarremanAnalysis(adata)
    ha.setup(
        compute_neighbors_on_key="spatial",
        species="mouse",
        database="transporter",
        n_neighbors=5,
        cell_type_key="cell_type",
        use_gpu=False,
        transporter_db=CUSTOM_DB,
    )
    with pytest.raises(ValueError, match=r"compute_gene_pairs: .*'Q'"):
        ha.compute_gene_pairs(cell_type_pairs=[("A", "B"), ("A", "Q")])


@pytest.mark.parametrize("genes", [["A", "B"], "['A', 'B']", ("A", "B")])
def test_custom_heterodimers_pair_as_a_complex(monkeypatch, tmp_path, genes):
    _no_download(monkeypatch)
    heterodimers = pd.DataFrame({"Metabolite": ["Glc"], "Genes": [genes]})
    adata = _extract(transporter_db=CUSTOM_DB, heterodimer_info=heterodimers)
    assert adata.uns["heterodimer_info"]["Genes"].tolist() == ["['A', 'B']"]

    HarremanAnalysis(adata).tl.compute_knn_graph(compute_neighbors_on_key="spatial", n_neighbors=5)
    compute_gene_pairs(adata, ct_specific=False)

    glc_pairs = adata.uns["gene_pairs_per_metabolite"]["Glc"]["gene_pair"]
    assert (["A", "B"], ["A", "B"]) in glc_pairs
    assert not any("A" in pair or "B" in pair for pair in glc_pairs)  # only as the complex
    _h5ad_round_trip(adata, tmp_path)


def _patch_bundled_db(monkeypatch, table: pd.DataFrame, heterodimers: pd.DataFrame):
    monkeypatch.setattr(pooch, "retrieve", lambda **kw: f"/tmp/{kw['fname']}")
    monkeypatch.setattr(pooch, "os_cache", lambda name: f"/cache/{name}")

    def read_csv(path, index_col=0):
        return (heterodimers if "Heterodimer" in path else table).copy()

    monkeypatch.setattr(database_mod.pd, "read_csv", read_csv)


@pytest.mark.parametrize("use_directionality", [False, True])
def test_bundled_table_passed_explicitly_matches_default(monkeypatch, use_directionality):
    heterodimers = pd.DataFrame({"Metabolite": ["Glc"], "Genes": ["['A', 'B']"]})
    _patch_bundled_db(monkeypatch, CUSTOM_DB, heterodimers)

    default = _extract(use_directionality=use_directionality)
    explicit = _extract(
        transporter_db=CUSTOM_DB,
        heterodimer_info=heterodimers,
        use_directionality=use_directionality,
    )

    pd.testing.assert_frame_equal(explicit.varm["database"], default.varm["database"])
    pd.testing.assert_frame_equal(
        explicit.uns["heterodimer_info"], default.uns["heterodimer_info"]
    )
    for key in ("importer", "exporter", "import_export"):
        pd.testing.assert_frame_equal(explicit.uns[key], default.uns[key])


# Downloads HarremanDB v2 (or reads it from the pooch cache).
@pytest.mark.optional
@pytest.mark.parametrize("use_directionality", [False, True])
def test_bundled_v2_passed_explicitly_matches_default(use_directionality):
    from scviva.tools.harreman import _data

    fname = "HarremanDB_mouse_extracellular.csv"
    path = pooch.retrieve(
        url=_data.harreman_data_url(database_mod.HARREMAN_DB_DIR, fname),
        known_hash=_data.harreman_data_hash(database_mod.HARREMAN_DB_DIR, fname),
        fname=fname,
        path=f"{pooch.os_cache('scvi_harreman')}/{database_mod.HARREMAN_DB_DIR}",
        progressbar=False,
    )
    table = pd.read_csv(path, index_col=0)
    genes = sorted({g.strip() for s in table["Gene"] for g in s.split("/")})
    adata = AnnData(X=np.zeros((2, len(genes)), dtype=np.float32), var=pd.DataFrame(index=genes))

    default = _extract(adata.copy(), use_directionality=use_directionality)
    explicit = _extract(adata.copy(), transporter_db=table, use_directionality=use_directionality)

    assert default.varm["database"].shape[1] > 100
    pd.testing.assert_frame_equal(explicit.varm["database"], default.varm["database"])
    pd.testing.assert_frame_equal(
        explicit.uns["metabolite_database"], default.uns["metabolite_database"]
    )

import time
from itertools import zip_longest
from re import compile, match
from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from scvi.utils import dependencies

from scviva.tools.harreman._data import harreman_data_hash, harreman_data_url

IMPORT_METAB_KEY = "IMPORT"
EXPORT_METAB_KEY = "EXPORT"
BOTH_METAB_KEY = "IMPORT_EXPORT"
CELLCHAT_DB_DIR = "CellChatDB"
# Versioned remote folder: earlier releases keep loading the files under HarremanDB/.
HARREMAN_DB_DIR = "HarremanDB/v2"
IMPORT_GENES_COL = "Import_genes"
EXPORT_GENES_COL = "Export_genes"
EMPTY_GENES = "-"


def extract_interaction_db(
    adata: AnnData,
    use_raw: bool = False,
    species: Literal["mouse", "human"] | None = None,
    database: Literal["transporter", "LR", "both"] | None = None,
    extracellular_only: bool | None = True,
    verbose: bool | None = False,
    use_directionality: bool = False,
) -> None:
    """Extract the metabolite transporter or ligand-receptor (LR) database from .csv files.

    Parameters
    ----------
    adata
        AnnData object to compute database for.
    use_raw
        Whether to use adata.raw.X for database computation.
    species
        Species identity to select the LR database from CellChatDB.
    database
        Whether to use the transporter database, the LR database, or both.
    extracellular_only
        Whether to restrict the communication inference to extracellular metabolites.
    verbose
        Whether to print progress and status messages.
    use_directionality
        Whether to label transporter genes as importers/exporters using the GEM-derived
        direction columns of HarremanDB (see :func:`extract_transporter_info`).

    Returns
    -------
    Genes by metabolites (or LRs) dataframe. Index is aligned to genes from adata.

    """
    start = time.time()
    if verbose:
        print("Extracting interaction database...")

    if species not in {"mouse", "human"}:
        raise ValueError(f"Unsupported species: {species}. Choose 'mouse' or 'human'.")
    if database not in {"transporter", "LR", "both"}:
        raise ValueError("Choose one of: 'transporter', 'LR', or 'both'.")

    adata.uns["species"] = species
    index = adata.raw.var.index if use_raw else adata.var_names
    df_list = []

    if database in ["LR", "both"]:
        extract_lr_pairs(adata, species, var_names=index)
        lr_data = build_LR_matrix(
            index, adata.uns["LR_database"], adata.uns["ligand"], adata.uns["receptor"]
        )
        df_list.append(lr_data)

    if database in ["transporter", "both"]:
        metab_dict = extract_transporter_info(
            adata,
            species,
            extracellular_only,
            var_names=index,
            use_directionality=use_directionality,
        )
        metab_data = build_transporter_matrix(index, metab_dict)
        df_list.append(metab_data)

    database_df = pd.concat(df_list, axis=1).fillna(0)

    adata.uns["database_varm_key"] = "database"
    adata.uns["database"] = database
    # `database_df` is aligned to `index` above (`adata.raw.var_names` when
    # `use_raw=True`), which can differ in length from `adata.var_names` (e.g.
    # when `adata.raw` retains more genes than an HVG-subset `adata.var`) —
    # `adata.varm` requires exact alignment to `adata.var_names`, so the
    # raw-aligned matrix must go in `adata.raw.varm` instead.
    if use_raw:
        adata.raw.varm["database"] = database_df
    else:
        adata.varm["database"] = database_df

    if verbose:
        print("Finished extracting interaction database in %.3f seconds" % (time.time() - start))

    return


def build_LR_matrix(index, database, ligands, receptors):
    """Build a gene-by-ligand-receptor interaction matrix."""
    matrix = pd.DataFrame(0, index=index, columns=database.index)
    matrix.index = matrix.index.str.lower()
    # Plain-Python set: `Series.isin(<Arrow string index>)` re-converts the whole index on
    # every call under pandas 3, which made this per-column loop take tens of minutes.
    index_set = set(matrix.index)
    for col in matrix.columns:
        for _key, df, sign in [("ligand", ligands, 1), ("receptor", receptors, -1)]:
            genes = [g.lower() for g in df.loc[col].dropna().astype(str)]
            genes = [g for g in genes if g in index_set]
            matrix.loc[genes, col] = sign
    matrix.index = index
    return matrix.loc[:, matrix.any()]


def build_transporter_matrix(index, metab_dict):
    """Build a gene-by-metabolite transporter direction matrix."""
    matrix = pd.DataFrame(0, index=index, columns=metab_dict.keys())
    matrix.index = matrix.index.str.lower()
    for metab, gene_dirs in metab_dict.items():
        for direction, sign in [
            (IMPORT_METAB_KEY, -1),
            (EXPORT_METAB_KEY, 1),
            (BOTH_METAB_KEY, 2),
        ]:
            genes = pd.Index(gene_dirs.get(direction, [])).str.lower()
            genes = genes.intersection(matrix.index)
            matrix.loc[genes, metab] = sign
    matrix.index = index
    return matrix.loc[:, matrix.any()]


@dependencies("pooch")
def extract_transporter_info(
    adata: AnnData,
    species: Literal["mouse", "human"],
    extracellular_only: bool = True,
    export_suffix: str = "(_exp|_export)",
    import_suffix: str = "(_imp|_import)",
    verbose: bool = False,
    var_names: pd.Index | None = None,
    use_directionality: bool = False,
) -> dict[str, dict[str, list[str]]]:
    """Read csv file to extract the metabolite database.

    Parameters
    ----------
    use_directionality
        Use the ``Import_genes`` / ``Export_genes`` columns of HarremanDB (transport
        direction derived from genome-scale metabolic models) to label genes as importers
        or exporters. Genes with evidence for both directions, or without direction
        information, are treated as bidirectional. If ``False``, all genes are
        bidirectional.
    var_names
        Gene names to test membership against. Defaults to
        ``adata.var_names``; pass ``adata.raw.var_names`` when the caller is
        operating in ``use_raw`` mode, so genes present only in
        ``adata.raw`` aren't silently dropped.
    """
    import pooch

    if var_names is None:
        var_names = adata.var_names
    var_set = set(var_names)  # see the note in extract_lr_pairs
    # Separate cache subfolder so files from different database versions never collide.
    cache = f"{pooch.os_cache('scvi_harreman')}/{HARREMAN_DB_DIR}"

    filenames = {
        "extracellular": pooch.retrieve(
            url=harreman_data_url(HARREMAN_DB_DIR, f"HarremanDB_{species}_extracellular.csv"),
            known_hash=harreman_data_hash(
                HARREMAN_DB_DIR, f"HarremanDB_{species}_extracellular.csv"
            ),
            fname=f"HarremanDB_{species}_extracellular.csv",
            path=cache,
            progressbar=False,
        ),
        "all": pooch.retrieve(
            url=harreman_data_url(HARREMAN_DB_DIR, f"HarremanDB_{species}.csv"),
            known_hash=harreman_data_hash(HARREMAN_DB_DIR, f"HarremanDB_{species}.csv"),
            fname=f"HarremanDB_{species}.csv",
            path=cache,
            progressbar=False,
        ),
        "heterodimer": pooch.retrieve(
            url=harreman_data_url(HARREMAN_DB_DIR, f"Heterodimer_info_{species}.csv"),
            known_hash=harreman_data_hash(HARREMAN_DB_DIR, f"Heterodimer_info_{species}.csv"),
            fname=f"Heterodimer_info_{species}.csv",
            path=cache,
            progressbar=False,
        ),
    }
    df = pd.read_csv(filenames["extracellular" if extracellular_only else "all"], index_col=0)
    heterodimer_info = pd.read_csv(filenames["heterodimer"], index_col=0)
    df["Metabolite"] = df["Metabolite"].str.replace("/", "_", regex=False)
    # Optional GEM-derived direction columns. Empty cells would become NaN, which
    # AnnData cannot write to h5ad inside `uns`, so normalize them to the placeholder.
    direction_cols = [c for c in (IMPORT_GENES_COL, EXPORT_GENES_COL) if c in df.columns]
    for col in direction_cols:
        df[col] = df[col].fillna(EMPTY_GENES)
    has_directionality = len(direction_cols) == 2
    if use_directionality and not has_directionality:
        raise ValueError(
            "`use_directionality=True` requires a HarremanDB file with "
            f"'{IMPORT_GENES_COL}' and '{EXPORT_GENES_COL}' columns."
        )

    pattern_import = compile(r"(\S+)" + import_suffix + "$")
    pattern_export = compile(r"(\S+)" + export_suffix + "$")

    metab_dict = {}
    for _, row in df.iterrows():
        metabolite, genes_str = row["Metabolite"], row["Gene"]
        if not genes_str:
            continue
        genes = sorted(_split_genes(genes_str))
        m = metabolite.lower()
        match_import = match(pattern_import, m)
        match_export = match(pattern_export, m)
        if match_import:
            name, direction = match_import.group(1), IMPORT_METAB_KEY
        elif match_export:
            name, direction = match_export.group(1), EXPORT_METAB_KEY
        else:
            name, direction = metabolite, BOTH_METAB_KEY
        metab_dict.setdefault(
            name, {IMPORT_METAB_KEY: [], EXPORT_METAB_KEY: [], BOTH_METAB_KEY: []}
        )
        genes = [g for g in genes if g in var_set]
        if use_directionality and direction == BOTH_METAB_KEY:
            # Genes with only import (export) evidence are importers (exporters); genes
            # with evidence for both directions, or without direction info, stay bidirectional.
            importers = _split_genes(row[IMPORT_GENES_COL])
            exporters = _split_genes(row[EXPORT_GENES_COL])
            metab_dict[name][IMPORT_METAB_KEY] = [
                g for g in genes if g in importers and g not in exporters
            ]
            metab_dict[name][EXPORT_METAB_KEY] = [
                g for g in genes if g in exporters and g not in importers
            ]
            metab_dict[name][BOTH_METAB_KEY] = [
                g for g in genes if (g in importers) == (g in exporters)
            ]
        else:
            metab_dict[name][direction] = genes

    adata.uns["metabolite_database"] = df
    adata.uns["heterodimer_info"] = heterodimer_info
    adata.uns["num_metabolites"] = df.shape[0]
    adata.uns["importer"] = build_metabolite_df(metab_dict, IMPORT_METAB_KEY)
    adata.uns["exporter"] = build_metabolite_df(metab_dict, EXPORT_METAB_KEY)
    adata.uns["import_export"] = build_metabolite_df(metab_dict, BOTH_METAB_KEY)

    return metab_dict


def _split_genes(genes_str) -> set[str]:
    """Split a ``" / "``-separated gene string (``"-"`` or NaN means no genes)."""
    if not isinstance(genes_str, str) or genes_str.strip() == EMPTY_GENES:
        return set()
    return {g.strip() for g in genes_str.split("/") if g.strip()}


def build_metabolite_df(metab_dict, key):
    """Build a metabolite annotation dataframe for one transport direction."""
    df = pd.DataFrame.from_dict({k: v[key] for k, v in metab_dict.items()}, orient="index").T
    df.columns = [f"{key}{i}" for i in range(df.shape[1])]
    return df


@dependencies("pooch")
def extract_lr_pairs(adata, species, var_names=None):
    """Extracting LR pairs from CellChatDB.

    Parameters
    ----------
    var_names
        Gene names to test membership against. Defaults to
        ``adata.var_names``; pass ``adata.raw.var_names`` when the caller is
        operating in ``use_raw`` mode, so genes present only in
        ``adata.raw`` aren't silently dropped.
    """
    import pooch

    if var_names is None:
        var_names = adata.var_names
    cache = pooch.os_cache("scvi_harreman")

    interaction_fname = f"interaction_input_CellChatDB_v2_{species}.csv"
    complex_fname = f"complex_input_CellChatDB_v2_{species}.csv"

    interaction_path = pooch.retrieve(
        url=harreman_data_url(CELLCHAT_DB_DIR, interaction_fname),
        known_hash=harreman_data_hash(CELLCHAT_DB_DIR, interaction_fname),
        fname=interaction_fname,
        path=cache,
        progressbar=False,
    )
    complex_path = pooch.retrieve(
        url=harreman_data_url(CELLCHAT_DB_DIR, complex_fname),
        known_hash=harreman_data_hash(CELLCHAT_DB_DIR, complex_fname),
        fname=complex_fname,
        path=cache,
        progressbar=False,
    )

    interaction = pd.read_csv(interaction_path, index_col=0).sort_values("annotation")
    complex = pd.read_csv(complex_path, index_col=0)

    ligands, receptors = (
        interaction.pop("ligand").to_numpy(dtype=object, copy=True),
        interaction.pop("receptor").to_numpy(dtype=object, copy=True),
    )

    # Plain-Python set: `Series.isin(var_names)` re-converts an Arrow-backed var_names index
    # on every call under pandas 3, which made this loop take tens of minutes.
    var_set = set(var_names)
    for i in range(len(ligands)):
        for n in [ligands, receptors]:
            l = n[i]
            if l in complex.index:
                subunits = complex.loc[l].dropna().values
                n[i] = subunits[[s in var_set for s in subunits]]
            else:
                n[i] = np.array([l] if l in var_set else [], dtype=object)

    lig_df = pd.DataFrame.from_records(zip_longest(*pd.Series(ligands).values)).transpose()
    rec_df = pd.DataFrame.from_records(zip_longest(*pd.Series(receptors).values)).transpose()

    lig_df.columns = [f"Ligand{i}" for i in range(lig_df.shape[1])]
    rec_df.columns = [f"Receptor{i}" for i in range(rec_df.shape[1])]

    lig_df.index = rec_df.index = interaction.index

    adata.uns["ligand"] = lig_df
    adata.uns["receptor"] = rec_df
    adata.uns["LR_database"] = interaction

    return

import os
import time

import anndata
import numpy as np
import pandas as pd
from scipy.sparse import issparse


def counts_from_anndata(adata, layer_key=None, dense=False):
    """Extract and transpose the expression matrix from an AnnData object."""
    # 1. Extract matrix
    if layer_key is None:
        counts = adata.X
    elif layer_key == "use_raw":
        counts = adata.raw.X
    else:
        counts = adata.layers[layer_key]

    # 2. Transpose efficiently
    if issparse(counts):
        counts = counts.transpose().tocsr(copy=False)  # keep CSR format for efficient row slicing
    else:
        counts = counts.T  # transpose numpy array directly

    # 3. Convert to dense if requested
    if dense:
        if issparse(counts):
            counts = counts.toarray()
        else:
            counts = np.asarray(counts)

    return counts


def counts_from_anndata_for_genes(adata, genes, layer_key=None, dense=False, cells=None):
    """Like :func:`counts_from_anndata`, but restricted to *genes* (and optionally *cells*).

    Equivalent to ``counts_from_anndata(adata[:, genes], layer_key, dense)``
    (or ``adata[cells, genes]`` when *cells* is given), except also correct
    when ``layer_key == "use_raw"``: AnnData views apply obs-axis (cell)
    subsetting to ``.raw`` correctly, but silently ignore var-axis (gene)
    subsetting on ``.raw`` (only ``.X``/``.layers`` respect it), so
    ``adata[:, genes].raw.X`` returns the *full*, unsubset raw matrix instead
    of raising or subsetting. Genes are instead selected by position against
    ``adata.raw.var_names`` directly.
    """
    if layer_key != "use_raw":
        sub = adata[:, genes] if cells is None else adata[cells, genes]
        return counts_from_anndata(sub, layer_key=layer_key, dense=dense)

    gene_idx = adata.raw.var_names.get_indexer(pd.Index(genes))
    if (gene_idx == -1).any():
        missing = pd.Index(genes)[gene_idx == -1].tolist()
        raise KeyError(f"Genes not found in adata.raw.var_names: {missing}")
    sub = adata if cells is None else adata[cells]
    counts = counts_from_anndata(sub, layer_key=layer_key, dense=dense)  # (n_raw_genes, n_cells)
    return counts[gene_idx]


# Package root (``.../scviva/``): frames below it are skipped when attributing warnings
_SCVIVA_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))) + os.sep

_LIBRARY_SIZE_OBS_KEYS = ("total_counts", "n_counts", "nCount_RNA", "nCount_Spatial")


def library_size_from_obs(adata, umi_counts_obs_key, cells=None):
    """Per-cell library size from ``adata.obs[umi_counts_obs_key]`` as float64.

    *cells* (obs names) restricts the output to those cells, in that order.
    """
    num_umi = adata.obs[umi_counts_obs_key]
    if cells is not None:
        num_umi = num_umi.loc[np.asarray(cells)]
    return np.asarray(num_umi, dtype=np.float64)


def warn_unstandardized_none_model(model, values, context):
    """Warn that ``model="none"`` is given values that are not standardized.

    The ``"none"`` model does no centering: the parametric statistics take every gene to have
    mean 0 and variance 1 already. On counts or other non-negative values their Z-scores are
    not calibrated (unstructured Poisson data gives Z around +100 and every gene or gene pair
    significant). Non-negative values cannot be standardized, which is what is checked.
    """
    if model not in (None, "none") or values.shape[0] == 0 or values.shape[-1] == 0:
        return
    if float(values.min()) < 0 or float(values.max()) == 0:
        return
    import warnings

    warnings.warn(
        f'{context}: model="none" assumes values standardized per gene (mean 0, variance 1), '
        "but the values are non-negative (counts or normalized expression). The parametric "
        "Z-scores and p-values are not calibrated for such values. Use a count model "
        '("danb", "normal" or "bernoulli") on counts, or the permutation (non-parametric) test.',
        UserWarning,
        skip_file_prefixes=(_SCVIVA_DIR,),
    )


def warn_imputed_point_estimates(adata, test, layer_key_p_test, layer_key_np_test, context):
    """Warn when genes imputed by gimVI are tested on a single value instead of the draws.

    ``adata.uns["gimvi_posterior"]`` (written by ``setup_adata_from_gimvi``) marks imputed genes.
    Their expected counts are smooth functions of the latent, so a single layer understates
    their uncertainty and the tests call many false gene pairs; the posterior draw layers are
    meant to be tested and combined with the ``*_posterior`` functions.
    """
    info = adata.uns.get("gimvi_posterior")
    if not info or not len(info.get("imputed_genes", [])):
        return
    used = []
    if test in ("parametric", "both"):
        used.append(layer_key_p_test)
    if test in ("non-parametric", "both"):
        used.append(layer_key_np_test)
    draws = set(info.get("layers", []))
    if all(layer in draws for layer in used):
        return
    import warnings

    warnings.warn(
        f"{context}: {len(info['imputed_genes'])} genes are imputed by gimVI and tested on a "
        "single value (expected counts). These tests are anti-conservative: with held-out "
        "genes, about a sixth of the cell type-aware gene pairs that are null with the measured "
        "genes were called. Test the posterior draws with compute_cell_communication_posterior "
        "or compute_ct_cell_communication_posterior instead.",
        UserWarning,
        skip_file_prefixes=(_SCVIVA_DIR,),
    )


def warn_restricted_num_umi(adata, context, genes_desc, stacklevel=3):
    """Warn that ``num_umi`` is the sum over a restricted set of analysed genes.

    Called when the analysed genes are a subset and no ``umi_counts_obs_key`` was given.
    The results are unchanged; the warning points to ``umi_counts_obs_key`` for the full
    library size, naming a usual library-size column of ``adata.obs`` if there is one.

    The warning is attributed to the first caller outside the scviva package (e.g. the user's
    ``HarremanAnalysis.hs.*`` call, not the accessor), however deep the internal call chain;
    ``stacklevel`` is kept for backward compatibility and ignored.
    """
    import warnings

    msg = (
        f"{context}: the library size (num_umi) used by the expression model is the sum "
        f"over the {genes_desc} only, not the full library size of each cell. "
        "With a small or composition-skewed gene set this can bias the danb/normal/"
        "bernoulli models. Pass `umi_counts_obs_key` to use the full library size"
    )
    key = next((k for k in _LIBRARY_SIZE_OBS_KEYS if k in adata.obs), None)
    msg += f" (e.g. umi_counts_obs_key={key!r})." if key is not None else "."
    warnings.warn(msg, UserWarning, skip_file_prefixes=(_SCVIVA_DIR,))


def setup_anndata(
    input_adata: anndata.AnnData,
    cell_types: list,
    compute_neighbors_on_key: str,
    cell_type_key: str,
    database_varm_key: str,
    sample_key: str | None,
    spot_diameter: int,
) -> anndata.AnnData:
    """Create a deconvolution AnnData object from cell-type layers."""
    barcode_key = "barcodes"
    database = input_adata.varm[database_varm_key]
    obs_names = input_adata.obs_names
    var_names = input_adata.var_names
    obsm_neighbors = input_adata.obsm[compute_neighbors_on_key]

    adatas = []
    for ct in cell_types:
        if ct not in input_adata.layers:
            continue
        X = input_adata.layers[ct]
        obs = {barcode_key: obs_names.values, cell_type_key: [ct] * len(obs_names)}
        if sample_key is not None:
            obs[sample_key] = input_adata.obs[sample_key].values

        adata = anndata.AnnData(
            X=X,
            obs=obs,
            var=pd.DataFrame(index=var_names),
            obsm={compute_neighbors_on_key: obsm_neighbors},
        )
        adata.obs_names = [f"{name}_{ct}" for name in obs_names]
        adatas.append(adata)

    out_adata = anndata.concat(adatas, axis=0)

    out_adata.uns.update(
        {
            "database_varm_key": database_varm_key,
            "spot_diameter": spot_diameter,
            "barcode_key": barcode_key,
        }
    )
    out_adata.varm[database_varm_key] = database

    # Remove empty rows efficiently
    nonzero_mask = (
        out_adata.X.sum(axis=1).A1 > 0
        if hasattr(out_adata.X, "A1")
        else out_adata.X.sum(axis=1) > 0
    )
    out_adata = out_adata[nonzero_mask].copy()

    return out_adata


def setup_deconv_adata(
    adata: anndata.AnnData,
    compute_neighbors_on_key: str | None = None,
    sample_key: str | None = None,
    cell_type_list: list | None = None,
    cell_type_key: str | None = None,
    spot_diameter: int | None = None,
    verbose: bool | None = False,
):
    """Set up deconvolution AnnData.

    Parameters
    ----------
    adata
        AnnData object.
    compute_neighbors_on_key
        Key in `adata.obsm` to use for computing neighbors. If `None`, use neighbors stored in
        `adata`. If no neighbors have been previously computed an error will be raised.
    sample_key
        Sample information in case the data contains different samples or samples from different
        conditions. Input is key in `adata.obs`.
    cell_type_list
        Cell type or cluster information for the cell-cell communication analysis. Input is a list
        of keys in `adata.layers`.
    cell_type_key
        Cell type or cluster information for the cell-cell communication analysis. Input is key in
        `adata.obs`.
    spot_diameter
        Spot diameter of the spatial technology the dataset belongs to.
    verbose : bool, optional (default: False)
        Whether to print progress and status messages.

    """
    start = time.time()
    if verbose:
        print("Setting up deconvolution data...")

    uns = adata.uns
    deconv_adata = setup_anndata(
        input_adata=adata,
        cell_types=cell_type_list,
        compute_neighbors_on_key=compute_neighbors_on_key,
        cell_type_key=cell_type_key,
        database_varm_key=uns["database_varm_key"],
        sample_key=sample_key,
        spot_diameter=spot_diameter,
    )

    deconv_adata.uns.update(
        {
            "cell_type_key": cell_type_key,
            "layer_key": None,
            "deconv_data": True,
            "database": uns["database"],
        }
    )

    if uns["database"] in {"LR", "both"}:
        deconv_adata.uns.update(
            {
                "ligand": uns["ligand"],
                "receptor": uns["receptor"],
                "LR_database": uns["LR_database"],
            }
        )

    if uns["database"] in {"transporter", "both"}:
        deconv_adata.uns.update(
            {
                "importer": uns["importer"],
                "exporter": uns["exporter"],
                "import_export": uns["import_export"],
                "num_metabolites": uns["num_metabolites"],
                "metabolite_database": uns["metabolite_database"],
            }
        )

    if verbose:
        print("Finished setting up deconvolution data in %.3f seconds" % (time.time() - start))

    return adata, deconv_adata


def modify_uns_hotspot(adata):
    """Move Hotspot fields into write-compatible AnnData locations."""
    if "modules" in adata.uns.keys():
        adata.var["modules"] = adata.uns["modules"]
        del adata.uns["modules"]

    if "super_modules" in adata.uns.keys():
        adata.var["super_modules"] = adata.uns["super_modules"]
        del adata.uns["super_modules"]

    if "lc_zs" in adata.uns.keys():
        genes = [
            " - ".join(gene) if isinstance(gene, tuple) else gene
            for gene in adata.uns["lc_zs"].columns
        ]
        adata.uns["lc_zs"].index = genes
        adata.uns["lc_zs"].columns = genes

    return


def modify_uns_harreman(adata):
    """Convert Harreman fields to h5ad-compatible representations."""
    uns_keys = ["ligand", "receptor", "LR_database", "importer", "exporter", "import_export"]
    for uns_key in uns_keys:
        if uns_key in adata.uns.keys():
            adata.uns[uns_key] = adata.uns[uns_key].fillna("NA")

    if "LR_database" in adata.uns.keys():
        adata.uns["LR_database"].columns = [
            col.replace(".", "_") for col in adata.uns["LR_database"].columns
        ]
        adata.uns["LR_database"]["ligand_transmembrane"] = adata.uns["LR_database"][
            "ligand_transmembrane"
        ].astype(str)
        adata.uns["LR_database"]["receptor_transmembrane"] = adata.uns["LR_database"][
            "receptor_transmembrane"
        ].astype(str)

    if "gene_pairs" in adata.uns.keys():
        gene_pairs_tmp = [
            (x, " - ".join(y) if isinstance(y, list | tuple) else y)
            for x, y in adata.uns["gene_pairs"]
        ]
        gene_pairs_tmp = [
            (" - ".join(x) if isinstance(x, list | tuple) else x, y) for x, y in gene_pairs_tmp
        ]
        adata.uns["gene_pairs"] = ["_".join(gp) for gp in gene_pairs_tmp]

    if "gene_pairs_sig" in adata.uns.keys():
        gene_pairs_sig_tmp = [
            (x, " - ".join(y) if isinstance(y, list | tuple) else y)
            for x, y in adata.uns["gene_pairs_sig"]
        ]
        gene_pairs_sig_tmp = [
            (" - ".join(x) if isinstance(x, list | tuple) else x, y) for x, y in gene_pairs_sig_tmp
        ]
        adata.uns["gene_pairs_sig"] = ["_".join(gp) for gp in gene_pairs_sig_tmp]

    if "gene_pairs_ind" in adata.uns.keys():
        gene_pairs_ind_tmp = [
            (x, " - ".join(map(str, y)) if isinstance(y, list | tuple) else str(y))
            for x, y in adata.uns["gene_pairs_ind"]
        ]
        gene_pairs_ind_tmp = [
            (" - ".join(map(str, x)) if isinstance(x, list | tuple) else str(x), y)
            for x, y in gene_pairs_ind_tmp
        ]
        adata.uns["gene_pairs_ind"] = ["_".join(gp) for gp in gene_pairs_ind_tmp]

    if "gene_pairs_sig_ind" in adata.uns.keys():
        gene_pairs_sig_ind_tmp = [
            (x, " - ".join(map(str, y)) if isinstance(y, list | tuple) else str(y))
            for x, y in adata.uns["gene_pairs_sig_ind"]
        ]
        gene_pairs_sig_ind_tmp = [
            (" - ".join(map(str, x)) if isinstance(x, list | tuple) else str(x), y)
            for x, y in gene_pairs_sig_ind_tmp
        ]
        adata.uns["gene_pairs_sig_ind"] = ["_".join(gp) for gp in gene_pairs_sig_ind_tmp]

    if "gene_pairs_per_metabolite" in adata.uns.keys():
        adata.uns["gene_pairs_per_metabolite"] = {
            key: {
                "gene_pair": [
                    (" - ".join(gp_1) if isinstance(gp_1, list | tuple) else gp_1, gp_2)
                    for gp_1, gp_2 in subdict["gene_pair"]
                ],
                "gene_type": subdict["gene_type"],
            }
            for key, subdict in adata.uns["gene_pairs_per_metabolite"].items()
        }
        adata.uns["gene_pairs_per_metabolite"] = {
            key: {
                "gene_pair": [
                    (gp_1, " - ".join(gp_2) if isinstance(gp_2, list | tuple) else gp_2)
                    for gp_1, gp_2 in subdict["gene_pair"]
                ],
                "gene_type": subdict["gene_type"],
            }
            for key, subdict in adata.uns["gene_pairs_per_metabolite"].items()
        }

    if "gene_pairs_per_ct_pair" in adata.uns.keys():
        adata.uns["gene_pairs_per_ct_pair"] = {
            key: [(x, " - ".join(y) if isinstance(y, list | tuple) else y) for x, y in tuples_list]
            for key, tuples_list in adata.uns["gene_pairs_per_ct_pair"].items()
        }
        adata.uns["gene_pairs_per_ct_pair"] = {
            key: [(" - ".join(x) if isinstance(x, list | tuple) else x, y) for x, y in tuples_list]
            for key, tuples_list in adata.uns["gene_pairs_per_ct_pair"].items()
        }
        adata.uns["gene_pairs_per_ct_pair"] = {
            " - ".join(key): value for key, value in adata.uns["gene_pairs_per_ct_pair"].items()
        }

    if "gene_pairs_per_ct_pair_ind" in adata.uns.keys():
        adata.uns["gene_pairs_per_ct_pair_ind"] = {
            " - ".join(key): value
            for key, value in adata.uns["gene_pairs_per_ct_pair_ind"].items()
        }

    if "gene_pairs_per_ct_pair_sig_ind" in adata.uns.keys():
        adata.uns["gene_pairs_per_ct_pair_sig_ind"] = {
            " - ".join(key): value
            for key, value in adata.uns["gene_pairs_per_ct_pair_sig_ind"].items()
        }

    if "gene_pairs_ind_per_ct_pair" in adata.uns.keys():
        adata.uns["gene_pairs_ind_per_ct_pair"] = {
            key: [
                (x, " - ".join(map(str, y)) if isinstance(y, list | tuple) else y)
                for x, y in tuples_list
            ]
            for key, tuples_list in adata.uns["gene_pairs_ind_per_ct_pair"].items()
        }
        adata.uns["gene_pairs_ind_per_ct_pair"] = {
            key: [
                (" - ".join(map(str, x)) if isinstance(x, list | tuple) else x, y)
                for x, y in tuples_list
            ]
            for key, tuples_list in adata.uns["gene_pairs_ind_per_ct_pair"].items()
        }
        adata.uns["gene_pairs_ind_per_ct_pair"] = {
            " - ".join(key): value
            for key, value in adata.uns["gene_pairs_ind_per_ct_pair"].items()
        }

    if "gene_pairs_ind_per_ct_pair_sig" in adata.uns.keys():
        adata.uns["gene_pairs_ind_per_ct_pair_sig"] = {
            key: [
                (x, " - ".join(map(str, y)) if isinstance(y, list | tuple) else y)
                for x, y in tuples_list
            ]
            for key, tuples_list in adata.uns["gene_pairs_ind_per_ct_pair_sig"].items()
        }
        adata.uns["gene_pairs_ind_per_ct_pair_sig"] = {
            key: [
                (" - ".join(map(str, x)) if isinstance(x, list | tuple) else x, y)
                for x, y in tuples_list
            ]
            for key, tuples_list in adata.uns["gene_pairs_ind_per_ct_pair_sig"].items()
        }
        adata.uns["gene_pairs_ind_per_ct_pair_sig"] = {
            " - ".join(key): value
            for key, value in adata.uns["gene_pairs_ind_per_ct_pair_sig"].items()
        }

    if "ccc_results" in adata.uns.keys():
        adata.uns["ccc_results"]["cell_com_df_gp"] = adata.uns["ccc_results"][
            "cell_com_df_gp"
        ].map(lambda x: " - ".join(x) if isinstance(x, (list, tuple)) else x)
        adata.uns["ccc_results"]["cell_com_df_m"] = adata.uns["ccc_results"]["cell_com_df_m"].map(
            lambda x: " - ".join(x) if isinstance(x, (list, tuple)) else x
        )
        if "cell_com_df_gp_sig" in adata.uns["ccc_results"].keys():
            adata.uns["ccc_results"]["cell_com_df_gp_sig"] = adata.uns["ccc_results"][
                "cell_com_df_gp_sig"
            ].map(lambda x: " - ".join(x) if isinstance(x, (list, tuple)) else x)
            adata.uns["ccc_results"]["cell_com_df_m_sig"] = adata.uns["ccc_results"][
                "cell_com_df_m_sig"
            ].map(lambda x: " - ".join(x) if isinstance(x, (list, tuple)) else x)

    if "ct_ccc_results" in adata.uns.keys():
        adata.uns["ct_ccc_results"]["cell_com_df_gp"] = adata.uns["ct_ccc_results"][
            "cell_com_df_gp"
        ].map(lambda x: " - ".join(x) if isinstance(x, (list, tuple)) else x)
        adata.uns["ct_ccc_results"]["cell_com_df_m"] = adata.uns["ct_ccc_results"][
            "cell_com_df_m"
        ].map(lambda x: " - ".join(x) if isinstance(x, (list, tuple)) else x)
        if "cell_com_df_gp_sig" in adata.uns["ct_ccc_results"].keys():
            adata.uns["ct_ccc_results"]["cell_com_df_gp_sig"] = adata.uns["ct_ccc_results"][
                "cell_com_df_gp_sig"
            ].map(lambda x: " - ".join(x) if isinstance(x, (list, tuple)) else x)
            adata.uns["ct_ccc_results"]["cell_com_df_m_sig"] = adata.uns["ct_ccc_results"][
                "cell_com_df_m_sig"
            ].map(lambda x: " - ".join(x) if isinstance(x, (list, tuple)) else x)

    return


def write_h5ad(
    adata: anndata.AnnData,
    filename: str | None = None,
):
    """
    Save an AnnData object to disk with Harreman-compatible preprocessing.

    Parameters
    ----------
    adata : AnnData
        The AnnData object to save.
    filename : str, optional
        Path to the output `.h5ad` file. If omitted, an error is raised.

    Notes
    -----
    The wrapper ensures that custom Harreman/Hotspot fields remain fully restorable
    when loading the file with `read_h5ad()`.
    """
    if filename is None:
        raise ValueError("Please provide the path to save the file.")
    elif not filename.endswith("h5ad"):
        filename = filename + ".h5ad"

    if "distances" in adata.obsp.keys():
        adata.obsp["distances"] = adata.obsp["distances"].tocsr()

    modify_uns_hotspot(adata)
    modify_uns_harreman(adata)
    adata.write(filename)


def recover_uns_hotspot(adata):
    """Restore Hotspot fields after reading an h5ad file."""
    if "modules" not in adata.uns and "modules" in adata.var.columns:
        adata.uns["modules"] = adata.var["modules"].dropna().astype(int).copy()
        del adata.var["modules"]

    if "super_modules" not in adata.uns and "super_modules" in adata.var.columns:
        adata.uns["super_modules"] = adata.var["super_modules"].dropna().astype(int).copy()
        del adata.var["super_modules"]

    if "lc_zs" in adata.uns:
        adata.uns["lc_zs"].index = [
            tuple(g.split(" - ")) if " - " in g else g for g in adata.uns["lc_zs"].index
        ]
        adata.uns["lc_zs"].columns = [
            tuple(g.split(" - ")) if " - " in g else g for g in adata.uns["lc_zs"].columns
        ]


def recover_uns_harreman(adata):
    """Restore Harreman fields after reading an h5ad file."""
    uns_keys = ["ligand", "receptor", "LR_database", "importer", "exporter", "import_export"]
    for uns_key in uns_keys:
        if uns_key in adata.uns.keys():
            adata.uns[uns_key] = adata.uns[uns_key].replace("NA", np.nan)

    if "LR_database" in adata.uns:
        original_columns = [
            "interaction_name",
            "pathway_name",
            "agonist",
            "antagonist",
            "co_A_receptor",
            "co_I_receptor",
            "evidence",
            "annotation",
            "interaction_name_2",
            "is_neurotransmitter",
            "ligand.symbol",
            "ligand.family",
            "ligand.location",
            "ligand.keyword",
            "ligand.secreted_type",
            "ligand.transmembrane",
            "receptor.symbol",
            "receptor.family",
            "receptor.location",
            "receptor.keyword",
            "receptor.surfaceome_main",
            "receptor.surfaceome_sub",
            "receptor.adhesome",
            "receptor.secreted_type",
            "receptor.transmembrane",
            "version",
        ]
        mod_columns = [col.replace(".", "_") for col in original_columns]
        # `df[cols].columns = ...` renames the columns of the temporary object
        # returned by `__getitem__`, not `df` itself — it's a silent no-op.
        # `.rename` mutates (via reassignment) the actual stored DataFrame.
        adata.uns["LR_database"] = adata.uns["LR_database"].rename(
            columns=dict(zip(mod_columns, original_columns, strict=True))
        )

    if "gene_pairs" in adata.uns:
        gene_pairs_tmp = [tuple(gp.split("_")) for gp in adata.uns["gene_pairs"]]
        gene_pairs_tmp = [
            (x, list(y.split(" - ")) if " - " in y else y) for x, y in gene_pairs_tmp
        ]
        adata.uns["gene_pairs"] = [
            (list(x.split(" - ")) if " - " in x else x, y) for x, y in gene_pairs_tmp
        ]

    if "gene_pairs_sig" in adata.uns:
        gene_pairs_sig_tmp = [tuple(gp.split("_")) for gp in adata.uns["gene_pairs_sig"]]
        gene_pairs_sig_tmp = [
            (x, list(y.split(" - ")) if " - " in y else y) for x, y in gene_pairs_sig_tmp
        ]
        adata.uns["gene_pairs_sig"] = [
            (list(x.split(" - ")) if " - " in x else x, y) for x, y in gene_pairs_sig_tmp
        ]

    if "gene_pairs_ind" in adata.uns:
        gene_pairs_ind_tmp = [tuple(gp.split("_")) for gp in adata.uns["gene_pairs_ind"]]
        gene_pairs_ind_tmp = [
            (x, [int(val) for val in y.split(" - ")] if " - " in y else int(y))
            for x, y in gene_pairs_ind_tmp
        ]
        adata.uns["gene_pairs_ind"] = [
            ([int(val) for val in x.split(" - ")] if " - " in x else int(x), y)
            for x, y in gene_pairs_ind_tmp
        ]

    if "gene_pairs_sig_ind" in adata.uns:
        gene_pairs_sig_ind_tmp = [tuple(gp.split("_")) for gp in adata.uns["gene_pairs_sig_ind"]]
        gene_pairs_sig_ind_tmp = [
            (x, [int(val) for val in y.split(" - ")] if " - " in y else int(y))
            for x, y in gene_pairs_sig_ind_tmp
        ]
        adata.uns["gene_pairs_sig_ind"] = [
            ([int(val) for val in x.split(" - ")] if " - " in x else int(x), y)
            for x, y in gene_pairs_sig_ind_tmp
        ]

    def recover_tuple_or_list(g):
        return g.split(" - ") if " - " in g else g

    def recover_index(g):
        """A gene index, or the list of indices of a complex (written as "i - j")."""
        g = str(g)
        return [int(val) for val in g.split(" - ")] if " - " in g else int(g)

    if "gene_pairs_per_metabolite" in adata.uns:
        for _key, subdict in adata.uns["gene_pairs_per_metabolite"].items():
            subdict["gene_pair"] = [
                (recover_tuple_or_list(gp1), recover_tuple_or_list(gp2))
                for gp1, gp2 in subdict["gene_pair"]
            ]

    if "gene_pairs_per_ct_pair" in adata.uns:
        adata.uns["gene_pairs_per_ct_pair"] = {
            tuple(k.split(" - ")): [
                (recover_tuple_or_list(pair[0]), recover_tuple_or_list(pair[1])) for pair in v
            ]
            for k, v in adata.uns["gene_pairs_per_ct_pair"].items()
        }

    if "gene_pairs_per_ct_pair_ind" in adata.uns:
        adata.uns["gene_pairs_per_ct_pair_ind"] = {
            tuple(k.split(" - ")): v for k, v in adata.uns["gene_pairs_per_ct_pair_ind"].items()
        }

    if "gene_pairs_per_ct_pair_sig_ind" in adata.uns:
        adata.uns["gene_pairs_per_ct_pair_sig_ind"] = {
            tuple(k.split(" - ")): v
            for k, v in adata.uns["gene_pairs_per_ct_pair_sig_ind"].items()
        }

    if "gene_pairs_ind_per_ct_pair" in adata.uns:
        adata.uns["gene_pairs_ind_per_ct_pair"] = {
            tuple(k.split(" - ")): [(recover_index(pair[0]), recover_index(pair[1])) for pair in v]
            for k, v in adata.uns["gene_pairs_ind_per_ct_pair"].items()
        }

    if "gene_pairs_ind_per_ct_pair_sig" in adata.uns:
        adata.uns["gene_pairs_ind_per_ct_pair_sig"] = {
            tuple(k.split(" - ")): [(recover_index(pair[0]), recover_index(pair[1])) for pair in v]
            for k, v in adata.uns["gene_pairs_ind_per_ct_pair_sig"].items()
        }

    def restore_list(x):
        if isinstance(x, str) and " - " in x:
            return x.split(" - ")
        return x

    if "ccc_results" in adata.uns:
        for key in ["cell_com_df_gp", "cell_com_df_m", "cell_com_df_gp_sig", "cell_com_df_m_sig"]:
            if key in adata.uns["ccc_results"]:
                df = adata.uns["ccc_results"][key]
                adata.uns["ccc_results"][key] = df.map(restore_list)

    if "ct_ccc_results" in adata.uns:
        for key in ["cell_com_df_gp", "cell_com_df_m", "cell_com_df_gp_sig", "cell_com_df_m_sig"]:
            if key in adata.uns["ct_ccc_results"]:
                df = adata.uns["ct_ccc_results"][key]
                adata.uns["ct_ccc_results"][key] = df.map(restore_list)

    return


def read_h5ad(
    filename: str,
):
    """
    Load an AnnData object from disk and restore Harreman-specific metadata.

    Parameters
    ----------
    filename : str
        Path to the `.h5ad` file to load.

    Returns
    -------
    AnnData
        The fully restored AnnData object with Harreman metadata recovered.
    """
    adata = anndata.read_h5ad(filename)

    if "genes" in adata.uns:
        adata.uns["genes"] = list(adata.uns["genes"])

    recover_uns_hotspot(adata)
    recover_uns_harreman(adata)

    return adata

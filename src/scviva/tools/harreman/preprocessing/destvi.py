"""Deconvolved AnnData for Harreman from a trained DestVI model, with posterior draws."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import anndata
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

POSTERIOR_MEAN_LAYER = "posterior_mean"
POSTERIOR_DRAW_PREFIX = "posterior_draw_"
_DB_UNS_KEYS = {
    "LR": ("ligand", "receptor", "LR_database"),
    "transporter": (
        "importer",
        "exporter",
        "import_export",
        "num_metabolites",
        "metabolite_database",
    ),
}


def proportion_thresholds(
    proportions: pd.DataFrame,
    proportion_threshold: Literal["mean_std"] | float | dict | None = 0.05,
) -> dict:
    """Per cell type proportion above which a cell type is considered present in a spot.

    A float applies to every cell type (default 0.05); a dict gives one value per cell type;
    ``"mean_std"`` uses the mean + standard deviation of the cell type's proportions over spots
    (the rule of the DestVI tutorial); ``None`` keeps every positive proportion (DestVI
    proportions are never exactly zero).

    On MERFISH colon cells binned into pseudo-Visium spots (3.5 cell types per spot), 0.05 kept
    2.7 cell types per spot and ``"mean_std"`` 1.3; with 0.05 the communication calls from the
    deconvolved data matched those from the true per-cell-type counts (F1 0.53 vs 0.51 against
    single-cell Harreman), with ``"mean_std"`` recall dropped by half.
    """
    if proportion_threshold is None:
        return dict.fromkeys(proportions.columns, 0.0)
    if isinstance(proportion_threshold, str):
        if proportion_threshold != "mean_std":
            raise ValueError("proportion_threshold must be 'mean_std', a number, a dict or None.")
        return (proportions.mean() + proportions.std()).to_dict()
    if isinstance(proportion_threshold, dict):
        missing = set(proportions.columns) - set(proportion_threshold)
        if missing:
            raise ValueError(f"No proportion threshold for cell types {sorted(missing)}.")
        return {ct: float(proportion_threshold[ct]) for ct in proportions.columns}
    return dict.fromkeys(proportions.columns, float(proportion_threshold))


def setup_deconv_adata_from_destvi(
    adata: anndata.AnnData,
    model,
    compute_neighbors_on_key: str,
    cell_type_key: str = "cell_type",
    sample_key: str | None = None,
    cell_types: Sequence[str] | None = None,
    genes: Sequence[str] | None = None,
    proportion_threshold: Literal["mean_std"] | float | dict | None = 0.05,
    n_samples: int = 10,
    sample_latent: bool = True,
    spot_diameter: float | None = None,
    seed: int = 0,
    batch_size: int | None = None,
) -> anndata.AnnData:
    """Build a deconvolved AnnData (one observation per cell type and spot) from DestVI.

    The observations are the (spot, cell type) pairs whose posterior-mean proportion exceeds the
    cell type's threshold; they are the same in every layer. Their values are the spot's counts
    attributed to the cell type (:meth:`~scviva.model.DestVI.sample_expression_for_ct`):

    - ``X`` and ``layers["posterior_mean"]``: the expected attribution (counts times the
      attribution probabilities, spot latent at its posterior mean), as
      :meth:`~scviva.model.DestVI.get_expression_for_ct`.
    - ``layers["posterior_draw_<d>"]`` (``d < n_samples``): integer counts drawn from the
      posterior (multinomial attribution of the counts; with ``sample_latent`` the spot latent
      is drawn too). Run the cell type-aware communication analysis on every draw with
      :func:`~scviva.tools.harreman.tools.compute_ct_cell_communication_posterior`.

    Parameters
    ----------
    adata
        Spatial AnnData the model was trained on (its ``obs_names`` must contain the model's
        spots). Coordinates are read from ``adata.obsm[compute_neighbors_on_key]``; if
        :func:`~scviva.tools.harreman.preprocessing.extract_interaction_db` was run on it, the
        database is copied (and ``genes`` defaults to the database genes).
    model
        Trained :class:`~scviva.model.DestVI`.
    compute_neighbors_on_key
        Key in ``adata.obsm`` with the spot coordinates.
    cell_type_key
        Name of the ``obs`` column holding the cell type of each observation.
    sample_key
        Key in ``adata.obs`` with the sample of each spot, copied to the observations.
    cell_types
        Cell types to include (default: all cell types of the model).
    genes
        Genes to include (default: the genes of the interaction database in ``adata.varm`` if
        present, otherwise all genes of the model). The draws are stored as sparse matrices, but
        each draw is computed densely for all spots and cell types, so restrict the genes for
        large panels.
    proportion_threshold
        See :func:`proportion_thresholds`. Default ``0.05``.
    n_samples
        Number of posterior draws (layers). ``0`` builds the posterior mean only.
    sample_latent
        Draw the spot latent in each draw (models with ``n_latent_amortization``).
    spot_diameter
        Spot diameter, used for the intra-spot edges of the neighbourhood graph.
    seed
        Seed of the draws (draw ``d`` uses ``seed + d``).
    batch_size
        Minibatch size of the model passes.

    Returns
    -------
    Deconvolved AnnData with ``obs[["barcodes", cell_type_key, "proportion"]]`` (and
    ``sample_key``), the spot coordinates in ``obsm[compute_neighbors_on_key]``,
    ``uns["deconv_data"] = True`` and ``uns["deconv_posterior"]`` (layers, thresholds and
    sampling settings).
    """
    spots = pd.Index(model.adata.obs_names)
    missing = spots.difference(adata.obs_names)
    if len(missing):
        raise ValueError(f"{len(missing)} spots of the model are not in adata.obs_names.")
    spot_adata = adata[spots]
    cell_types = list(model.cell_type_mapping) if cell_types is None else list(cell_types)
    db_key = adata.uns.get("database_varm_key")
    if genes is None:
        if db_key is not None and db_key in adata.varm:
            db = adata.varm[db_key]
            in_db = np.asarray((db != 0).sum(axis=1)).ravel() > 0
            genes = list(adata.var_names[in_db].intersection(model.adata.var_names, sort=False))
        else:
            genes = list(model.adata.var_names)
    genes = list(genes)

    kwargs = {"labels": cell_types, "genes": genes, "batch_size": batch_size}
    mean_counts, mean_props = model.sample_expression_for_ct(
        n_samples=1,
        sample_latent=False,
        sample_counts=False,
        return_proportions=True,
        **kwargs,
    )
    mean_counts, mean_props = (
        mean_counts[0],
        mean_props[0],
    )  # (spots, types, genes), (spots, types)
    props = pd.DataFrame(mean_props, index=spots, columns=cell_types)
    thresholds = proportion_thresholds(props, proportion_threshold)
    keep = np.column_stack([props[ct].to_numpy() > thresholds[ct] for ct in cell_types])
    spot_idx, type_idx = np.nonzero(keep.T)[::-1]  # observations ordered by cell type, then spot
    order = np.lexsort((spot_idx, type_idx))
    spot_idx, type_idx = spot_idx[order], type_idx[order]
    if len(spot_idx) == 0:
        raise ValueError("No (spot, cell type) pair passes the proportion thresholds.")

    def rows(values):  # (spots, types, genes) -> sparse (observations, genes)
        return csr_matrix(values[spot_idx, type_idx].astype(np.float32))

    obs = pd.DataFrame(
        {
            "barcodes": spots[spot_idx].to_numpy(),
            cell_type_key: pd.Categorical(np.asarray(cell_types)[type_idx], categories=cell_types),
            "proportion": mean_props[spot_idx, type_idx],
        },
        index=[
            f"{s}_{ct}"
            for s, ct in zip(spots[spot_idx], np.asarray(cell_types)[type_idx], strict=True)
        ],
    )
    if sample_key is not None:
        obs[sample_key] = spot_adata.obs[sample_key].to_numpy()[spot_idx]

    X = rows(mean_counts)
    del mean_counts
    layers = {POSTERIOR_MEAN_LAYER: X.copy()}
    draw_layers = []
    for d in range(n_samples):
        draw = model.sample_expression_for_ct(
            n_samples=1, sample_latent=sample_latent, sample_counts=True, seed=seed + d, **kwargs
        )[0]
        name = f"{POSTERIOR_DRAW_PREFIX}{d}"
        layers[name] = rows(draw)
        draw_layers.append(name)
        del draw

    out = anndata.AnnData(
        X=X,
        obs=obs,
        var=pd.DataFrame(index=pd.Index(genes)),
        layers=layers,
        obsm={
            compute_neighbors_on_key: np.asarray(spot_adata.obsm[compute_neighbors_on_key])[
                spot_idx
            ]
        },
    )
    out.uns.update(
        {
            "deconv_data": True,
            "barcode_key": "barcodes",
            "cell_type_key": cell_type_key,
            "layer_key": None,
            "deconv_posterior": {
                "layers": draw_layers,
                "mean_layer": POSTERIOR_MEAN_LAYER,
                "n_samples": int(n_samples),
                "sample_latent": bool(sample_latent),
                "seed": int(seed),
                "proportion_thresholds": {str(k): float(v) for k, v in thresholds.items()},
            },
        }
    )
    if spot_diameter is not None:
        out.uns["spot_diameter"] = spot_diameter
    if db_key is not None and db_key in adata.varm and "database" in adata.uns:
        out.varm[db_key] = adata[:, genes].varm[db_key]
        out.uns["database_varm_key"] = db_key
        out.uns["database"] = adata.uns["database"]
        for part, keys in _DB_UNS_KEYS.items():
            if adata.uns["database"] in (part, "both"):
                out.uns.update({k: adata.uns[k] for k in keys if k in adata.uns})
    logger.info(
        "setup_deconv_adata_from_destvi: %d observations (%d spots, %d cell types), %d genes, "
        "%d posterior draws.",
        out.n_obs,
        len(np.unique(spot_idx)),
        len(cell_types),
        len(genes),
        n_samples,
    )
    return out


__all__ = ["proportion_thresholds", "setup_deconv_adata_from_destvi"]

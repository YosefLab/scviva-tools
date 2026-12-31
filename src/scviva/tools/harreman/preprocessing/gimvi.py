"""Spatial AnnData for Harreman with genes imputed by a trained gimVI model, with draws."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import anndata
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse
from scvi import REGISTRY_KEYS

from .destvi import POSTERIOR_DRAW_PREFIX, POSTERIOR_MEAN_LAYER

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

GIMVI_POSTERIOR_KEY = "gimvi_posterior"


def _database_genes(genes: Sequence[str], species: str, database: str) -> list[str]:
    """The genes of ``genes`` that are in the interaction database, in the order of ``genes``."""
    from .database import extract_interaction_db

    probe = anndata.AnnData(
        X=csr_matrix((1, len(genes)), dtype=np.float32), var=pd.DataFrame(index=list(genes))
    )
    extract_interaction_db(probe, species=species, database=database)
    db = probe.varm[probe.uns["database_varm_key"]]
    in_db = np.asarray((db != 0).sum(axis=1)).ravel() > 0
    return list(probe.var_names[in_db])


def setup_adata_from_gimvi(
    adata: anndata.AnnData,
    model,
    genes: Sequence[str] | None = None,
    species: Literal["mouse", "human"] | None = None,
    database: Literal["transporter", "LR", "both"] | None = None,
    n_samples: int = 10,
    sample_latent: bool = True,
    seed: int = 0,
    batch_size: int = 128,
) -> anndata.AnnData:
    """Build a spatial AnnData with the measured genes and genes imputed by gimVI.

    Genes measured in the spatial data keep their observed counts in every layer. Genes of the
    scRNA-seq reference that are not measured are imputed with
    :meth:`~scviva.model.GIMVI.sample_imputed_counts` (on the scale of the spatial counts):

    - ``X`` and ``layers["posterior_mean"]``: expected counts (latent at its posterior mean).
    - ``layers["posterior_draw_<d>"]`` (``d < n_samples``): integer counts drawn from the
      posterior (latent and counts sampled).

    Test communication on the draws with
    :func:`~scviva.tools.harreman.tools.compute_cell_communication_posterior` or
    :func:`~scviva.tools.harreman.tools.compute_ct_cell_communication_posterior` (Rubin's rules,
    the default). Tests on the expected counts alone are anti-conservative for imputed genes: on
    MERFISH colon data with database genes held out and imputed from scRNA-seq, the expected
    counts called many false gene pairs (cell type-aware: false-positive rate 0.17 among pairs
    that are null with the measured genes, precision 0.44 non-parametric and 0.11 parametric),
    while 10 count draws combined with Rubin's rules kept it at 0.03 (precision 0.73 and 0.68),
    at the cost of recall (0.40 instead of 0.76). Imputed genes mostly carry the cell-type
    composition of the neighbourhood: imputing them with their cell-type average gave almost
    the same results as gimVI.

    Parameters
    ----------
    adata
        Spatial AnnData whose ``obs_names`` contain the cells of the model's spatial data, with
        the coordinates in ``obsm``. Its ``obs`` and ``obsm`` are copied.
    model
        Trained :class:`~scviva.model.GIMVI`.
    genes
        Genes to include, measured or not; every gene must be in the scRNA-seq reference or
        measured in the spatial data. Default: with ``species`` and ``database``, the genes of
        the interaction database among the reference genes and the measured genes.
    species
        Species of the interaction database used to choose ``genes``.
    database
        Interaction database used to choose ``genes`` (see
        :func:`~scviva.tools.harreman.preprocessing.extract_interaction_db`).
    n_samples
        Number of posterior draws (layers). ``0`` builds the expected counts only.
    sample_latent
        Draw the latent of each cell in each draw.
    seed
        Seed of the draws (draw ``d`` uses ``seed + d``).
    batch_size
        Minibatch size of the model passes.

    Returns
    -------
    AnnData with the cells of the model's spatial data, ``var["imputed"]`` (whether the gene is
    imputed) and ``uns["gimvi_posterior"]`` (layers, imputed genes and sampling settings). Run
    :func:`~scviva.tools.harreman.preprocessing.extract_interaction_db` on it before the
    communication analysis.
    """
    st_model = model.adatas[1]
    cells = pd.Index(st_model.obs_names)
    missing = cells.difference(adata.obs_names)
    if len(missing):
        raise ValueError(f"{len(missing)} cells of the model are not in adata.obs_names.")
    measured = pd.Index(st_model.var_names)
    reference = pd.Index(model.adatas[0].var_names)
    if genes is None:
        if species is None or database is None:
            raise ValueError(
                "Pass `genes`, or `species` and `database` to use the database genes."
            )
        genes = _database_genes(reference.union(measured, sort=False), species, database)
    genes = list(dict.fromkeys(genes))
    unknown = [g for g in genes if g not in measured and g not in reference]
    if unknown:
        raise ValueError(f"Genes neither measured nor in the scRNA-seq reference: {unknown[:10]}")
    is_imputed = np.array([g not in measured for g in genes])
    imputed = [g for g, i in zip(genes, is_imputed, strict=True) if i]

    # the counts the model was trained on (its registered layer)
    counts = model.adata_managers["spatial"].get_from_registry(REGISTRY_KEYS.X_KEY)
    counts = counts[:, measured.get_indexer([g for g in genes if g in measured])]
    x_measured = counts.toarray() if issparse(counts) else np.asarray(counts)
    measured_pos = np.flatnonzero(~is_imputed)
    imputed_pos = np.flatnonzero(is_imputed)

    def assemble(values):
        full = np.zeros((len(cells), len(genes)), dtype=np.float32)
        full[:, measured_pos] = x_measured
        if len(imputed):
            full[:, imputed_pos] = values
        return csr_matrix(full)

    def sample(**kwargs):
        if not imputed:
            return None
        return model.sample_imputed_counts(gene_list=imputed, batch_size=batch_size, **kwargs)[0]

    X = assemble(sample(n_samples=1, sample_latent=False, sample_counts=False))
    layers = {POSTERIOR_MEAN_LAYER: X.copy()}
    draw_layers = []
    for d in range(n_samples):
        name = f"{POSTERIOR_DRAW_PREFIX}{d}"
        layers[name] = assemble(
            sample(n_samples=1, sample_latent=sample_latent, sample_counts=True, seed=seed + d)
        )
        draw_layers.append(name)

    obs = adata.obs.loc[cells].copy()
    positions = adata.obs_names.get_indexer(cells)
    out = anndata.AnnData(
        X=X,
        obs=obs,
        var=pd.DataFrame({"imputed": is_imputed}, index=pd.Index(genes)),
        layers=layers,
        obsm={k: np.asarray(v)[positions] for k, v in adata.obsm.items()},
    )
    out.uns[GIMVI_POSTERIOR_KEY] = {
        "layers": draw_layers,
        "mean_layer": POSTERIOR_MEAN_LAYER,
        "imputed_genes": imputed,
        "n_samples": int(n_samples),
        "sample_latent": bool(sample_latent),
        "seed": int(seed),
    }
    library = model.adata_managers["spatial"].get_from_registry(REGISTRY_KEYS.X_KEY).sum(1)
    n_empty = int((np.asarray(library).ravel() == 0).sum())
    if n_empty and imputed:
        logger.warning(
            "setup_adata_from_gimvi: %d cells have no counts on the measured genes; their "
            "imputed values are 0.",
            n_empty,
        )
    logger.info(
        "setup_adata_from_gimvi: %d cells, %d genes (%d imputed), %d posterior draws.",
        out.n_obs,
        len(genes),
        len(imputed),
        n_samples,
    )
    return out

"""Build VISION inputs from a trained ResolVI model."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import anndata
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scvi import REGISTRY_KEYS

from .destvi import _normalize_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

RAW_LAYER = "raw"
CORRECTED_LAYER = "corrected"
CORRECTED_DRAW_PREFIX = "corrected_draw_"
RESOLVI_UNS_KEY = "vision_resolvi"


def setup_adata_from_resolvi(
    adata: anndata.AnnData,
    model,
    genes: Sequence[str] | None = None,
    n_samples: int = 0,
    sample_latent: bool = True,
    reassign_diffusion: bool = False,
    scale_factor: float = 1e4,
    seed: int = 0,
    batch_size: int | None = None,
) -> anndata.AnnData:
    """Build an AnnData for VISION with the counts of each cell corrected by ResolVI.

    ResolVI models the counts of a cell as the sum of the cell's own expression, expression
    diffusing in from its spatial neighbours (segmentation errors) and background. The
    corrected counts are the cell's own share of its observed counts
    (:meth:`~scviva.model.ResolVI.sample_corrected_counts`). All layers are normalized to
    ``scale_factor`` per cell and not log-transformed (VISION applies ``log2(x + 1)`` when it
    scores signatures):

    - ``layers["raw"]``: the observed counts the model was trained on.
    - ``layers["corrected"]`` (also ``X``): the expected own counts, with the latent of each cell
      at its posterior mean.
    - ``layers["corrected_draw_<d>"]`` (``d < n_samples``): integer own counts drawn from the
      posterior (with ``sample_latent`` the latent is drawn too). Run
      :func:`~scviva.tools.vision.compute_signatures_per_group` on the draws
      (``norm_data_key=[...]``) and combine them with
      :func:`~scviva.tools.vision.summarize_layers`.

    Which layer to use: spillover from neighbouring cells makes the markers of a cell's
    neighbours look spatially organised within its cell type when signature autocorrelation is
    tested on ``raw``. The corrected counts remove most of these calls (the draws more than the
    mean), at some cost in recall. Per-cell signature scores are as close to the uncontaminated
    ones with ``raw`` as with ``corrected``, and the draws add sampling noise, so use ``raw`` or
    ``corrected`` to score cells. Do not use
    :meth:`~scviva.model.ResolVI.get_normalized_expression` for autocorrelation: decoded
    expression is smooth, so are its random background signatures, and the test has no power.

    Parameters
    ----------
    adata
        AnnData whose ``obs_names`` contain the cells of the model (usually the AnnData the
        model was trained on). Its ``obs`` and ``obsm`` are copied.
    model
        Trained :class:`~scviva.model.ResolVI`.
    genes
        Genes to include (default: all genes of the model). Signatures are scored and their
        random background drawn on these genes.
    n_samples
        Number of posterior draws (``0``: the expected counts only).
    sample_latent
        Draw the latent of each cell in each draw.
    reassign_diffusion
        Give the counts that diffused into a cell back to the neighbour they came from, instead
        of dropping them.
    scale_factor
        Total of the normalized values of each cell.
    seed
        Seed of the draws (draw ``d`` uses ``seed + d``).
    batch_size
        Minibatch size of the model passes.

    Returns
    -------
    AnnData with the model's cells and ``genes``, the layers above and ``uns["vision_resolvi"]``
    (layer names and settings).
    """
    cells = pd.Index(model.adata.obs_names)
    missing = cells.difference(adata.obs_names)
    if len(missing):
        raise ValueError(f"{len(missing)} cells of the model are not in adata.obs_names.")
    model_genes = pd.Index(model.adata.var_names)
    if genes is None:
        genes = list(model_genes)
    missing_genes = pd.Index(list(genes)).difference(model_genes)
    if len(missing_genes):
        raise ValueError(f"{len(missing_genes)} genes are not genes of the model.")
    # the model returns genes in its own order
    gene_mask = np.asarray(model_genes.isin(list(genes)))
    genes = list(model_genes[gene_mask])

    raw = csr_matrix(model.get_from_registry(model.adata, REGISTRY_KEYS.X_KEY), dtype=np.float32)
    src = adata[cells]
    out = anndata.AnnData(
        X=_normalize_rows(raw[:, gene_mask], scale_factor),
        obs=src.obs.copy(),
        var=pd.DataFrame(index=pd.Index(genes)),
        obsm={k: v.copy() for k, v in src.obsm.items()},
    )
    out.layers[RAW_LAYER] = out.X.copy()
    kwargs = {
        "gene_list": genes,
        "reassign_diffusion": reassign_diffusion,
        "batch_size": batch_size,
    }
    mean = model.sample_corrected_counts(
        n_samples=1, sample_latent=False, sample_counts=False, seed=seed, **kwargs
    )[0]
    out.layers[CORRECTED_LAYER] = _normalize_rows(mean, scale_factor)
    out.X = out.layers[CORRECTED_LAYER].copy()
    del mean
    draw_layers = []
    for d in range(n_samples):
        draw = model.sample_corrected_counts(
            n_samples=1, sample_latent=sample_latent, sample_counts=True, seed=seed + d, **kwargs
        )[0]
        name = f"{CORRECTED_DRAW_PREFIX}{d}"
        out.layers[name] = _normalize_rows(draw, scale_factor)
        draw_layers.append(name)
        del draw
    out.uns[RESOLVI_UNS_KEY] = {
        "raw_layer": RAW_LAYER,
        "mean_layer": CORRECTED_LAYER,
        "draw_layers": draw_layers,
        "n_samples": int(n_samples),
        "sample_latent": bool(sample_latent),
        "reassign_diffusion": bool(reassign_diffusion),
        "seed": int(seed),
        "scale_factor": float(scale_factor),
    }
    logger.info(
        "setup_adata_from_resolvi: %d cells, %d genes, layers %s.",
        out.n_obs,
        out.n_vars,
        [RAW_LAYER, CORRECTED_LAYER, *draw_layers],
    )
    return out


__all__ = ["setup_adata_from_resolvi"]

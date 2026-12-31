"""Build VISION inputs from a trained DestVI model."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, issparse

if TYPE_CHECKING:
    from collections.abc import Sequence

    import anndata

logger = logging.getLogger(__name__)

SCALE_LAYER = "scale"
ATTRIBUTED_LAYER = "attributed"
ATTRIBUTED_DRAW_PREFIX = "attributed_draw_"
GAMMA_OBSM_KEY = "gamma"
PROPORTIONS_OBSM_KEY = "proportions"
DESTVI_UNS_KEY = "vision_destvi"


def _normalize_rows(x, scale_factor: float) -> csr_matrix:
    """Scale each row to sum to ``scale_factor`` (rows summing to zero stay zero)."""
    x = csr_matrix(x, dtype=np.float32)
    totals = np.asarray(x.sum(axis=1)).ravel()
    factors = np.divide(scale_factor, totals, out=np.zeros_like(totals), where=totals > 0)
    return csr_matrix(x.multiply(factors[:, None]), dtype=np.float32)


@torch.inference_mode()
def _destvi_posterior_mean(model, spot_pos, type_pos, gene_pos, batch_size):
    r"""Decoded expression, latent and proportions of DestVI at the posterior mean.

    ``get_scale_for_ct``, ``get_gamma`` and ``get_proportions`` run the encoder, which draws the
    spot latent from :math:`q(z \mid x)` in models with ``n_latent_amortization``: each call is a
    different draw. Here one pass at the mean of :math:`q(z \mid x)` gives all three, consistent
    with each other and with the posterior-mean attribution of
    :meth:`~scviva.model.DestVI.sample_expression_for_ct` (``sample_latent=False``).

    Returns the expression (observations x genes) and latent (observations x n_latent) of each
    observation's cell type in its spot, and the proportions (spots x cell types, normalized
    over the model's cell types).
    """
    from scvi import REGISTRY_KEYS

    module = model.module
    device = model.device
    n_labels = len(model.cell_type_mapping)
    n_obs = len(spot_pos)
    scale = np.zeros((n_obs, len(gene_pos)), dtype=np.float32)
    gamma = np.zeros((n_obs, module.n_latent), dtype=np.float32)
    props = np.zeros((model.adata.n_obs, n_labels), dtype=np.float32)
    order = np.argsort(spot_pos, kind="stable")
    sorted_spots = spot_pos[order]
    gene_idx = torch.as_tensor(gene_pos, dtype=torch.long, device=device)

    offset = 0
    stdl = model._make_data_loader(model.adata, batch_size=batch_size)
    for tensors in stdl:
        x = tensors[REGISTRY_KEYS.X_KEY].to(device)
        m = x.shape[0]
        batch_index = tensors[REGISTRY_KEYS.BATCH_KEY].to(device)
        ind_x = tensors[REGISTRY_KEYS.INDICES_KEY].long().ravel().to(device)
        x_obs = x.unsqueeze(0)  # (1, m, n_genes), as inference() in evaluation mode
        library = x_obs.sum(-1).unsqueeze(-1)
        if module.n_latent_amortization is not None:
            qz, _ = module.z_encoder(torch.log1p(x_obs), batch_index)
            z = qz.loc
        else:
            z = torch.log1p(x_obs)
        out = module.generative(z, ind_x, library, batch_index)
        v = out["v"][0][:, :n_labels]
        props[offset : offset + m] = (v / v.sum(-1, keepdim=True)).float().cpu().numpy()
        # (modes, n_latent, n_labels, m) -> (n_latent, n_labels, m), modes weighted as get_gamma
        g = torch.einsum("pncm,pmc->ncm", out["gamma"][0], out["proportion_modes"][0])
        lo, hi = np.searchsorted(sorted_spots, [offset, offset + m])
        if hi > lo:
            rows = order[lo:hi]
            local = torch.as_tensor(spot_pos[rows] - offset, device=device)
            types = torch.as_tensor(type_pos[rows], device=device)
            mu = out["px_mu"][0][local, types][:, gene_idx]  # (rows, genes)
            scale[rows] = mu.float().cpu().numpy()
            gamma[rows] = g[:, types, local].T.float().cpu().numpy()
        offset += m
    return scale, gamma, props


def setup_adata_from_destvi(
    adata: anndata.AnnData,
    model,
    compute_neighbors_on_key: str,
    cell_type_key: str = "cell_type",
    sample_key: str | None = None,
    cell_types: Sequence[str] | None = None,
    genes: Sequence[str] | None = None,
    proportion_threshold: Literal["mean_std"] | float | dict | None = 0.05,
    n_samples: int = 0,
    sample_latent: bool = True,
    scale_factor: float = 1e4,
    seed: int = 0,
    batch_size: int | None = None,
) -> anndata.AnnData:
    """Build an AnnData for VISION with one observation per (spot, cell type) from DestVI.

    The observations are those of
    :func:`~scviva.tools.harreman.preprocessing.setup_deconv_adata_from_destvi`: the
    (spot, cell type) pairs whose proportion exceeds the cell type's threshold, with the spot
    coordinates. Each observation carries the state of its cell type in its spot, as expression
    values (normalized, not log-transformed: VISION applies ``log2(x + 1)`` when it scores
    signatures) and as the DestVI latent:

    - ``layers["scale"]``: the expression of the cell type decoded from its latent ``gamma``
      (as :meth:`~scviva.model.DestVI.get_scale_for_ct`), times ``scale_factor``. A function of
      ``gamma`` only, so it does not depend on the spot's other cell types except through
      ``gamma`` itself.
    - ``layers["attributed"]``: the spot's observed counts attributed to the cell type (posterior
      mean, :meth:`~scviva.model.DestVI.get_expression_for_ct`), normalized to ``scale_factor``
      per observation. Data-driven, but noisier for low-proportion observations.
    - ``layers["attributed_draw_<d>"]`` (``d < n_samples``): the same for posterior draws of the
      attribution (and of the spot latent with ``sample_latent``), to measure how stable the
      autocorrelation is under posterior uncertainty.
    - ``obsm["gamma"]``: the cell type's latent in the spot (``n_latent`` columns).
    - ``obsm["proportions"]``: all cell-type proportions of the spot
      (:meth:`~scviva.model.DestVI.get_proportions`), one column per cell type, to check whether
      a signature of a cell type tracks the composition of its spots (leakage) with
      :func:`~scviva.tools.vision.compute_signatures_per_group`.

    ``scale``, ``attributed``, ``gamma`` and ``proportions`` are computed at the mean of the
    approximate posterior of the spot latent (models with ``n_latent_amortization``), so they are
    deterministic and consistent with each other. ``get_scale_for_ct``, ``get_gamma`` and
    ``get_proportions`` instead draw the latent at every call. ``X`` holds the posterior-mean
    attributed counts.

    Parameters
    ----------
    adata
        Spatial AnnData the model was trained on; coordinates in
        ``adata.obsm[compute_neighbors_on_key]``.
    model
        Trained :class:`~scviva.model.DestVI`.
    compute_neighbors_on_key
        Key in ``adata.obsm`` with the spot coordinates (copied to the output).
    cell_type_key
        Name of the ``obs`` column holding the cell type of each observation.
    sample_key
        Key in ``adata.obs`` with the sample of each spot, copied to the observations.
    cell_types
        Cell types to include (default: all cell types of the model).
    genes
        Genes to include (default: all genes of the model). Signatures are scored and their
        random background drawn on these genes.
    proportion_threshold
        See :func:`~scviva.tools.harreman.preprocessing.proportion_thresholds`. Default ``0.05``.
        Low-proportion observations have a latent pulled towards the prior and few attributed
        counts; check that results are robust to a higher threshold.
    n_samples
        Number of posterior draws of the attributed counts (``0``: posterior mean only).
    sample_latent
        Draw the spot latent in each draw (models with ``n_latent_amortization``).
    scale_factor
        Total of the normalized values of each observation.
    seed
        Seed of the draws (draw ``d`` uses ``seed + d``).
    batch_size
        Minibatch size of the model passes.

    Returns
    -------
    AnnData with ``obs[["barcodes", cell_type_key, "proportion"]]`` (and ``sample_key``), the
    layers and ``obsm`` entries above, and ``uns["vision_destvi"]`` (layer names and settings).
    """
    from scviva.tools.harreman.preprocessing.destvi import (
        POSTERIOR_DRAW_PREFIX,
        POSTERIOR_MEAN_LAYER,
        setup_deconv_adata_from_destvi,
    )

    if genes is None:
        genes = list(model.adata.var_names)
    out = setup_deconv_adata_from_destvi(
        adata,
        model,
        compute_neighbors_on_key=compute_neighbors_on_key,
        cell_type_key=cell_type_key,
        sample_key=sample_key,
        cell_types=cell_types,
        genes=genes,
        proportion_threshold=proportion_threshold,
        n_samples=n_samples,
        sample_latent=sample_latent,
        seed=seed,
        batch_size=batch_size,
    )
    # Drop the Harreman-specific bookkeeping: VISION treats observations as plain cells.
    for key in ("deconv_data", "barcode_key", "layer_key", "deconv_posterior"):
        out.uns.pop(key, None)
    for key in ("database_varm_key", "database"):
        out.uns.pop(key, None)

    model_cell_types = list(model.cell_type_mapping)
    spot_pos = model.adata.obs_names.get_indexer(out.obs["barcodes"])
    obs_types = out.obs[cell_type_key].astype(str).to_numpy()
    type_pos = np.array([model_cell_types.index(ct) for ct in obs_types])
    gene_pos = model.adata.var_names.get_indexer(pd.Index(out.var_names))
    scale, gamma, props = _destvi_posterior_mean(model, spot_pos, type_pos, gene_pos, batch_size)

    attributed = _normalize_rows(out.layers[POSTERIOR_MEAN_LAYER], scale_factor)
    draw_layers = []
    for d in range(n_samples):
        name = f"{ATTRIBUTED_DRAW_PREFIX}{d}"
        draw = out.layers.pop(f"{POSTERIOR_DRAW_PREFIX}{d}")
        out.layers[name] = _normalize_rows(draw, scale_factor)
        draw_layers.append(name)
    del out.layers[POSTERIOR_MEAN_LAYER]
    out.layers[SCALE_LAYER] = _normalize_rows(scale, scale_factor)
    out.layers[ATTRIBUTED_LAYER] = attributed
    if not issparse(out.X):
        out.X = csr_matrix(out.X)
    out.obsm[GAMMA_OBSM_KEY] = gamma
    out.obsm[PROPORTIONS_OBSM_KEY] = pd.DataFrame(
        props[spot_pos], index=out.obs_names, columns=[str(c) for c in model_cell_types]
    )

    out.uns[DESTVI_UNS_KEY] = {
        "scale_layer": SCALE_LAYER,
        "mean_layer": ATTRIBUTED_LAYER,
        "draw_layers": draw_layers,
        "n_samples": int(n_samples),
        "sample_latent": bool(sample_latent),
        "seed": int(seed),
        "scale_factor": float(scale_factor),
        "cell_type_key": cell_type_key,
    }
    logger.info(
        "setup_adata_from_destvi: %d observations, %d genes, layers %s.",
        out.n_obs,
        out.n_vars,
        [SCALE_LAYER, ATTRIBUTED_LAYER, *draw_layers],
    )
    return out


__all__ = ["setup_adata_from_destvi"]

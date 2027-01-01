"""AnnData interface of NOLAN."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from scviva.tools.nolan._model import Nolan

if TYPE_CHECKING:
    from anndata import AnnData

logger = logging.getLogger(__name__)


def _get_inputs(
    adata: AnnData, use_rep: str, spatial_key: str, sample_key: str | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    for key in (use_rep, spatial_key):
        if key not in adata.obsm:
            raise KeyError(f"{key!r} not found in `adata.obsm`.")
    if sample_key is not None and sample_key not in adata.obs:
        raise KeyError(f"{sample_key!r} not found in `adata.obs`.")
    groups = None if sample_key is None else np.asarray(adata.obs[sample_key])
    return np.asarray(adata.obsm[use_rep]), np.asarray(adata.obsm[spatial_key]), groups


def _store_labels(adata: AnnData, labels: np.ndarray, n_components: int, key: str) -> None:
    # All components are kept as categories, so colors match between fitted and new slides.
    adata.obs[key] = pd.Categorical(
        labels.astype(str), categories=[str(i) for i in range(n_components)]
    )


def find_niches(
    adata: AnnData,
    n_components: int,
    *,
    use_rep: str = "X_scVI",
    spatial_key: str = "spatial",
    sample_key: str | None = None,
    key_added: str = "nolan_niche",
    radius: Literal["auto"] | float | Mapping[object, float] = "auto",
    **kwargs,
) -> Nolan:
    """Find spatial niches shared by all slides with NOLAN.

    Parameters
    ----------
    adata
        AnnData with all slides.
    n_components
        Number of niches.
    use_rep
        Key in ``adata.obsm`` of a representation fitted on all slides together, e.g. an scVI,
        resolVI or scVIVA embedding, or DestVI cell type proportions. NOLAN does not correct
        batch effects.
    spatial_key
        Key in ``adata.obsm`` of the spatial coordinates, in the same units on every slide.
    sample_key
        Key in ``adata.obs`` of the slide of every cell. Needed if ``adata`` holds several
        slides: neighborhoods never cross slides. ``None`` treats all cells as one slide.
    key_added
        Key under which the results are stored.
    radius
        Size of the neighborhoods, see :class:`~scviva.tools.nolan.Nolan`. The keys of a mapping
        are the values of ``adata.obs[sample_key]``.
    **kwargs
        Further arguments of :class:`~scviva.tools.nolan.Nolan`.

    Returns
    -------
    The fitted :class:`~scviva.tools.nolan.Nolan` model. Also sets the following fields:

    - ``adata.obs[key_added]``: niche of every cell (categorical).
    - ``adata.uns[key_added]``: the parameters and ``start_agreement``, the mean pairwise
      adjusted Rand index between the starts. Low values mean that the niches depend on the
      start: try fewer niches or another radius.

    Examples
    --------
    >>> model = scviva.tl.nolan.find_niches(adata, 10, use_rep="X_scVI", sample_key="slide")
    >>> sc.pl.embedding(adata, "spatial", color="nolan_niche")
    """
    x, xy, groups = _get_inputs(adata, use_rep, spatial_key, sample_key)
    model = Nolan(n_components, radius, **kwargs).fit(x, xy, groups)
    model.adata_keys_ = {
        "use_rep": use_rep,
        "spatial_key": spatial_key,
        "sample_key": sample_key,
    }

    _store_labels(adata, model.labels_, n_components, key_added)
    info = {
        "use_rep": use_rep,
        "spatial_key": spatial_key,
        "n_components": n_components,
        "n_pca": model.features_.block_sizes_[0],
        "ica_weight": model.ica_weight,
        "selection": model.selection,
        "n_starts": model.n_starts,
    }
    radii = model.info_["radii"]
    if isinstance(radii[0], Mapping):
        info["radii"] = {str(g): np.array([r[g] for r in radii]) for g in radii[0]}
    else:
        info["radii"] = np.array(radii)
    # `None` cannot be written to h5ad by every supported anndata version.
    if sample_key is not None:
        info["sample_key"] = sample_key
    if model.info_["start_agreement"] is not None:
        info["start_agreement"] = model.info_["start_agreement"]
    adata.uns[key_added] = info

    if not all(record["converged"] for record in model.info_["records"]):
        logger.warning("Some NOLAN starts did not converge; consider increasing `max_iter`.")
    return model


def predict_niches(
    adata: AnnData,
    model: Nolan,
    *,
    use_rep: str | None = None,
    spatial_key: str | None = None,
    sample_key: str | None = None,
    key_added: str = "nolan_niche",
    radius: Literal["auto"] | float | Mapping[object, float] | None = None,
) -> None:
    """Label complete new slides with the niches of a fitted NOLAN model.

    Parameters
    ----------
    adata
        AnnData with complete slides. The dimensions of the representation must mean the same as
        in the fit, e.g. new slides mapped into the scVI model of the fitted slides.
    model
        Model returned by :func:`~scviva.tools.nolan.find_niches`.
    use_rep
        Key in ``adata.obsm`` of the representation. Defaults to the key of the fit.
    spatial_key
        Key in ``adata.obsm`` of the spatial coordinates. Defaults to the key of the fit.
    sample_key
        Key in ``adata.obs`` of the slide of every cell. Defaults to the key of the fit.
    key_added
        Key in ``adata.obs`` under which the niches are stored.
    radius
        Replaces the fitted radii, e.g. if the coordinates are in other units.

    Returns
    -------
    ``None``. Sets ``adata.obs[key_added]``, the niche of every cell (categorical).
    """
    keys = getattr(model, "adata_keys_", {})
    x, xy, groups = _get_inputs(
        adata,
        use_rep or keys.get("use_rep", "X_scVI"),
        spatial_key or keys.get("spatial_key", "spatial"),
        sample_key or keys.get("sample_key"),
    )
    labels = model.predict(x, xy, groups, radius=radius)
    _store_labels(adata, labels, model.n_components, key_added)

from __future__ import annotations

import warnings
from importlib import import_module
from typing import TYPE_CHECKING

from scvi import REGISTRY_KEYS, settings

from scviva._constants import SCVIVA_REGISTRY_KEYS

if TYPE_CHECKING:
    import numpy as np
    from anndata import AnnData
    from matplotlib.axes import Axes


def _import_nolan(module: str):
    """Import a NOLAN module, which not every version of scviva-tools includes."""
    try:
        return import_module(module)
    except ModuleNotFoundError as e:
        if e.name != module:  # a missing dependency of NOLAN
            raise
        raise NotImplementedError(
            "Spatial niches need NOLAN (`scviva.tl.nolan`), which is not available in this "
            "version of scviva-tools yet."
        ) from e


class SpatialNicheMixin:
    """Mixin for spatial niches from the representation of a trained model, with NOLAN.

    Applied to: SCVIVA, ResolVI, DestVI, SpatialStereoscope.

    A model can override ``_get_niche_representation`` to choose the representation. The default
    is its latent space; :class:`~scviva.model.base.SpatialDeconvolutionMixin` uses the cell type
    proportions.
    """

    def _get_niche_representation(self, adata: AnnData | None = None) -> np.ndarray:
        """Representation of every cell in which niches are found."""
        return self.get_latent_representation(adata)

    def find_niches(
        self,
        n_components: int,
        adata: AnnData | None = None,
        *,
        spatial_key: str = "spatial",
        sample_key: str | None = None,
        key_added: str = "nolan_niche",
        **kwargs,
    ):
        """Find spatial niches shared by all slides with NOLAN.

        Runs ``scviva.tl.nolan.find_niches`` on the representation of this model: the
        latent space, or the cell type proportions for deconvolution models.

        Parameters
        ----------
        n_components
            Number of niches.
        adata
            AnnData with all slides. If ``None``, uses the model's registered adata.
        spatial_key
            Key in ``adata.obsm`` of the spatial coordinates, in the same units on every slide.
        sample_key
            Key in ``adata.obs`` of the slide of every cell. Needed if ``adata`` holds several
            slides: neighborhoods never cross slides. ``None`` treats all cells as one slide.
        key_added
            Key under which the results are stored.
        **kwargs
            Further arguments of ``scviva.tl.nolan.find_niches``, e.g. ``radius``.

        Returns
        -------
        The fitted NOLAN model. Also sets the following fields:

        - ``adata.obs[key_added]``: niche of every cell (categorical).
        - ``adata.uns[key_added]``: the parameters and the agreement between the starts.
        - ``adata.obsm[f"{key_added}_rep"]``: the representation of this model.
        """
        nolan = _import_nolan("scviva.tools.nolan")

        if sample_key is None:
            stats = self.summary_stats
            keys = (REGISTRY_KEYS.BATCH_KEY, SCVIVA_REGISTRY_KEYS.SAMPLE_KEY)
            if any(stats.get(f"n_{key}", 1) > 1 for key in keys):
                warnings.warn(
                    "The model was set up with several batches or samples, but `sample_key` is "
                    "not given, so all cells are treated as one slide. Pass `sample_key` if the "
                    "data hold several slides.",
                    UserWarning,
                    stacklevel=settings.warnings_stacklevel,
                )
        adata = self.adata if adata is None else adata
        use_rep = f"{key_added}_rep"
        adata.obsm[use_rep] = self._get_niche_representation(adata)
        return nolan.find_niches(
            adata,
            n_components,
            use_rep=use_rep,
            spatial_key=spatial_key,
            sample_key=sample_key,
            key_added=key_added,
            **kwargs,
        )

    def predict_niches(
        self,
        adata: AnnData,
        nolan_model,
        *,
        key_added: str = "nolan_niche",
        **kwargs,
    ) -> None:
        """Label complete new slides with the niches of a fitted NOLAN model.

        Runs ``scviva.tl.nolan.predict_niches`` on the representation of this model.
        Not available for deconvolution models, whose proportions are only defined for the spots
        they were trained on.

        Parameters
        ----------
        adata
            AnnData with complete slides, for which this model has a representation. For ResolVI,
            map new slides into the model with ``load_query_data`` first, and call this method on
            the resulting model.
        nolan_model
            NOLAN model returned by :meth:`find_niches` of this model, or of the reference model
            that new slides were mapped into.
        key_added
            Key in ``adata.obs`` under which the niches are stored. The representation is stored
            in ``adata.obsm[f"{key_added}_rep"]``.
        **kwargs
            Further arguments of ``scviva.tl.nolan.predict_niches``: ``spatial_key`` and
            ``sample_key``, which default to the keys of the fit, and ``radius``.
        """
        nolan = _import_nolan("scviva.tools.nolan")

        use_rep = f"{key_added}_rep"
        adata.obsm[use_rep] = self._get_niche_representation(adata)
        nolan.predict_niches(adata, nolan_model, use_rep=use_rep, key_added=key_added, **kwargs)

    def plot_niche_composition(
        self, category_key: str, adata: AnnData | None = None, **kwargs
    ) -> Axes:
        """Plot what the niches consist of, or how abundant they are per slide or condition.

        Parameters
        ----------
        category_key
            Key in ``adata.obs`` of the categories, e.g. cell types, slides or conditions.
        adata
            AnnData with niches. If ``None``, uses the model's registered adata.
        **kwargs
            Further arguments of ``scviva.pl.nolan.niche_composition``, e.g.
            ``niche_key``, ``normalize`` or ``kind``.

        Returns
        -------
        The axes.
        """
        nolan = _import_nolan("scviva.plotting.nolan")
        return nolan.niche_composition(
            self.adata if adata is None else adata, category_key, **kwargs
        )

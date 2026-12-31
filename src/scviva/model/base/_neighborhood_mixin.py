from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Literal

from scvi import settings

from scviva.utils import get_spatial_coords, spatial_knn

if TYPE_CHECKING:
    from anndata import AnnData

logger = logging.getLogger(__name__)


class SpatialNeighborhoodMixin:
    """Mixin for spatial neighbor computation.

    Applied to: SCVIVA, ResolVI.

    :meth:`compute_neighbors` stores the result of :func:`~scviva.utils.spatial_knn` in
    ``adata.obsm``, in the form that the model reads. A model declares this form with:

    - ``_neighbor_keys``: keys of the neighbor indices and of the distances to them.
    - ``_squared_neighbor_distances``: whether it expects squared distances.
    """

    _neighbor_keys: tuple[str, str] = ("index_neighbor", "distance_neighbor")
    _squared_neighbor_distances: bool = False

    @classmethod
    def compute_neighbors(
        cls,
        adata: AnnData,
        spatial_key: str = "spatial",
        coord_type: str | None = None,
        n_neighs: int = 6,
        backend: Literal["sklearn", "rapids"] = "sklearn",
        sample_key: str | None = None,
    ) -> None:
        """Compute the nearest spatial neighbors of every cell and store them in ``adata.obsm``.

        Call this on the class, before ``setup_anndata``.

        Parameters
        ----------
        adata
            AnnData object with spatial coordinates in ``adata.obsm[spatial_key]``.
        spatial_key
            Key in ``adata.obsm`` for spatial coordinates.
        coord_type
            Deprecated and ignored: the neighbors are always the nearest cells.
        n_neighs
            Number of nearest neighbors.
        backend
            ``"sklearn"`` (default) searches on the CPU, ``"rapids"`` on the GPU with cuML.
            ``"squidpy"`` is a deprecated alias of ``"sklearn"``.
        sample_key
            Key in ``adata.obs`` of the sample (slide) of every cell. Needed if ``adata`` holds
            several slides: neighbors never cross samples. ``None`` treats all cells as one
            sample.
        """
        if coord_type is not None:
            warnings.warn(
                "`coord_type` is deprecated and ignored: the neighbors are the nearest cells.",
                FutureWarning,
                stacklevel=settings.warnings_stacklevel,
            )
        if backend == "squidpy":
            warnings.warn(
                "`backend='squidpy'` is deprecated; use 'sklearn', which finds the same "
                "nearest neighbors.",
                FutureWarning,
                stacklevel=settings.warnings_stacklevel,
            )
            backend = "sklearn"
        indices, distances = spatial_knn(
            get_spatial_coords(adata, spatial_key),
            n_neighs,
            samples=None if sample_key is None else adata.obs[sample_key],
            squared=cls._squared_neighbor_distances,
            backend=backend,
        )
        index_key, distance_key = cls._neighbor_keys
        adata.obsm[index_key] = indices
        adata.obsm[distance_key] = distances
        logger.info("Computed %d spatial neighbors (%s backend).", n_neighs, backend)

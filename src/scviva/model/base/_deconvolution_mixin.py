from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from anndata import AnnData


class SpatialDeconvolutionMixin:
    """Mixin for spatial deconvolution result formatting and visualization.

    Applied to: DestVI, SpatialStereoscope.

    Requires the model to implement:

    - ``self.cell_type_mapping``: np.ndarray of cell type label strings
    - ``self.get_proportions()``: the proportions of the spots the model was trained on, as a
      DataFrame or array of shape (n_spots, n_cell_types). They are parameters of the model or
      inferred from the training data, so they are not defined for other spots.
    """

    def get_proportions_df(self, adata: AnnData | None = None) -> pd.DataFrame:
        """Return cell type proportions as a tidy DataFrame.

        Parameters
        ----------
        adata
            The spots the model was trained on (default), or a copy of that AnnData with the same
            ``obs_names``. Other data raises an error.

        Returns
        -------
        DataFrame of shape (n_spots, n_cell_types) with cell type names as columns.
        Rows sum to 1.
        """
        if (
            adata is not None
            and adata is not self.adata
            and not adata.obs_names.equals(self.adata.obs_names)
        ):
            raise ValueError(
                f"The proportions of {type(self).__name__} are only available for the spots it "
                "was trained on, but the `obs_names` of `adata` differ from them."
            )
        proportions = self.get_proportions()
        if isinstance(proportions, pd.DataFrame):
            return proportions
        return pd.DataFrame(
            np.asarray(proportions),
            index=self.adata.obs_names,
            columns=list(self.cell_type_mapping),
        )

    def _get_niche_representation(self, adata: AnnData | None = None) -> np.ndarray:
        """Cell type proportions, in which :class:`SpatialNicheMixin` finds niches."""
        if adata is not None and adata is not self.adata:
            raise NotImplementedError(
                f"The proportions of {type(self).__name__} are only available for the AnnData "
                "it was trained on. Train it on all slides, and call `find_niches` on them."
            )
        return self.get_proportions_df().to_numpy()

    def plot_cell_type_map(
        self,
        adata: AnnData | None = None,
        cell_type: str | None = None,
        basis: str = "spatial",
        ax=None,
        **kwargs,
    ):
        """Plot spatial map of a single cell type's proportion.

        Parameters
        ----------
        adata
            AnnData to plot into, with the spots the model was trained on. If None, uses the
            model's registered adata.
        cell_type
            Name of the cell type to visualize. Must be in ``self.cell_type_mapping``.
        basis
            Key in ``adata.obsm`` for spatial coordinates.
        ax
            Matplotlib axes. If None, a new figure is created.
        **kwargs
            Forwarded to :func:`scanpy.pl.embedding`.
        """
        from scviva.plotting import plot_cell_type_map as _plot_cell_type_map

        adata = self.adata if adata is None else adata
        df = self.get_proportions_df(adata)
        return _plot_cell_type_map(adata, df, cell_type=cell_type, basis=basis, ax=ax, **kwargs)

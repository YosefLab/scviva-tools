"""Interface of the predictions about the spatial neighborhood of a cell."""

from __future__ import annotations

from typing import TYPE_CHECKING

from scvi import REGISTRY_KEYS

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


class SpatialPredictiveMixin:
    """Predictions about the neighborhood of a cell, for spatial models with neighbor graphs.

    Applied to: SCVIVA, ResolVI.

    Requires the model to implement:

    - ``get_neighbor_abundance``: the cell-type composition of the neighborhood of each cell. The
      models return different quantities:

      * ResolVI: the abundance *predicted* by the model, from posterior samples.
      * SCVIVA: the *observed* niche composition, computed before training.

    Provides:

    - ``_get_label_names``: the cell-type names of the labels registry. A model that stores the
      composition with its own columns (SCVIVA) should keep those, as their order can differ.

    Notes
    -----
    Importance-weighted expression is not part of this mixin. ResolVI has
    ``get_normalized_expression_importance``, which requires the Pyro guide; PyTorch models use
    ``get_normalized_expression(weights="importance")`` (``RNASeqMixin``).
    """

    def get_neighbor_abundance(self, *args, **kwargs) -> np.ndarray | pd.DataFrame:
        """Cell-type composition of the neighborhood of each cell."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement `get_neighbor_abundance`."
        )

    def _get_label_names(self) -> np.ndarray:
        """Return cell-type label names from the labels registry.

        Single source of truth for cell-type column labels, shared across spatial
        models. Pulls the categorical mapping registered under
        :attr:`~scvi.REGISTRY_KEYS.LABELS_KEY`, so it does not depend on
        ``self._label_mapping`` (which ResolVI only sets in semisupervised mode).

        Returns
        -------
        Array of label names.
        """
        try:
            state_registry = self.adata_manager.get_state_registry(REGISTRY_KEYS.LABELS_KEY)
        except (KeyError, AttributeError) as e:
            raise AttributeError(
                "No labels were registered for this model, so cell-type names are "
                "unavailable. Register a `labels_key` in `setup_anndata`, or request "
                "numpy output (`return_numpy=True`)."
            ) from e
        return state_registry.categorical_mapping

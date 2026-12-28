from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from scvi import REGISTRY_KEYS
from scvi.dataloaders import AnnDataLoader, DataSplitter

from ._constants import AMICI_REGISTRY_KEYS

if TYPE_CHECKING:
    from scvi.data import AnnDataManager


class NeighborAnnDataLoader(AnnDataLoader):
    """Data loader that adds the expression and labels of each cell's neighbors to a minibatch.

    Parameters
    ----------
    adata_manager
        Manager of an AnnData object registered with
        :meth:`~scviva.external.AMICI.setup_anndata`.
    **kwargs
        Keyword arguments of :class:`~scvi.dataloaders.AnnDataLoader`.
    """

    def __init__(self, adata_manager: AnnDataManager, **kwargs):
        if kwargs.get("load_sparse_tensor"):
            raise ValueError("AMICI does not support `load_sparse_tensor=True`.")
        # The neighbor indices must be loaded as integers, not as float32 (the default).
        kwargs["data_and_attributes"] = {
            REGISTRY_KEYS.X_KEY: np.float32,
            REGISTRY_KEYS.LABELS_KEY: np.int64,
            AMICI_REGISTRY_KEYS.NN_IDX_KEY: np.int64,
            AMICI_REGISTRY_KEYS.NN_DIST_KEY: np.float32,
        }
        super().__init__(adata_manager, **kwargs)
        x = adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY)
        self._x = x.tocsr() if getattr(x, "format", None) == "csc" and hasattr(x, "tocsr") else x
        self._labels = np.asarray(
            adata_manager.get_from_registry(REGISTRY_KEYS.LABELS_KEY)
        ).astype(np.int64)

    def __iter__(self):
        """Iterate over minibatches."""
        for tensors in super().__iter__():
            nn_idx = np.asarray(tensors[AMICI_REGISTRY_KEYS.NN_IDX_KEY])
            # Neighborhoods overlap: read each neighbor once, in increasing order.
            cells, inverse = np.unique(nn_idx, return_inverse=True)
            x = self._x[cells]
            x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)
            inverse = torch.as_tensor(inverse.reshape(nn_idx.shape))
            tensors[AMICI_REGISTRY_KEYS.NN_X_KEY] = torch.as_tensor(x)[inverse]
            tensors[AMICI_REGISTRY_KEYS.NN_LABELS_KEY] = torch.as_tensor(
                self._labels[nn_idx].reshape(nn_idx.shape)
            )
            yield tensors


class NeighborDataSplitter(DataSplitter):
    """:class:`~scvi.dataloaders.DataSplitter` that loads the neighbors of each cell."""

    data_loader_cls = NeighborAnnDataLoader

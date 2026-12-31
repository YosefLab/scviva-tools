from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Sequence

_BACKENDS = ("sklearn", "rapids")


def spatial_knn(
    coordinates: np.ndarray,
    n_neighbors: int,
    samples: Sequence | None = None,
    *,
    squared: bool = False,
    backend: Literal["sklearn", "rapids"] = "sklearn",
) -> tuple[np.ndarray, np.ndarray]:
    """Find the nearest spatial neighbors of every cell, within its own sample.

    A cell is never its own neighbor, also if other cells share its coordinates.

    Parameters
    ----------
    coordinates
        Spatial coordinates, shape ``(n_cells, n_dims)``.
    n_neighbors
        Number of neighbors per cell.
    samples
        Sample (slide) of every cell; neighbors never cross samples. ``None`` treats all cells
        as one sample.
    squared
        Return squared Euclidean distances.
    backend
        ``"sklearn"`` searches on the CPU, ``"rapids"`` on the GPU with cuML (in float32).

    Returns
    -------
    Indices of the neighbors (positions in ``coordinates``) and distances to them, both of shape
    ``(n_cells, n_neighbors)`` and sorted by distance.
    """
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}, got '{backend}'.")
    coordinates = np.asarray(coordinates)
    n_cells = len(coordinates)
    if samples is None:
        codes, names = np.zeros(n_cells, dtype=int), [None]
    else:
        codes, names = pd.factorize(pd.Series(samples))
        if len(codes) != n_cells:
            raise ValueError(f"Got {len(codes)} samples for {n_cells} cells.")
        if (codes < 0).any():
            raise ValueError(f"{(codes < 0).sum()} cells have no sample (missing values).")

    indices = np.zeros((n_cells, n_neighbors), dtype=np.int64)
    distances = np.zeros((n_cells, n_neighbors), dtype=np.float64)
    for code, name in enumerate(names):
        cells = np.flatnonzero(codes == code)
        if len(cells) <= n_neighbors:
            where = "" if name is None else f" in sample {name!r}"
            raise ValueError(
                f"Cannot find {n_neighbors} neighbors per cell "
                f"among the {len(cells)} cells{where}."
            )
        # One more than needed, as each cell is its own nearest neighbor.
        dist, idx = _kneighbors(coordinates[cells], n_neighbors + 1, backend)
        # Drop each cell's entry for itself. It is not always in the first column (cells with
        # identical coordinates), and is missing altogether when more than ``n_neighbors`` other
        # cells share the coordinates: drop the last column for those.
        keep = idx != np.arange(len(cells))[:, None]
        keep[keep.all(axis=1), -1] = False
        indices[cells] = cells[idx[keep].reshape(-1, n_neighbors)]
        distances[cells] = dist[keep].reshape(-1, n_neighbors)
    if squared:
        distances = distances**2
    return indices, distances


def _kneighbors(coordinates: np.ndarray, k: int, backend: str) -> tuple[np.ndarray, np.ndarray]:
    """Distances to and indices of the ``k`` nearest points, the query point included."""
    if backend == "sklearn":
        from sklearn.neighbors import NearestNeighbors

        return NearestNeighbors(n_neighbors=k).fit(coordinates).kneighbors(coordinates)
    try:
        import cupy as cp
        from cuml.neighbors import NearestNeighbors
    except ImportError as e:
        raise ImportError(
            "backend='rapids' requires cuml and cupy. "
            "Install with: pip install 'scviva-tools[rapids]'"
        ) from e

    points = cp.asarray(coordinates.astype(np.float32))
    distances, indices = NearestNeighbors(n_neighbors=k).fit(points).kneighbors(points)
    return cp.asnumpy(distances), cp.asnumpy(indices)

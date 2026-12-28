"""NOLAN features: nested-disk means and contrasts (PCA) plus spatial ICA programs.

Ported from NOLAN 0.3.0 (https://github.com/artemy-bakulin/NicheExplorer, commit 01f2b3e).
Copyright (c) 2023, Artemy Bakulin. MIT License, see the LICENSE file in this directory.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import kurtosis, skew
from sklearn.decomposition import PCA, FastICA
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    from collections.abc import Sequence

    Radius = float | Mapping[object, float]
    DiskOperators = list[tuple[np.ndarray, sparse.csr_matrix]]

DEFAULT_MULTIPLES = (10.6, 3.8, 1.3)

_N_MORAN_NEIGHBORS = 10


def check_inputs(
    x: np.ndarray, coordinates: np.ndarray, groups: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate a representation, its coordinates and its slide identifiers."""
    x, xy = np.asarray(x, dtype=float), np.asarray(coordinates, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("`x` must be a finite, two-dimensional array with at least two rows.")
    if xy.ndim != 2 or len(xy) != len(x) or xy.shape[1] not in (2, 3) or not np.isfinite(xy).all():
        raise ValueError("`coordinates` must be a finite (n, 2) or (n, 3) array.")
    groups = np.zeros(len(x), dtype=int) if groups is None else np.asarray(groups)
    if groups.shape != (len(x),):
        raise ValueError("`groups` must have one slide identifier per row.")
    if pd.isna(groups).any():
        raise ValueError("`groups` cannot contain missing identifiers.")
    return x, xy, groups


def median_spacing(coordinates: np.ndarray, groups: np.ndarray | None = None) -> float:
    """Median distance to the nearest other cell, pooled over slides.

    Parameters
    ----------
    coordinates
        Spatial coordinates, shape ``(n_cells, 2)`` or ``(n_cells, 3)``.
    groups
        Slide identifier of every cell. Distances are never measured across slides.
        ``None`` treats all cells as one slide.

    Returns
    -------
    The median nearest-neighbor distance, in coordinate units.
    """
    xy = np.asarray(coordinates, dtype=float)
    groups = np.zeros(len(xy), dtype=int) if groups is None else np.asarray(groups)
    distances = []
    for group in np.unique(groups):
        slide = xy[groups == group]
        if len(slide) < 2:
            raise ValueError(f"Slide {group!r} has a single cell; remove it before fitting.")
        distances.append(cKDTree(slide).query(slide, 2)[0][:, 1])
    return float(np.median(np.concatenate(distances)))


def _disk_operators(xy: np.ndarray, groups: np.ndarray, radius: Radius) -> DiskOperators:
    """Per slide: its row indices and the binary within-``radius`` adjacency (self included)."""
    operators = []
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if isinstance(radius, Mapping):
            if group not in radius:
                raise ValueError(f"`radius` has no entry for slide {group!r}.")
            r = radius[group]
        else:
            r = radius
        if not np.isfinite(r) or r <= 0:
            raise ValueError("Every radius must be finite and positive.")
        pairs = cKDTree(xy[rows]).query_pairs(r, output_type="ndarray")
        i, j = pairs[:, 0], pairs[:, 1]
        adjacency = sparse.coo_matrix(
            (np.ones(2 * len(pairs), np.float32), (np.r_[i, j], np.r_[j, i])),
            shape=(len(rows), len(rows)),
        ).tocsr() + sparse.identity(len(rows), format="csr", dtype=np.float32)
        operators.append((rows, adjacency))
    return operators


def _disk_sum(operators: DiskOperators, values: np.ndarray) -> np.ndarray:
    out = np.empty(values.shape, dtype=float)
    for rows, adjacency in operators:
        out[rows] = adjacency @ values[rows]
    return out


def _disk_mean(operators: DiskOperators, values: np.ndarray) -> np.ndarray:
    return _disk_sum(operators, values) / _disk_sum(operators, np.ones((len(values), 1)))


def _descriptor(m1: np.ndarray, m2: np.ndarray, m3: np.ndarray) -> np.ndarray:
    return np.concatenate([m3, m1 - m2, m2 - m3, m1, m2], axis=1)


def _nearest_neighbors(xy: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Nearest neighbors within each slide; small slides repeat their farthest neighbor."""
    near = np.zeros((len(xy), _N_MORAN_NEIGHBORS), dtype=int)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if len(rows) < 2:
            raise ValueError(f"Slide {group!r} has a single cell; remove it before fitting.")
        k = min(_N_MORAN_NEIGHBORS + 1, len(rows))
        neighbors = cKDTree(xy[rows]).query(xy[rows], k)[1][:, 1:]
        near[rows, : k - 1] = rows[neighbors]
        near[rows, k - 1 :] = rows[neighbors[:, -1:]]
    return near


class RadialFeatures:
    """Nested-disk descriptor (PCA block) plus spatial ICA programs (ICA block).

    The standardized representation is averaged over three nested disks around every cell
    (cell included), giving ``m1`` (inner), ``m2`` (middle) and ``m3`` (outer). The PCA block
    reduces ``[m3, m1 - m2, m2 - m3, m1, m2]``. The ICA block holds the independent components
    of ``m3`` with the highest Moran's I x split-half reliability x log(1 + abs(excess kurtosis)).

    Parameters
    ----------
    radii
        Three radii in coordinate units, outer first, each a number or a mapping from slide
        identifier to radius.
    n_pca
        Dimension of the PCA block, capped at the width of the descriptor
        (5 x input dimensions) and the number of cells.
    n_programs
        Number of ICA programs to keep.
    random_state
        Seed of the PCA of the descriptor.
    """

    def __init__(
        self,
        radii: Sequence[Radius],
        *,
        n_pca: int = 64,
        n_programs: int = 4,
        random_state: int = 731,
    ) -> None:
        self.radii = radii
        self.n_pca = n_pca
        self.n_programs = n_programs
        self.random_state = random_state

    def fit_transform(
        self, x: np.ndarray, coordinates: np.ndarray, groups: np.ndarray | None = None
    ) -> np.ndarray:
        """Fit the projections and return the features, PCA block first."""
        x, xy, groups = check_inputs(x, coordinates, groups)
        n, p = x.shape
        if p < 4 or n <= max(p, 8):
            raise ValueError(
                "NOLAN needs at least 4 input dimensions, and more cells than input dimensions "
                f"(at least 9); got {n} cells and {p} dimensions."
            )
        if len(self.radii) != 3:
            raise ValueError("`radii` must hold three radii, outer first.")
        self.mean_, self.scale_ = x.mean(0), x.std(0)
        if np.any(self.scale_ <= 1e-12):
            raise ValueError("The representation has constant dimensions; remove them.")
        near = _nearest_neighbors(xy, groups)
        z = (x - self.mean_) / self.scale_
        outer, middle, inner = self.radii
        m1 = _disk_mean(_disk_operators(xy, groups, inner), z)
        m2 = _disk_mean(_disk_operators(xy, groups, middle), z)
        outer_operators = _disk_operators(xy, groups, outer)
        m3 = _disk_mean(outer_operators, z)

        descriptor = _descriptor(m1, m2, m3)
        self.descriptor_scaler_ = StandardScaler().fit(descriptor)
        descriptor = self.descriptor_scaler_.transform(descriptor)
        self.pca_ = PCA(min(self.n_pca, *descriptor.shape), random_state=self.random_state)
        pca_block = self.pca_.fit(descriptor).transform(descriptor)

        self.ica_scaler_ = StandardScaler().fit(m3)
        scaled = self.ica_scaler_.transform(m3)
        self.ica_whitening_ = PCA(p, whiten=True, random_state=0).fit(scaled)
        self.ica_ = FastICA(whiten=False, random_state=42, max_iter=3000, tol=2e-4).fit(
            self.ica_whitening_.transform(scaled)
        )
        sources = self._sources(m3)

        # Rank programs: spatial autocorrelation x split-half reliability x tails.
        standardized = (sources - sources.mean(0)) / sources.std(0)
        self.moran_ = (standardized * standardized[near].mean(1)).mean(0)
        half = (np.random.default_rng(5).random(n) < 0.5).astype(float)[:, None]
        first, second = (
            self._sources(
                _disk_sum(outer_operators, z * w) / np.maximum(_disk_sum(outer_operators, w), 1)
            )
            for w in (half, 1 - half)
        )
        self.reliability_ = np.array(
            [np.corrcoef(first[:, j], second[:, j])[0, 1] for j in range(p)]
        )
        self.ranking_ = (
            np.maximum(self.moran_, 0)
            * np.maximum(self.reliability_, 0)
            * np.log1p(np.abs(kurtosis(sources, axis=0)))
        )
        self.selected_programs_ = np.argsort(-self.ranking_)[: min(self.n_programs, p)]

        programs = sources[:, self.selected_programs_]
        self.signs_ = np.where(skew(programs, axis=0) < 0, -1.0, 1.0)
        programs = programs * self.signs_
        self.program_mean_, self.program_scale_ = programs.mean(0), programs.std(0)
        programs = (programs - self.program_mean_) / self.program_scale_

        self.n_features_in_ = p
        self.block_sizes_ = (pca_block.shape[1], programs.shape[1])
        return np.concatenate([pca_block, programs], axis=1)

    def _sources(self, outer_means: np.ndarray) -> np.ndarray:
        return self.ica_.transform(
            self.ica_whitening_.transform(self.ica_scaler_.transform(outer_means))
        )

    def fit(
        self, x: np.ndarray, coordinates: np.ndarray, groups: np.ndarray | None = None
    ) -> RadialFeatures:
        """Fit the projections."""
        self.fit_transform(x, coordinates, groups)
        return self

    def transform(
        self,
        x: np.ndarray,
        coordinates: np.ndarray,
        groups: np.ndarray | None = None,
        *,
        radii: Sequence[Radius] | None = None,
    ) -> np.ndarray:
        """Apply the fitted projections to complete slides, recomputing neighborhoods."""
        if not hasattr(self, "pca_"):
            raise RuntimeError("Fit the features before calling `transform`.")
        x, xy, groups = check_inputs(x, coordinates, groups)
        if x.shape[1] != self.n_features_in_:
            raise ValueError(
                f"The representation has {x.shape[1]} dimensions, but the model was fitted on "
                f"{self.n_features_in_}."
            )
        outer, middle, inner = self.radii if radii is None else radii
        z = (x - self.mean_) / self.scale_
        m1, m2, m3 = (
            _disk_mean(_disk_operators(xy, groups, r), z) for r in (inner, middle, outer)
        )
        pca_block = self.pca_.transform(self.descriptor_scaler_.transform(_descriptor(m1, m2, m3)))
        programs = self._sources(m3)[:, self.selected_programs_] * self.signs_
        programs = (programs - self.program_mean_) / self.program_scale_
        return np.concatenate([pca_block, programs], axis=1)

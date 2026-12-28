"""NOLAN: joint spatial niche segmentation across slides.

Ported from NOLAN 0.3.0 (https://github.com/artemy-bakulin/NicheExplorer, commit 01f2b3e).
Copyright (c) 2023, Artemy Bakulin. MIT License, see the LICENSE file in this directory.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import joblib
from threadpoolctl import threadpool_limits

from scviva.tools.nolan._features import (
    DEFAULT_MULTIPLES,
    RadialFeatures,
    check_inputs,
    median_spacing,
)
from scviva.tools.nolan._mixture import TiedBlockMixture

if TYPE_CHECKING:
    import numpy as np
    import torch


class Nolan:
    """Spatial niches shared by all slides.

    Describes every cell by the average of a shared representation (e.g. an scVI embedding)
    over three nested disks around it, and clusters these descriptions jointly across slides
    with a Gaussian mixture. No neural network is trained. This class works on arrays; see
    :func:`~scviva.tools.nolan.find_niches` for AnnData.

    Parameters
    ----------
    n_components
        Number of niches.
    radius
        ``"auto"`` sets the three radii to ``spacing_multiples`` x the median nearest-neighbor
        distance, pooled over slides. A number is the outer radius in coordinate units, and a
        mapping gives the outer radius of each slide; the other two radii keep the ratios of
        ``spacing_multiples``.
    spacing_multiples
        Outer, middle and inner radius, in cell spacings. Use smaller multiples for spots that
        pool several cells and larger ones for broad anatomy.
    n_pca
        Dimension of the PCA block, capped at 5 x the input dimensions. Use fewer (e.g. 8) for a
        few coarse niches.
    ica_weight
        Weight of the 4 spatial ICA programs relative to the PCA block.
    selection
        ``"medoid"`` keeps the start that agrees best with the others, ``"objective"`` the one
        with the highest likelihood.
    n_starts
        Number of k-means starts.
    max_iter
        Maximum number of EM iterations per start.
    tolerance
        EM stops when the objective changes by less than this.
    device
        Device of the mixture fit. ``"auto"`` selects CUDA if available, else CPU (MPS lacks
        the float64 precision the fit needs).
    threads
        Number of BLAS/OpenMP threads used on the CPU.

    Notes
    -----
    Fits are deterministic: starts are seeded by their index.

    Examples
    --------
    >>> model = Nolan(n_components=10)
    >>> labels = model.fit_predict(adata.obsm["X_scVI"], adata.obsm["spatial"], adata.obs["slide"])
    >>> model.info_["radii"], model.info_["start_agreement"]
    """

    def __init__(
        self,
        n_components: int,
        radius: Literal["auto"] | float | Mapping[object, float] = "auto",
        *,
        spacing_multiples: tuple[float, float, float] = DEFAULT_MULTIPLES,
        n_pca: int = 64,
        ica_weight: float = 0.6,
        selection: Literal["medoid", "objective"] = "medoid",
        n_starts: int = 34,
        max_iter: int = 1500,
        tolerance: float = 1e-6,
        device: torch.device | str = "auto",
        threads: int = 2,
    ) -> None:
        self.n_components = n_components
        self.radius = radius
        self.spacing_multiples = spacing_multiples
        self.n_pca = n_pca
        self.ica_weight = ica_weight
        self.selection = selection
        self.n_starts = n_starts
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.device = device
        self.threads = threads

    def _radii(self, radius: str | float | Mapping, xy: np.ndarray, groups: np.ndarray) -> tuple:
        """Outer, middle and inner radius."""
        multiples = self.spacing_multiples
        if len(multiples) != 3:
            raise ValueError("`spacing_multiples` must hold three values, outer first.")
        if isinstance(radius, str):
            if radius != "auto":
                raise ValueError("`radius` must be 'auto', a positive number or a mapping.")
            spacing = median_spacing(xy, groups)
            if spacing == 0:
                raise ValueError(
                    "Most cells share their coordinates with another cell, so the radii cannot "
                    "be derived from the cell spacing; pass `radius`."
                )
            return tuple(m * spacing for m in multiples)
        ratios = [m / multiples[0] for m in multiples]
        if isinstance(radius, Mapping):
            return tuple({g: r * ratio for g, r in radius.items()} for ratio in ratios)
        return tuple(radius * ratio for ratio in ratios)

    def fit(
        self, x: np.ndarray, coordinates: np.ndarray, groups: np.ndarray | None = None
    ) -> Nolan:
        """Fit the features and the mixture on all slides jointly.

        Parameters
        ----------
        x
            Representation shared by all slides, shape ``(n_cells, n_dims)``. Representations
            fitted separately per slide are not comparable.
        coordinates
            Spatial coordinates, in the same units on every slide.
        groups
            Slide identifier of every cell; neighborhoods never cross slides. ``None`` treats
            all cells as one slide.

        Returns
        -------
        The fitted model.
        """
        x, xy, groups = check_inputs(x, coordinates, groups)
        with threadpool_limits(self.threads):
            radii = self._radii(self.radius, xy, groups)
            features = RadialFeatures(radii, n_pca=self.n_pca)
            values = features.fit_transform(x, xy, groups)
            mixture = TiedBlockMixture(
                self.n_components,
                features.block_sizes_,
                weights=(1.0, self.ica_weight),
                n_starts=self.n_starts,
                max_iter=self.max_iter,
                tolerance=self.tolerance,
                selection=self.selection,
                device=self.device,
            ).fit(values)
        self.features_, self.mixture_ = features, mixture
        self.labels_ = mixture.labels_
        self.info_ = {**mixture.info_, "radii": radii}
        return self

    def fit_predict(
        self, x: np.ndarray, coordinates: np.ndarray, groups: np.ndarray | None = None
    ) -> np.ndarray:
        """Fit the model and return the niche of every cell. See :meth:`fit`."""
        return self.fit(x, coordinates, groups).labels_

    def transform(
        self,
        x: np.ndarray,
        coordinates: np.ndarray,
        groups: np.ndarray | None = None,
        *,
        radius: Literal["auto"] | float | Mapping[object, float] | None = None,
    ) -> np.ndarray:
        """Features of complete slides under the fitted projections.

        Parameters
        ----------
        x
            Representation with the same dimensions as in :meth:`fit`.
        coordinates
            Spatial coordinates of complete slides: a subset of the cells changes the
            neighborhoods.
        groups
            Slide identifier of every cell.
        radius
            Replaces the fitted radii, e.g. if the coordinates are in other units. ``None``
            keeps them; other values are as in the constructor.
        """
        if not hasattr(self, "mixture_"):
            raise RuntimeError("Fit the model before transforming or predicting.")
        x, xy, groups = check_inputs(x, coordinates, groups)
        with threadpool_limits(self.threads):
            radii = None if radius is None else self._radii(radius, xy, groups)
            return self.features_.transform(x, xy, groups, radii=radii)

    def predict(
        self,
        x: np.ndarray,
        coordinates: np.ndarray,
        groups: np.ndarray | None = None,
        *,
        radius: Literal["auto"] | float | Mapping[object, float] | None = None,
    ) -> np.ndarray:
        """Niche of every cell of complete slides. See :meth:`transform` for the arguments."""
        values = self.transform(x, coordinates, groups, radius=radius)
        with threadpool_limits(self.threads):
            return self.mixture_.predict(values)

    def predict_proba(
        self,
        x: np.ndarray,
        coordinates: np.ndarray,
        groups: np.ndarray | None = None,
        *,
        radius: Literal["auto"] | float | Mapping[object, float] | None = None,
    ) -> np.ndarray:
        """Normalized niche assignments, which are not calibrated confidences.

        See :meth:`transform` for the arguments.
        """
        values = self.transform(x, coordinates, groups, radius=radius)
        with threadpool_limits(self.threads):
            return self.mixture_.predict_proba(values)

    def save(self, path: str | Path) -> None:
        """Save the fitted model with joblib."""
        if not hasattr(self, "mixture_"):
            raise RuntimeError("Fit the model before saving it.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> Nolan:
        """Load a model saved with :meth:`save`.

        Only load files you trust: joblib files can execute arbitrary code.
        """
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError(f"{path} does not contain a Nolan model.")
        return model

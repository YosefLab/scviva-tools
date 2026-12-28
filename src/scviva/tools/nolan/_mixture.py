"""NOLAN mixture: Gaussian mixture with one tied covariance per feature block.

Ported from NOLAN 0.3.0 (https://github.com/artemy-bakulin/NicheExplorer, commit 01f2b3e).
Copyright (c) 2023, Artemy Bakulin. MIT License, see the LICENSE file in this directory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from scviva.utils import resolve_device

if TYPE_CHECKING:
    from collections.abc import Sequence

_RIDGE = 1e-3
_MAX_KMEANS_CELLS = 60_000
_MAX_AGREEMENT_CELLS = 40_000


def _resolve_float64_device(device: torch.device | str) -> torch.device:
    """Resolve ``device``; the EM needs float64, which MPS does not have."""
    resolved = resolve_device(device)
    if resolved.type != "mps":
        return resolved
    if device is None or device == "auto":
        return torch.device("cpu")
    raise ValueError("NOLAN needs float64, which MPS does not support; use `device='cpu'`.")


@torch.no_grad()
def _em(
    blocks: list[torch.Tensor],
    weights: Sequence[float],
    init: np.ndarray,
    n_components: int,
    max_iter: int,
    tolerance: float,
) -> tuple[float, np.ndarray, dict, dict]:
    """Run EM from hard assignments. Returns the objective, labels, parameters and a record."""
    n, dtype, device = len(blocks[0]), blocks[0].dtype, blocks[0].device
    second_moments = [x.T @ x for x in blocks]
    init = torch.as_tensor(np.asarray(init, np.int64), device=device)
    resp = torch.nn.functional.one_hot(init, n_components).to(dtype)
    history: list[float] = []
    converged = False
    for iteration in range(max_iter):
        counts = resp.sum(0).clamp_min(1e-8)
        pi = counts / n
        log_prob = torch.log(pi).expand(n, n_components).clone()
        constant = 0.0
        params = []
        for x, second, weight in zip(blocks, second_moments, weights, strict=True):
            means = (resp.T @ x) / counts[:, None]
            cov = second / n - (means.T * pi) @ means
            cov = cov + _RIDGE * torch.eye(x.shape[1], dtype=dtype, device=device)
            chol = torch.linalg.cholesky((cov + cov.T) / 2)
            precision = torch.cholesky_inverse(chol)
            projected = precision @ means.T
            log_prob += weight * (x @ projected - 0.5 * (means * projected.T).sum(1)[None])
            constant += weight * (
                -0.5 * (precision * second).sum() / n - chol.diagonal().log().sum()
            )
            params.append((means, cov))
        norm = torch.logsumexp(log_prob, 1)
        history.append(float(norm.mean() + constant))
        resp = torch.exp(log_prob - norm[:, None])
        if iteration > 5 and abs(history[-1] - history[-2]) < tolerance:
            converged = True
            break
    model = {
        "weights": pi.cpu().numpy(),
        "blocks": [{"means": m.cpu().numpy(), "cov": c.cpu().numpy()} for m, c in params],
    }
    record = {"iterations": len(history), "converged": converged}
    return history[-1], log_prob.argmax(1).cpu().numpy(), model, record


class TiedBlockMixture:
    """Gaussian mixture with one tied covariance and one likelihood weight per feature block.

    Every start is a k-means clustering of the first block (fitted on at most 60,000 cells),
    refined by EM. Starts are seeded by their index, so fits are deterministic.

    Parameters
    ----------
    n_components
        Number of mixture components.
    block_sizes
        Number of columns of each feature block.
    weights
        Weight of the log-likelihood of each block.
    n_starts
        Number of k-means starts.
    max_iter
        Maximum number of EM iterations per start.
    tolerance
        EM stops when the objective changes by less than this.
    selection
        ``"medoid"`` keeps the start with the highest mean pairwise adjusted Rand index to the
        other starts (ties: higher objective); ``"objective"`` keeps the highest objective.
    device
        Device of the EM. ``"auto"`` selects CUDA if available, else CPU.
    """

    def __init__(
        self,
        n_components: int,
        block_sizes: Sequence[int],
        *,
        weights: Sequence[float] = (1.0, 0.6),
        n_starts: int = 34,
        max_iter: int = 1500,
        tolerance: float = 1e-6,
        selection: Literal["medoid", "objective"] = "medoid",
        device: torch.device | str = "auto",
    ) -> None:
        self.n_components = n_components
        self.block_sizes = tuple(block_sizes)
        self.weights = tuple(weights)
        self.n_starts = n_starts
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.selection = selection
        self.device = device

    def _split(self, x: np.ndarray) -> list[np.ndarray]:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != sum(self.block_sizes) or not np.isfinite(x).all():
            raise ValueError("`x` must be finite with `sum(block_sizes)` columns.")
        return np.split(x, np.cumsum(self.block_sizes)[:-1], axis=1)

    def fit(self, x: np.ndarray) -> TiedBlockMixture:
        """Fit all starts and keep one of them."""
        parts = self._split(x)
        k, n = self.n_components, len(x)
        if not isinstance(k, int | np.integer) or not 1 < k <= n:
            raise ValueError(
                "`n_components` must be an integer between 2 and the number of cells."
            )
        if self.selection not in ("medoid", "objective"):
            raise ValueError("`selection` must be 'medoid' or 'objective'.")
        if self.n_starts < 1 or self.max_iter < 1:
            raise ValueError("`n_starts` and `max_iter` must be at least 1.")
        device = _resolve_float64_device(self.device)
        blocks = [torch.as_tensor(part, dtype=torch.float64, device=device) for part in parts]

        fits = []
        for seed in range(self.n_starts):
            subset = np.random.default_rng(seed).choice(
                n, min(n, _MAX_KMEANS_CELLS), replace=False
            )
            kmeans = KMeans(k, n_init=1, random_state=seed).fit(parts[0][subset])
            init = kmeans.predict(parts[0])
            fits.append(_em(blocks, self.weights, init, k, self.max_iter, self.tolerance))

        objectives = np.array([fit[0] for fit in fits])
        subset = np.random.default_rng(3).choice(n, min(n, _MAX_AGREEMENT_CELLS), replace=False)
        agreement = np.eye(len(fits))
        for i in range(len(fits)):
            for j in range(i):
                agreement[i, j] = agreement[j, i] = adjusted_rand_score(
                    fits[i][1][subset], fits[j][1][subset]
                )
        mean_agreement = (agreement.sum(1) - 1) / max(len(fits) - 1, 1)
        medoid = int(np.lexsort((-objectives, -np.round(mean_agreement, 6)))[0])
        best = int(objectives.argmax())
        selected = medoid if self.selection == "medoid" else best

        _, self.labels_, self.model_, _ = fits[selected]
        self.pairwise_ari_ = agreement
        off_diagonal = agreement[np.triu_indices(len(fits), 1)]
        self.info_ = {
            "selected_start": selected,
            "medoid_start": medoid,
            "best_start": best,
            "start_agreement": float(off_diagonal.mean()) if len(fits) > 1 else None,
            "medoid_vs_best_ari": float(agreement[medoid, best]),
            "objectives": objectives.tolist(),
            "records": [fit[3] for fit in fits],
            "occupied_components": len(np.unique(self.labels_)),
        }
        return self

    def _log_prob(self, x: np.ndarray) -> np.ndarray:
        """Component log-probabilities, up to a constant per cell."""
        if not hasattr(self, "model_"):
            raise RuntimeError("Fit the mixture before predicting.")
        parts = self._split(x)
        out = np.tile(np.log(self.model_["weights"]), (len(parts[0]), 1))
        for part, block, weight in zip(parts, self.model_["blocks"], self.weights, strict=True):
            means = block["means"]
            projected = np.linalg.solve((block["cov"] + block["cov"].T) / 2, means.T)
            out += weight * (part @ projected - 0.5 * (means * projected.T).sum(1)[None])
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Most likely component of every row."""
        return self._log_prob(x).argmax(1)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Normalized component assignments (not calibrated confidences)."""
        log_prob = self._log_prob(x)
        prob = np.exp(log_prob - log_prob.max(1, keepdims=True))
        return prob / prob.sum(1, keepdims=True)

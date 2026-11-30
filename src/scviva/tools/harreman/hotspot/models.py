from collections.abc import Callable

import numpy as np
import pandas as pd
import torch

from scviva.utils import stats_dtype


def danb_model_torch(counts: torch.Tensor, umi_counts: torch.Tensor, eps: float = 1e-10):
    """
    Vectorized DANB model computation in PyTorch for a batch of genes.

    Args:
        counts: Tensor of shape [genes, cells], gene expression counts.
        umi_counts: Tensor of shape [cells], total UMI per cell.
        eps: Small constant to avoid division by zero or log(0).

    Returns
    -------
        mu: Mean per gene per cell [genes, cells]
        var: Variance per gene per cell [genes, cells]
        x2: Second moment per gene per cell [genes, cells]
    """
    tj = counts.sum(dim=1, keepdim=True)  # [genes, 1]
    total = umi_counts.sum()  # scalar
    N = counts.shape[1]  # number of cells

    mu = tj * umi_counts / total  # [genes, cells]
    diff = counts - mu  # [genes, cells]

    # Unbiased sample variance (N / (N - 1))
    var_gene = (diff**2).mean(dim=1) * N / (N - 1)  # [genes]

    size = _danb_size(tj, total, umi_counts, var_gene, N, eps)  # [genes, 1]
    var = mu * (1 + mu / size)  # [genes, cells]
    x2 = var + mu**2  # [genes, cells]

    return mu, var, x2


def _danb_size(tj, total, umi_counts, var_gene, N, eps=1e-10):
    """DANB size (inverse overdispersion) per gene, shape [genes, 1]."""
    numerator = ((tj**2) / total).squeeze() * (umi_counts**2).sum() / total  # [genes]
    denominator = (N - 1) * var_gene - tj.squeeze()  # [genes]
    size = numerator / (denominator + eps)  # [genes]

    # Clamp size for numerical stability
    size = torch.where(size < 0, torch.tensor(1e9, device=size.device), size)
    size = torch.clamp(size, min=eps)

    return size.unsqueeze(1)  # [genes, 1] for broadcasting


def bernoulli_model_linear_torch(gene_detects, umi_counts, n_bins=30, eps=1e-10):
    """Fit a linear Bernoulli model to gene detection data.

    Returns mu, var, x2 each of shape [genes, cells].
    """
    b0, b1, log_umi = _bernoulli_linear_coeffs(gene_detects, umi_counts, n_bins=n_bins, eps=eps)
    logit_pred = b0[:, None] + b1[:, None] * log_umi[None, :]  # [genes, cells]
    detect_p = torch.sigmoid(logit_pred)  # [genes, cells]

    mu = detect_p
    var = detect_p * (1 - detect_p)
    x2 = detect_p

    return mu, var, x2


def _bernoulli_linear_coeffs(gene_detects, umi_counts, n_bins=30, eps=1e-10):
    """Per-gene logit-linear coefficients of the Bernoulli detection model.

    Returns ``(b0, b1, log_umi)`` with ``logit(p_gc) = b0[g] + b1[g] * log_umi[c]``; the
    [genes, cells] expansion is left to the caller so it can be done in place.
    """
    device = gene_detects.device
    log_umi = torch.log10(umi_counts.clamp(min=eps))  # [cells]

    # Use pd.qcut to get bin indices and edges
    bin_indices_np, bin_edges_np = pd.qcut(
        log_umi.cpu().numpy(), q=n_bins, labels=False, retbins=True, duplicates="drop"
    )

    dtype = gene_detects.dtype
    bin_edges = torch.tensor(bin_edges_np, device=device, dtype=dtype)
    bin_indices = torch.tensor(bin_indices_np, device=device, dtype=dtype)

    # Compute bin centers from bin_edges
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])  # [n_bins]

    # Compute bin means per gene
    detect_sum = torch.zeros(gene_detects.size(0), len(bin_centers), device=device, dtype=dtype)
    bin_counts = torch.zeros(len(bin_centers), device=device, dtype=dtype)

    for i in range(len(bin_centers)):
        mask = bin_indices == i
        bin_counts[i] = mask.sum()
        if mask.any():
            detect_sum[:, i] = gene_detects[:, mask].sum(dim=1)

    # Laplace smoothing
    bin_detect_rate = (detect_sum + 1) / (bin_counts[None, :] + 2)

    # Fit logit model: y = b0 + b1 * bin_center (per gene)
    logit_y = torch.log(bin_detect_rate / (1 - bin_detect_rate + eps) + eps)  # [genes, bins]
    X = torch.stack([torch.ones_like(bin_centers), bin_centers])  # [2, bins]
    X = X.T  # [bins, 2]

    # Solve (X^T X)^-1 X^T y for each gene
    XT_X = X.T @ X  # [2, 2]
    XT_X_inv = torch.inverse(XT_X)  # [2, 2]
    XT = X.T  # [2, bins]
    b = XT_X_inv @ (XT @ logit_y.T)  # [2, genes]

    b0, b1 = b[0], b[1]  # [genes]
    return b0, b1, log_umi


bernoulli_model_torch = bernoulli_model_linear_torch


def normal_model_torch(counts: torch.Tensor, umi_counts: torch.Tensor, eps: float = 1e-10):
    """
    Vectorized Normal model in PyTorch for a batch of genes.

    Args:
        counts: Tensor of shape [genes, cells], gene expression values.
        umi_counts: Tensor of shape [cells], total UMI per cell.
        eps: Small constant to avoid instability in matrix inversion.

    Returns
    -------
        mu: Tensor of shape [genes, cells], predicted mean per gene per cell.
        var: Tensor of shape [genes, cells], constant variance per gene.
        x2: Tensor of shape [genes, cells], mu^2 + var.
    """
    mu = _normal_mu(counts, umi_counts, eps)  # [genes, cells]
    var = ((counts - mu) ** 2).mean(dim=1, keepdim=True)  # [genes, 1]
    var = var.expand_as(mu)  # [genes, cells]
    x2 = mu**2 + var  # [genes, cells]

    return mu, var, x2


def _normal_mu(counts: torch.Tensor, umi_counts: torch.Tensor, eps: float = 1e-10):
    """Per-gene linear regression on UMI counts; returns the fitted mean [genes, cells]."""
    device = counts.device

    # Design matrix X: [cells, 2]
    ones = torch.ones_like(umi_counts).unsqueeze(1)  # [cells, 1]
    umi = umi_counts.unsqueeze(1)  # [cells, 1]
    X = torch.cat([ones, umi], dim=1)  # [cells, 2]

    XT = X.T  # [2, cells]
    XT_X = XT @ X  # [2, 2]
    try:
        XT_X_inv = torch.inverse(XT_X + eps * torch.eye(2, device=device))  # [2, 2]
    except RuntimeError as e:
        raise ValueError("Design matrix is singular. Consider regularizing or filtering.") from e

    # Center y (counts) to [cells, genes] for regression, then transpose
    Y = counts.T  # [cells, genes]
    B = XT_X_inv @ (XT @ Y)  # [2, genes]

    return (X @ B).T  # [genes, cells]


def none_model_torch(counts: torch.Tensor, umi_counts: torch.Tensor):
    """
    'None' model in PyTorch: returns zero mean and unit variance for all values.

    Args:
        counts: Tensor of shape [genes, cells], ignored here.
        umi_counts: Tensor of shape [cells], ignored here.

    Returns
    -------
        mu: Tensor of zeros [genes, cells]
        var: Tensor of ones [genes, cells]
        x2: Tensor of ones [genes, cells]
    """
    shape = counts.shape
    device = counts.device

    mu = torch.zeros(shape, device=device)
    var = torch.ones(shape, device=device)
    x2 = torch.ones(shape, device=device)

    return mu, var, x2


def apply_model_per_cell_type(
    model_fn: Callable,
    counts: torch.Tensor,
    umi_counts: torch.Tensor,
    cell_types: list | torch.Tensor,
    **kwargs,
):
    """
    Applies a model function to each cell type separately.

    Args:
        model_fn: function of form (counts, umi_counts, **kwargs) -> (mu, var, x2)
        counts: [genes, cells] tensor
        umi_counts: [cells] tensor
        cell_types: list or tensor of cell type labels, length = cells
        kwargs: other model-specific arguments

    Returns
    -------
        mu, var, x2: [genes, cells] tensors, concatenated across all cell types
    """
    device = counts.device
    dtype = stats_dtype(device)

    unique_types = cell_types.unique()
    genes, cells = counts.shape

    mu_all = torch.empty((genes, cells), dtype=dtype, device=device)
    var_all = torch.empty((genes, cells), dtype=dtype, device=device)
    x2_all = torch.empty((genes, cells), dtype=dtype, device=device)

    cell_index = np.arange(cells)

    for ct in unique_types:
        idx_array = cell_index[cell_types.values == ct]
        idx = torch.tensor(idx_array, device=device)

        counts_ct = counts[:, idx]
        umi_ct = umi_counts[idx]

        mu, var, x2 = model_fn(counts_ct, umi_ct, **kwargs)

        mu_all[:, idx] = mu.to(dtype)
        var_all[:, idx] = var.to(dtype)
        x2_all[:, idx] = x2.to(dtype)

    return mu_all, var_all, x2_all

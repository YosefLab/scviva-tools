import time

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

from scviva.tools.harreman.preprocessing.anndata import counts_from_anndata_for_genes
from scviva.tools.harreman.tools.knn import get_non_redundant_weights
from scviva.utils import resolve_device, stats_dtype
from scviva.utils._device import to_torch_sparse

from .local_autocorrelation import (
    DEFAULT_CHUNK_MEMORY_GB,
    _half_sum_sq_times_degree,
    _resolve_gene_chunk_size,
    _spmm,
    standardize_block,
)


def compute_local_correlation(
    adata: AnnData,
    genes: list | None = None,
    permutation_test: bool | None = False,
    M: int | None = 1000,
    seed: int | None = 42,
    check_analytic_null: bool | None = False,
    device: torch.device | str = "auto",
    verbose: bool | None = False,
    gene_chunk_size: int | None = None,
    chunk_memory_gb: float | None = DEFAULT_CHUNK_MEMORY_GB,
):
    """
    Computes pairwise local correlation between selected genes using a spatial weight matrix.

    Parameters
    ----------
    adata : AnnData
        Annotated data object (AnnData). Required keys in `adata.uns`:
        - 'gene_autocorrelation_results' (if `genes` is None)
        - 'layer_key': layer in `adata` to extract counts from
        - 'model': statistical model to use for centering (e.g., 'danb', 'normal')
        - 'umi_counts': per-cell UMI counts
        - optionally 'sample_key': key in `adata.obs` to use for per-sample normalization
    genes : list, optional
        List of genes to include in the correlation analysis. If None, selects genes with
        FDR < 0.05 from `adata.uns['gene_autocorrelation_results']`, ordered by Z-score.
    permutation_test : bool, optional (default: False)
        Whether to compute an empirical p-value and null distribution by permuting the data.
    M : int, optional (default: 1000)
        Number of permutations to perform if `permutation_test` is True.
    seed : int, optional (default: 42)
        Random seed for permutation reproducibility.
    check_analytic_null : bool, optional (default: False)
        Whether to compute an analytic null distribution for the local correlation scores.
    device : torch.device, optional
        PyTorch device to run computations on. Defaults to CUDA if available.
    verbose : bool, optional (default: False)
        Whether to print progress and status messages.
    gene_chunk_size : int, optional (default: None)
        If set, densify and center the genes in chunks straight into the centered matrix and
        accumulate ``Z W Z^T`` and the second moments over gene blocks, so only the centered
        [genes, cells] matrix plus ``gene_chunk_size``-wide [cells, genes] blocks are alive
        (instead of the counts plus two full [cells, genes] products). With
        ``permutation_test=True`` each permutation uses the same gene blocks (plus the
        [genes, genes, M] float16 null array). Results match the unchunked path up to
        floating-point summation order. Takes precedence over ``chunk_memory_gb``.
    chunk_memory_gb : float, optional (default: 4.0)
        Memory budget (GB) for each gene block's working set (about four ``n_cells``-long
        vectors per gene); blocks are sized to fit it. If all genes fit in one block, the
        unchunked single pass is used. ``None`` disables chunking. Ignored when
        ``gene_chunk_size`` is given.

    Returns
    -------
    None
        Results are stored in the following keys in `adata.uns`: `lcs`, `lc_zs`,
        `lc_z_pvals`, and `lc_z_FDR`; with `permutation_test=True` also `lc_perm_pvals` and
        `lc_perm_pvals_sym`, and with `check_analytic_null=True` `analytic_null_lc_zs_perm` and
        `analytic_null_lc_pvals_perm`.
    """
    start = time.time()

    if genes is None:
        gene_autocorrelation_results = adata.uns["gene_autocorrelation_results"]
        genes = (
            gene_autocorrelation_results.loc[gene_autocorrelation_results.Z_FDR < 0.05]
            .sort_values("Z", ascending=False)
            .index
        )

    if verbose:
        print(f"Computing pair-wise local correlation on {len(genes)} features...")

    layer_key = adata.uns["layer_key"]
    model = adata.uns["model"]
    sample_specific = "sample_key" in adata.uns.keys()

    device = resolve_device(device)
    dtype = stats_dtype(device)
    gene_chunk_size = _resolve_gene_chunk_size(
        gene_chunk_size, chunk_memory_gb, adata.n_obs, dtype, n_genes=len(genes)
    )
    num_umi = torch.tensor(adata.uns["umi_counts"], dtype=dtype, device=device)

    if gene_chunk_size is None:
        # Load counts
        counts = counts_from_anndata_for_genes(adata, genes, layer_key, dense=True)

        # Center values
        counts = standardize_block(adata, counts, model, num_umi, sample_specific, dtype, device)
    else:
        # Densify + center chunk by chunk straight into the centered matrix
        sparse_counts = counts_from_anndata_for_genes(adata, genes, layer_key)
        n_genes = sparse_counts.shape[0]
        counts = torch.empty((n_genes, adata.n_obs), dtype=dtype, device=device)
        for a in range(0, n_genes, gene_chunk_size):
            counts[a : a + gene_chunk_size] = standardize_block(
                adata,
                sparse_counts[a : a + gene_chunk_size],
                model,
                num_umi,
                sample_specific,
                dtype,
                device,
            )
        del sparse_counts

    # Compute weights
    weights = get_non_redundant_weights(adata).tocsr()
    D = torch.tensor(
        np.asarray(weights.sum(axis=1)).ravel() + np.asarray(weights.sum(axis=0)).ravel(),
        dtype=dtype,
        device=device,
    )
    weights_t = to_torch_sparse(weights.T, dtype, device)
    weights = to_torch_sparse(weights, dtype, device)

    if gene_chunk_size is None:
        WXt = _spmm(weights, counts.T)  # (cells x genes)
        WtXt = _spmm(weights_t, counts.T)  # (cells x genes)
        lcs = torch.matmul(counts, WXt)

        # Compute second moments of H
        eg2s = (WXt + WtXt).pow(2).sum(dim=0)
        del WXt, WtXt
    else:
        # Accumulate Z W Z^T and the second moments over gene blocks
        n_genes = counts.shape[0]
        lcs = torch.empty((n_genes, n_genes), dtype=dtype, device=device)
        eg2s = torch.empty(n_genes, dtype=dtype, device=device)
        for a in range(0, n_genes, gene_chunk_size):
            b = min(a + gene_chunk_size, n_genes)
            zt = counts[a:b].T
            WXt_b = _spmm(weights, zt)  # (cells x block)
            lcs[:, a:b] = torch.matmul(counts, WXt_b)
            WXt_b += _spmm(weights_t, zt)
            eg2s[a:b] = WXt_b.pow(2).sum(dim=0)
            del WXt_b
    # Z W^T Z^T = (Z W Z^T)^T
    lcs = lcs + lcs.T

    # Results
    results = compute_pairwise_correlation_results(
        counts=counts,
        weights=weights,
        weights_t=weights_t,
        lcs=lcs,
        eg2s=eg2s,
        genes=genes,
        D=D,
        M=M,
        permutation_test=permutation_test,
        seed=seed,
        check_analytic_null=check_analytic_null,
        device=device,
        gene_chunk_size=gene_chunk_size,
    )

    # Save results
    for key, value in results.items():
        adata.uns[key] = value

    if verbose:
        print(
            f"Pair-wise local correlation results are stored in adata.uns with the "
            f"following keys: {list(results.keys())}"
        )

        print(
            "Finished computing pair-wise local correlation in %.3f seconds"
            % (time.time() - start)
        )

    return


def compute_pairwise_correlation_results(
    counts,
    weights,
    weights_t,
    lcs,
    eg2s,
    genes,
    D,
    M,
    permutation_test,
    seed,
    check_analytic_null,
    device,
    gene_chunk_size=None,
):
    """Compute pairwise local correlation results dict with Z-scores, p-values, and FDR.

    ``gene_chunk_size`` (``None`` = one block) sets the gene blocks of the permutation test.
    """
    results = {}

    lc_zs = compute_cor_Z_scores_torch(lcs, eg2s)

    lc_z_pvals = norm.sf(lc_zs.cpu().numpy())
    lc_z_FDR = multipletests(lc_z_pvals.flatten(), method="fdr_bh")[1].reshape(lc_z_pvals.shape)

    gene_index = pd.Index(genes)

    if permutation_test:
        n_genes, n_cells = counts.shape
        perm_array = torch.empty((n_genes, n_genes, M), dtype=torch.float16, device=device)
        if check_analytic_null:
            lc_zs_perm_array = torch.empty_like(perm_array)
            lc_pvals_perm_array = torch.empty_like(perm_array)

        # Same gene blocks as the observed statistic: each permutation gathers one permuted
        # [block, cells] slice and one [cells, block] product at a time
        block = gene_chunk_size or n_genes
        lcs_perm = torch.empty((n_genes, n_genes), dtype=counts.dtype, device=device)
        torch.manual_seed(seed)
        for i in tqdm(range(M), desc="Permutation test"):
            idx = torch.randperm(n_cells, device=device)
            for a in range(0, n_genes, block):
                zt = counts[a : a + block, idx].T  # (cells x block)
                lcs_perm[:, a : a + block] = torch.matmul(counts, _spmm(weights, zt))
                lcs_perm[:, a : a + block] += torch.matmul(counts, _spmm(weights_t, zt))
                del zt

            perm_array[:, :, i] = lcs_perm.half()

            if check_analytic_null:
                lc_zs_perm = compute_cor_Z_scores_torch(lcs_perm, eg2s)
                lc_zs_perm_array[:, :, i] = lc_zs_perm.half()
                lc_pvals_perm_array[:, :, i] = torch.tensor(
                    norm.sf(lc_zs_perm.cpu().numpy()), dtype=torch.float32, device=device
                ).half()

        x = (perm_array > lcs.unsqueeze(-1)).sum(dim=2)
        lc_perm_pvals = (x + 1).float() / (M + 1)

        lc_perm_pvals_ab = torch.tril(lc_perm_pvals, diagonal=-1)
        lc_perm_pvals_ba = torch.tril(lc_perm_pvals.transpose(0, 1), diagonal=-1)
        lc_perm_pvals_sym = torch.where(
            lc_perm_pvals_ab > lc_perm_pvals_ba, lc_perm_pvals_ab, lc_perm_pvals_ba
        )
        i_upper = torch.triu_indices(n_genes, n_genes, offset=1)
        lc_perm_pvals_sym[i_upper[0], i_upper[1]] = lc_perm_pvals_sym[i_upper[1], i_upper[0]]

        results["lc_perm_pvals"] = pd.DataFrame(
            lc_perm_pvals.cpu().numpy(), index=gene_index, columns=gene_index
        )
        results["lc_perm_pvals_sym"] = pd.DataFrame(
            lc_perm_pvals_sym.cpu().numpy(), index=gene_index, columns=gene_index
        )

        if check_analytic_null:
            results["analytic_null_lc_zs_perm"] = lc_zs_perm_array.cpu().numpy()
            results["analytic_null_lc_pvals_perm"] = lc_pvals_perm_array.cpu().numpy()

    gene_maxs = _half_sum_sq_times_degree(counts, D)  # shape (n_genes,)
    lc_maxs = (gene_maxs[:, None] + gene_maxs[None, :]) / 2
    lcs = lcs / lc_maxs

    results["lcs"] = pd.DataFrame(lcs.cpu().numpy(), index=gene_index, columns=gene_index)
    results["lc_zs"] = pd.DataFrame(lc_zs.cpu().numpy(), index=gene_index, columns=gene_index)
    results["lc_z_pvals"] = pd.DataFrame(lc_z_pvals, index=gene_index, columns=gene_index)
    results["lc_z_FDR"] = pd.DataFrame(lc_z_FDR, index=gene_index, columns=gene_index)

    return results


def compute_cor_Z_scores_torch(lc, eg2s):
    """Compute symmetrized pairwise correlation Z-scores using PyTorch tensors."""
    EG = 0.0
    stdG = (eg2s - EG**2) ** 0.5

    Z = (lc - EG) / stdG

    Z_ab = torch.tril(Z, diagonal=-1)
    Z_ba = torch.tril(Z.T, diagonal=-1)

    Z = torch.where(Z_ab.abs() < Z_ba.abs(), Z_ab, Z_ba)
    Z = Z + Z.T

    return Z

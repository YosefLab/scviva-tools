import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from anndata import AnnData
from scipy.stats import norm
from scvi.utils import dependencies
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

from scviva.tools.harreman._data import harreman_data_hash, harreman_data_url
from scviva.tools.harreman.preprocessing.anndata import (
    counts_from_anndata_for_genes,
    library_size_from_obs,
    warn_restricted_num_umi,
    warn_unstandardized_none_model,
)
from scviva.tools.harreman.tools.knn import get_non_redundant_weights
from scviva.utils import resolve_device, stats_dtype

from . import models

METABOLIC_GENES_DIR = "metabolic_genes"

# Expression models accepted by center_counts_torch
MODELS = ("danb", "bernoulli", "normal", "none")

# CPU gene blocks are sized so each (genes x cells) dense block holds ~this many values
_BLOCK_ELEMS = 2**22
# GPU blocks run sequentially and are not block-parallel, so a bigger size is desirable
# TODO: Depend on GPU memory for this number?
_GPU_BLOCK_ELEMS = 2**27


@dependencies("pooch")
def load_metabolic_genes(
    species: Literal["mouse"] | Literal["human"] | None = None,
):
    """
    Load the list of metabolic genes for a given species.

    Parameters
    ----------
    species : {"mouse", "human"}
        Species used to select the metabolic gene list.

    Returns
    -------
    List of metabolic genes.
    """
    import pooch

    fname = f"{species}_metabolic_genes.csv"
    metabolic_genes_path = pooch.retrieve(
        url=harreman_data_url(METABOLIC_GENES_DIR, fname),
        known_hash=harreman_data_hash(METABOLIC_GENES_DIR, fname),
        fname=fname,
        path=pooch.os_cache("scvi_harreman"),
        progressbar=False,
    )

    metabolic_genes = pd.read_csv(metabolic_genes_path, index_col=0)["0"].tolist()

    return metabolic_genes


def compute_local_autocorrelation(
    adata: AnnData,
    layer_key: Literal["use_raw"] | str | None = None,
    database_varm_key: str | None = None,
    model: str | None = None,
    genes: list | None = None,
    use_metabolic_genes: bool = False,
    species: Literal["mouse"] | Literal["human"] | None = "mouse",
    umi_counts_obs_key: str | None = None,
    permutation_test: bool = False,
    M: int | None = 1000,
    seed: int | None = 42,
    check_analytic_null: bool = False,
    device: str | torch.device = "auto",
    accelerator: str | None = None,
    verbose: bool = False,
):
    """
    Compute gene-level spatial autocorrelation using spatial weights and centered expression.

    Parameters
    ----------
    adata : AnnData
        Annotated data object (AnnData). Requires `obsp["weights"]` for the spatial graph.
    layer_key : str or "use_raw", optional
        Key in `adata.layers` to use for expression data. Use "use_raw" to access `adata.raw`.
    database_varm_key : str, optional
        Key in `adata.varm` used for filtering genes that are part of the transporter or
        ligand-receptor database.
    model : {"danb", "bernoulli", "normal", "none"}
        Normalization model to use for centering gene expression. Required: the default
        `None` raises a `ValueError`. `"danb"`, `"normal"` and `"bernoulli"` are count
        models. `"none"` does no centering and is only valid for values already standardized
        per gene (mean 0, variance 1): on counts its Z-scores are not calibrated, and a
        `UserWarning` is emitted.
    genes : list, optional
        List of gene names to include in the analysis. If `None`, all genes are used or
        selected via metabolic/pathway filters.
    use_metabolic_genes : bool, optional (default: False)
        If `True`, restricts analysis to metabolic genes as defined for the selected species.
    species : {"mouse", "human"}, optional (default: "mouse")
        Species used to select the correct metabolic gene list if `use_metabolic_genes=True`.
    umi_counts_obs_key : str, optional
        Key in `adata.obs` with the per-cell library size (total UMI counts) used by the
        `danb`, `normal` and `bernoulli` models. If `None`, the library size is the per-cell
        sum over the analysed genes. When the analysis is restricted by `genes`,
        `use_metabolic_genes` or `database_varm_key`, that sum covers only those genes and
        can differ substantially from the full library size, so a warning is emitted; pass
        e.g. ``"total_counts"`` to use the full library size. A missing key raises a
        `KeyError`.
    permutation_test : bool, optional (default: False)
        Whether to compute an empirical p-value and null distribution by permuting the data.
    M : int, optional (default: 1000)
        Number of permutations to perform if `permutation_test` is True.
    seed : int, optional (default: 42)
        Random seed for permutation reproducibility.
    check_analytic_null : bool, optional (default: False)
        Whether to evaluate Z-scores under an analytic null distribution using permutation
        Z-scores.
    device : str or torch.device, optional (default: "auto")
        Device to use for computation. `"auto"` takes CUDA if available, then MPS, then the
        CPU (:func:`scviva.utils.resolve_device`).
    accelerator : str, optional
        Deprecated and ignored; choose the device with `device`.
    verbose : bool, optional (default: False)
        Whether to print progress and status messages.

    Returns
    -------
    None
        The results are stored in `adata.uns["gene_autocorrelation_results"]` as a DataFrame.
    """
    start = time.time()

    # Validate before anything is written to adata
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}.")
    if umi_counts_obs_key is not None and umi_counts_obs_key not in adata.obs:
        raise KeyError(f"umi_counts_obs_key {umi_counts_obs_key!r} not found in adata.obs.")

    if verbose:
        print("Computing local autocorrelation...")

    if isinstance(device, str) and device != "auto":
        try:
            device = torch.device(device)
        except (RuntimeError, ValueError):
            pass

    if accelerator is not None:
        warnings.warn(
            "`accelerator` is ignored and will be removed; choose the device with `device`.",
            FutureWarning,
            stacklevel=2,
        )
    device = resolve_device(device)

    adata.uns["layer_key"] = layer_key
    adata.uns["model"] = model
    adata.uns["species"] = species

    sample_specific = "sample_key" in adata.uns

    # Gene selection
    all_genes = adata.raw.var.index if layer_key == "use_raw" else adata.var_names
    if use_metabolic_genes and genes is None:
        genes = pd.Index(load_metabolic_genes(species)).intersection(adata.var_names)
    elif database_varm_key is not None and genes is None:
        source = adata.raw if (layer_key == "use_raw") else adata
        metab_matrix = source.varm[database_varm_key]
        genes = metab_matrix.loc[(metab_matrix != 0).any(axis=1)].index
    elif genes is None:
        genes = all_genes
    else:
        genes = pd.Index(genes)
    # Only a strict subset of the genes changes the per-cell sum used as library size
    restricted_genes = len(all_genes.difference(genes)) > 0

    # Load counts
    counts = counts_from_anndata_for_genes(adata, genes, layer_key)

    def _all_zero(m):
        return np.asarray((m != 0).sum(axis=1)).ravel() == 0

    # Gene filtering
    if sample_specific:
        sample_key = adata.uns["sample_key"]
        sample_arr = adata.obs[sample_key].to_numpy()
        mask = np.zeros(counts.shape[0], dtype=bool)
        for sample in np.unique(sample_arr):
            sample_idx = np.where(sample_arr == sample)[0]
            mask |= _all_zero(counts[:, sample_idx])
    else:
        mask = _all_zero(counts)

    counts = counts[~mask]
    genes = genes[~mask]
    warn_unstandardized_none_model(model, counts, "compute_local_autocorrelation")

    # UMI counts. Without umi_counts_obs_key this is the sum over the analysed genes only,
    # which differs from the full library size when the genes are restricted.
    num_umi = (
        np.asarray(counts.sum(axis=0)).ravel()
        if umi_counts_obs_key is None
        else library_size_from_obs(adata, umi_counts_obs_key)
    )
    if restricted_genes and umi_counts_obs_key is None and model != "none":
        warn_restricted_num_umi(
            adata, "compute_local_autocorrelation", f"{len(genes)} analysed genes"
        )
    adata.uns["umi_counts"] = num_umi

    dtype = stats_dtype(device)
    num_umi = torch.tensor(adata.uns["umi_counts"], dtype=dtype, device=device)

    adata.var["local_autocorrelation"] = False
    adata.var.loc[genes, "local_autocorrelation"] = True

    # Compute weights
    weights = get_non_redundant_weights(adata).tocsr()
    Wtot2 = torch.tensor((weights.data**2).sum(), dtype=dtype, device=device)
    D = torch.tensor(
        np.asarray(weights.sum(axis=1)).ravel() + np.asarray(weights.sum(axis=0)).ravel(),
        dtype=dtype,
        device=device,
    )
    weights = _to_torch_csr(weights, dtype, device)

    def _block_auto_correlation(start):
        x = standardize_block(
            adata, counts[start : start + block], model, num_umi, sample_specific, dtype, device
        )
        WXt = _spmm(weights, x.T)
        G = (x.T * WXt).sum(dim=0)
        G_max = _half_sum_sq_times_degree(x, D)
        return (x if permutation_test else None), G, G_max

    n_genes, n_cells = counts.shape
    elems = _BLOCK_ELEMS if device.type == "cpu" else _GPU_BLOCK_ELEMS
    starts = range(0, n_genes, max(1, elems // n_cells))
    block = starts.step
    if device.type == "cpu":
        # One block per thread
        n_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with ThreadPoolExecutor(n_threads) as pool:
                out = list(pool.map(_block_auto_correlation, starts))
        finally:
            torch.set_num_threads(n_threads)
    else:
        out = [_block_auto_correlation(s) for s in starts]

    counts = torch.cat([o[0] for o in out]) if permutation_test else None
    G = torch.cat([o[1] for o in out])
    G_max = torch.cat([o[2] for o in out])

    # Results
    results = compute_gene_autocorrelation_results(
        counts=counts,
        weights=weights,
        G=G,
        G_max=G_max,
        Wtot2=Wtot2,
        genes=genes,
        D=D,
        M=M,
        permutation_test=permutation_test,
        seed=seed,
        check_analytic_null=check_analytic_null,
        device=device,
    )

    # Save results
    if isinstance(results, tuple):
        results_df, zs_perm, pvals_perm = results
        adata.uns["analytic_null_ac_zs_perm"] = zs_perm
        adata.uns["analytic_null_ac_pvals_perm"] = pvals_perm
        if verbose:
            print(
                "Analytic null results are stored in adata.uns with the following keys: "
                "['analytic_null_ac_zs_perm', 'analytic_null_ac_pvals_perm']"
            )
    else:
        results_df = results

    results_df = results_df.sort_values("Z", ascending=False)
    results_df.index.name = "Gene"
    cols = ["C", "Z", "Z_Pval", "Z_FDR"]
    if "Perm_Pval" in results_df.columns:
        cols += ["Perm_Pval", "Perm_FDR"]
    adata.uns["gene_autocorrelation_results"] = results_df[cols]
    if verbose:
        print(
            "Local autocorrelation results are stored in adata.uns['gene_autocorrelation_results']"
        )

        print("Finished computing local autocorrelation in %.3f seconds" % (time.time() - start))

    return


def compute_gene_autocorrelation_results(
    counts,
    weights,
    G,
    G_max,
    Wtot2,
    genes,
    D,
    M,
    permutation_test,
    seed,
    check_analytic_null,
    device,
):
    """Compute autocorrelation results from spatial statistics and optional permutations."""
    # Compute core stats
    stats = compute_autocor_Z_scores_torch(G, G_max, Wtot2)

    # Build DataFrame
    results = pd.DataFrame({k: v.cpu().numpy() for k, v in stats.items()}, index=genes)

    # Z P-values and FDR
    results["Z_Pval"] = norm.sf(results["Z"])
    results["Z_FDR"] = multipletests(results["Z_Pval"], method="fdr_bh")[1]

    # Permutation test
    if permutation_test:
        n_genes, n_cells = counts.shape
        perm_array = torch.zeros((n_genes, M), dtype=torch.float16, device=device)

        if check_analytic_null:
            ac_zs_perm_array = torch.zeros((n_genes, M), dtype=torch.float16, device=device)
            ac_pvals_perm_array = torch.zeros((n_genes, M), dtype=torch.float16, device=device)

        torch.manual_seed(seed)
        for i in tqdm(range(M), desc="Permutation test"):
            idx = torch.randperm(n_cells, device=device)
            X_perm = counts[:, idx]  # (genes x cells)
            WXt_perm = _spmm(weights, X_perm.T)  # (cells x genes)
            G_perm = (X_perm.T * WXt_perm).sum(dim=0)  # (genes,)
            perm_array[:, i] = G_perm.half()

            if check_analytic_null:
                # Compute G_max for permuted data
                G_perm_max = _half_sum_sq_times_degree(X_perm, D)
                stats_perm = compute_autocor_Z_scores_torch(G_perm, G_perm_max, Wtot2)
                ac_zs_perm_array[:, i] = stats_perm["Z"].half()
                ac_pvals_perm_array[:, i] = torch.tensor(
                    norm.sf(stats_perm["Z"].cpu().numpy()), dtype=torch.float32, device=device
                ).half()

        # Compute empirical permutation p-values
        G_expanded = G.unsqueeze(1)  # (genes, 1)
        x = torch.sum(perm_array > G_expanded, dim=1)
        pvals = ((x + 1) / (M + 1)).cpu().numpy()
        results["Perm_Pval"] = pvals
        results["Perm_FDR"] = multipletests(pvals, method="fdr_bh")[1]

        # Save optional nulls
        if check_analytic_null:
            return results, ac_zs_perm_array.cpu().numpy(), ac_pvals_perm_array.cpu().numpy()

    return results


# torch's CPU CSR x dense kernel (MKL) indexes the dense output with 32-bit integers: once the
# output has more than 2**31 - 1 elements it returns zeros for the rows past that point
# (contiguous operand) or crashes with SIGSEGV (transposed operand, e.g. ``counts.T``), e.g.
# 952k cells x 2,256+ genes. Such products are split over output columns, on CPU only: CUDA is
# not affected, so GPU products always run as a single call.
_SPMM_MAX_OUTPUT_ELEMS = 2**31 - 1
# Output elements per piece when a product is split. Only one piece is alive at a time on top of
# the output, so this bounds the extra memory (2**28 float64 values = 2 GiB).
_SPMM_PIECE_ELEMS = 2**28


def _spmm(weights, dense):
    """``torch.sparse.mm(weights, dense)``, split over output columns if too large for CPU."""
    n_rows, n_cols = weights.shape[0], dense.shape[1]
    if dense.device.type != "cpu" or n_rows * n_cols <= _SPMM_MAX_OUTPUT_ELEMS:
        return torch.sparse.mm(weights, dense)
    step = max(1, _SPMM_PIECE_ELEMS // max(n_rows, 1))
    out = torch.empty((n_rows, n_cols), dtype=dense.dtype, device=dense.device)
    for a in range(0, n_cols, step):
        out[:, a : a + step] = torch.sparse.mm(weights, dense[:, a : a + step])
    return out


def _half_sum_sq_times_degree(x, D):
    """``0.5 * torch.sum((x**2) * D[None, :], dim=1)`` in row chunks (no full-size temporaries)."""
    out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
    for a, b in _row_chunks(x.shape[0], x.shape[1]):
        out[a:b] = 0.5 * torch.sum((x[a:b] ** 2) * D[None, :], dim=1)
    return out


# Working set of one gene inside a chunk, in n_cells-long vectors of the stats dtype: the dense
# block, W @ x^T, and one product/centering temporary, plus slack for the float32 densify.
_CHUNK_VECTORS_PER_GENE = 4

# Default per-block budget for gene-chunked pairwise correlation (compute_local_correlation
# only; autocorrelation blocks are sized by _BLOCK_ELEMS). On the 952k-bead Slide-seq colon
# (2,868 genes) the pairwise step went from 109 GB / 158 s to 32 GB / 80 s together with the
# other Hotspot memory changes of 0.1.9; smaller budgets add per-block overhead (0.5-1 GB
# were up to 1.7x slower) and 8 GB was no faster.
DEFAULT_CHUNK_MEMORY_GB = 4.0


def _resolve_gene_chunk_size(gene_chunk_size, chunk_memory_gb, n_cells, dtype, n_genes=None):
    """Gene chunk size from an explicit count or a memory budget (GB); ``None`` = no chunking.

    An explicit ``gene_chunk_size`` takes precedence over ``chunk_memory_gb``. If ``n_genes`` is
    given and the budget covers all of them, return ``None`` so the dense single pass is used.
    """
    if gene_chunk_size is not None:
        if gene_chunk_size < 1:
            raise ValueError("gene_chunk_size must be a positive integer")
        return gene_chunk_size
    if chunk_memory_gb is None:
        return None
    if chunk_memory_gb <= 0:
        raise ValueError("chunk_memory_gb must be positive")
    itemsize = torch.tensor([], dtype=dtype).element_size()
    per_gene = _CHUNK_VECTORS_PER_GENE * max(n_cells, 1) * itemsize
    size = max(1, int(chunk_memory_gb * 2**30 // per_gene))
    if n_genes is not None and size >= n_genes:
        return None
    return size


def _to_torch_csr(W, dtype, device):
    return torch.sparse_csr_tensor(
        torch.tensor(W.indptr, dtype=torch.long, device=device),
        torch.tensor(W.indices, dtype=torch.long, device=device),
        torch.tensor(W.data, dtype=dtype, device=device),
        size=W.shape,
        device=device,
    )


# Temporaries created while centering are bounded to about this many elements per chunk
_CENTER_CHUNK_ELEMS = 2**24


def _row_chunks(n_rows, n_cols):
    step = max(1, _CENTER_CHUNK_ELEMS // max(n_cols, 1))
    return [(s, min(s + step, n_rows)) for s in range(0, n_rows, step)]


def center_counts_torch(counts, num_umi, model, inplace=False):
    """Center and normalize counts using the specified model.

    Computes ``(x - mu) / sqrt(var)`` with the model's ``mu``/``var``, element for element
    the same arithmetic as ``models.<model>_model_torch`` but without materialising the
    model's unused or redundant [genes, cells] intermediates: at most the counts plus one
    [genes, cells] buffer (``mu``, turned into ``std`` in place) are alive at once, and
    other temporaries are bounded by ``_CENTER_CHUNK_ELEMS``.

    Parameters
    ----------
    counts : torch.Tensor of shape [genes, cells]
    num_umi : torch.Tensor of shape [cells]
    model : str
        One of 'bernoulli', 'danb', 'normal', or 'none'.
    inplace : bool, optional (default: False)
        Overwrite ``counts`` with the result instead of working on a copy. Only safe when
        the caller owns ``counts`` and does not need the raw values afterwards.

    Returns
    -------
    torch.Tensor of shape [genes, cells]
        Centered counts.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}.")
    if not inplace:
        counts = counts.clone()
    n_genes, n_cells = counts.shape
    chunks = _row_chunks(n_genes, n_cells)

    if model == "bernoulli":
        # Binarize: same values as (counts > 0).to(dtype)
        counts.gt_(0)
        b0, b1, log_umi = models._bernoulli_linear_coeffs(counts, num_umi)
        # mu = sigmoid(b0 + b1 * log_umi)
        mu = torch.mul(b1[:, None], log_umi[None, :])
        mu.add_(b0[:, None])
        mu.sigmoid_()
        counts.sub_(mu)
        # var = mu * (1 - mu), in place into mu
        for a, b in chunks:
            m = mu[a:b]
            m.mul_(1 - m)
        std = mu
    elif model == "danb":
        tj = counts.sum(dim=1, keepdim=True)  # [genes, 1]
        total = num_umi.sum()
        mu = torch.mul(tj, num_umi)  # [genes, cells]
        mu.div_(total)
        counts.sub_(mu)  # diff
        var_gene = torch.empty(n_genes, dtype=counts.dtype, device=counts.device)
        for a, b in chunks:
            var_gene[a:b] = (counts[a:b] ** 2).mean(dim=1)
        var_gene = var_gene * n_cells / (n_cells - 1)
        size = models._danb_size(tj, total, num_umi, var_gene, n_cells)  # [genes, 1]
        # var = mu * (1 + mu / size), in place into mu
        for a, b in chunks:
            m = mu[a:b]
            m.mul_(1 + m / size[a:b])
        std = mu
    elif model == "normal":
        mu = models._normal_mu(counts, num_umi)  # [genes, cells] (a transposed view)
        counts.sub_(mu)
        del mu
        var_gene = torch.empty((n_genes, 1), dtype=counts.dtype, device=counts.device)
        for a, b in chunks:
            var_gene[a:b] = (counts[a:b] ** 2).mean(dim=1, keepdim=True)
        std = var_gene
    else:  # none: mu = 0, var = 1
        std = None

    if std is not None:
        std.sqrt_()
        std[std == 0] = 1.0
        counts.div_(std)
        del std
    for a, b in chunks:
        c = counts[a:b]
        c[c == 0] = 0  # Optional: to match old behavior (maps -0.0 to 0.0)

    return counts


def compute_autocor_Z_scores_torch(G, G_max, Wtot2):
    """Compute autocorrelation Z-scores from G, G_max, and Wtot2.

    Returns a dict with tensors: G, G_max, EG, stdG, Z, C.
    """
    EG = 0.0
    stdG = (Wtot2 - EG**2) ** 0.5

    Z = (G - EG) / stdG  # (genes,)
    C = (G - EG) / G_max  # (genes,)

    EG_tensor = torch.full_like(G, EG)
    stdG_tensor = torch.full_like(G, stdG)

    return {
        "G": G,
        "G_max": G_max,
        "EG": EG_tensor,
        "stdG": stdG_tensor,
        "Z": Z,
        "C": C,
    }


def standardize_counts(adata, counts, model, num_umi, sample_specific, inplace=False):
    """Center and normalize counts using the specified model, optionally per sample.

    With ``inplace=True`` the input tensor is overwritten (see :func:`center_counts_torch`).
    """
    if sample_specific:
        if not inplace:
            counts = counts.clone()
        sample_key = adata.uns["sample_key"]
        for sample in adata.obs[sample_key].unique():
            subset = np.where(adata.obs[sample_key] == sample)[0]
            counts[:, subset] = center_counts_torch(
                counts[:, subset], num_umi[subset], model, inplace=True
            )
    else:
        counts = center_counts_torch(counts, num_umi, model, inplace=inplace)

    return counts


def standardize_block(adata, x, model, num_umi, sample_specific, dtype, device):
    """Densify a (sparse or dense) [genes, cells] block and center it in place."""
    x = torch.tensor(x.toarray() if sp.issparse(x) else x, dtype=dtype, device=device)
    return standardize_counts(adata, x, model, num_umi, sample_specific, inplace=True)

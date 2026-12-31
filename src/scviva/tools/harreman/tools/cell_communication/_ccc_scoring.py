import time
import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy.stats import norm, pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

from scviva.tools.harreman._constants import HARREMAN_DENOISED_LAYER
from scviva.tools.harreman.preprocessing.anndata import (
    counts_from_anndata_for_genes,
    library_size_from_obs,
    warn_imputed_point_estimates,
    warn_restricted_num_umi,
    warn_unstandardized_none_model,
)
from scviva.tools.harreman.tools.knn import get_non_redundant_weights
from scviva.utils import resolve_device, stats_dtype
from scviva.utils._device import to_torch_sparse

from ._metabolite_scoring import compute_metabolite_cs
from ._stats import (
    FIX_GP_PARAMETRIC_MESSAGE,
    _first_index_by_key,
    _gene_index_lookup,
    _pair_key,
    _pair_key_set,
    _pair_position,
    _to_tuple,
    check_analytic_null_option,
    check_analytic_null_standardization,
    compute_max_cs,
    flatten,
    z_to_pval_fdr,
)


def library_size_tensor(adata, counts, cells, device):
    """Library size (``num_umi``) for the expression models, as a tensor on ``device``.

    ``adata.obs[adata.uns["umi_counts_obs_key"]]`` when that key was set by
    :func:`compute_cell_communication` or :func:`compute_ct_cell_communication`; otherwise
    the per-cell sum of ``counts`` (genes x cells), i.e. over the gene-pair genes only.
    """
    key = adata.uns.get("umi_counts_obs_key")
    if key is None:
        return counts.sum(dim=0)
    return torch.tensor(
        library_size_from_obs(adata, key, cells), dtype=counts.dtype, device=device
    )


def set_ccc_umi_counts_obs_key(
    adata,
    umi_counts_obs_key,
    model,
    test,
    center,
    context,
    layer_key_p_test=None,
    layer_key_np_test=None,
):
    """Store ``umi_counts_obs_key`` in ``adata.uns``; warn if the gene-pair sum is used instead.

    Raises before ``adata`` is modified when the key is missing from ``adata.obs``.
    """
    if umi_counts_obs_key is not None and umi_counts_obs_key not in adata.obs:
        raise KeyError(f"umi_counts_obs_key {umi_counts_obs_key!r} not found in adata.obs.")
    # None is not stored: it cannot be written to h5ad; a stale key from an earlier call must go.
    if umi_counts_obs_key is None:
        adata.uns.pop("umi_counts_obs_key", None)
    else:
        adata.uns["umi_counts_obs_key"] = umi_counts_obs_key
    warn_library_size(
        adata,
        umi_counts_obs_key,
        model,
        test,
        center,
        context,
        layer_key_p_test,
        layer_key_np_test,
        stacklevel=5,
    )


def warn_library_size(
    adata,
    umi_counts_obs_key,
    model,
    test,
    center,
    context,
    layer_key_p_test=None,
    layer_key_np_test=None,
    stacklevel=4,
):
    """Warn about the library size the expression model is given, where the model is used.

    The model standardizes the values of the parametric test (``test`` "parametric" or "both")
    and, with ``center``, those of the non-parametric test. Without ``umi_counts_obs_key`` the
    library size is the sum over the gene-pair genes only. With it, the library size is a raw
    ``adata.obs`` total, which does not match the per-cell fractions of the RESOLVI denoised
    layer.
    """
    if model in (None, "none"):
        return
    model_layers = []
    if test in ("parametric", "both"):
        model_layers.append(layer_key_p_test)
    if center and test in ("non-parametric", "both"):
        model_layers.append(layer_key_np_test)
    if not model_layers and not center:
        return
    if umi_counts_obs_key is None:
        warn_restricted_num_umi(adata, context, "gene-pair genes", stacklevel=stacklevel)
    elif HARREMAN_DENOISED_LAYER in model_layers:
        warnings.warn(
            f"{context}: umi_counts_obs_key={umi_counts_obs_key!r} is used as the library size "
            f"of the {model!r} model on layer {HARREMAN_DENOISED_LAYER!r}, which holds RESOLVI "
            "normalized expression (per-cell fractions), not counts. The raw totals in adata.obs "
            "do not match these values; use a count layer with umi_counts_obs_key, or the "
            "non-parametric test without centering on the denoised layer.",
            UserWarning,
            stacklevel=stacklevel - 1,
        )


def _is_homomeric(g1, g2) -> bool:
    """Whether both sides of a gene pair are the same gene or the same complex.

    Sides are genes (names or indices) or complexes (lists or tuples of them); complexes
    match regardless of order, as both sides then average the same genes.
    """
    if isinstance(g1, (list, tuple)) and isinstance(g2, (list, tuple)):
        return sorted(g1) == sorted(g2)
    if isinstance(g1, (list, tuple)) or isinstance(g2, (list, tuple)):
        return False
    return g1 == g2


def _homomeric_mask(gene_pairs, device) -> torch.Tensor:
    """Boolean tensor marking the homomeric pairs (:func:`_is_homomeric`)."""
    return torch.tensor(
        [_is_homomeric(g1, g2) for g1, g2 in gene_pairs], dtype=torch.bool, device=device
    )


def _csr_weights(weights, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The weights and their transpose as torch sparse tensors of the statistics dtype.

    CSR, or COO on devices without sparse CSR support (MPS).
    """
    dtype = stats_dtype(device)
    return to_torch_sparse(weights, dtype, device), to_torch_sparse(weights.T, dtype, device)


def _spmm(weights, dense):
    """Sparse x dense product (split over columns when too large for the CPU kernel)."""
    from scviva.tools.harreman.hotspot.local_autocorrelation import _spmm as spmm

    return spmm(weights, dense)


def _standardize(adata, counts, model, num_umi, sample_specific):
    """Standardize ``counts`` (rows x cells) with the expression ``model``, in place.

    Every caller passes a tensor it owns and replaces it with the result.
    """
    # Imported here: hotspot imports harreman.tools (knn), so a module-level import is circular.
    from scviva.tools.harreman.hotspot.local_autocorrelation import standardize_counts

    return standardize_counts(adata, counts, model, num_umi, sample_specific, inplace=True)


def _pair_counts(counts, gene_pairs_ind, mean):
    """Values of each side of the gene pairs (pairs x cells), as ``(counts_1, counts_2)``.

    A complex (list or tuple of gene indices) is averaged over its genes with the algebraic or
    geometric ``mean``.
    """

    def side(idx):
        if not isinstance(idx, list | tuple):
            return counts[idx, :]
        if mean == "algebraic":
            return counts[idx, :].mean(dim=0)
        return torch.exp(torch.log(counts[idx, :] + 1e-8).mean(dim=0))

    counts_1 = torch.stack([side(idx1) for idx1, _ in gene_pairs_ind])
    counts_2 = torch.stack([side(idx2) for _, idx2 in gene_pairs_ind])
    return counts_1, counts_2


def _metabolite_gene_pair_table(adata, as_tuples=False):
    """One row per (metabolite, gene pair, gene type) of ``uns["gene_pairs_per_metabolite"]``.

    Ligand-receptor "metabolites" listed in ``uns["LR_database"]`` are relabelled with their
    pathway name. With ``as_tuples``, complexes become tuples (as in ``uns["gene_pairs_sig"]``);
    otherwise they keep the type they have in ``uns["gene_pairs"]``.
    """
    side = _to_tuple if as_tuples else (lambda x: x)
    table = pd.DataFrame.from_dict(adata.uns["gene_pairs_per_metabolite"], orient="index")
    table = table.reset_index().rename(columns={"index": "metabolite"})
    for column in ["gene_pair", "gene_type"]:
        table[column] = table[column].apply(lambda arr: [(side(p[0]), side(p[1])) for p in arr])
    table = pd.concat(
        [
            table["metabolite"],
            table.explode("gene_pair")["gene_pair"],
            table.explode("gene_type")["gene_type"],
        ],
        axis=1,
    ).reset_index(drop=True)

    if "LR_database" in adata.uns:
        df_merged = pd.merge(
            table,
            adata.uns["LR_database"],
            left_on="metabolite",
            right_on="interaction_name",
            how="left",
        )
        LR_df = df_merged.dropna(subset=["pathway_name"])
        # .loc, not chained `df["metabolite"][mask] = ...`, which is a silent no-op under
        # pandas 3 copy-on-write. Right-hand side aligns on the shared RangeIndex.
        lr_mask = table["metabolite"].isin(LR_df["metabolite"])
        table.loc[lr_mask, "metabolite"] = LR_df["pathway_name"]
    return table


def _gene_pair_dict(table, gene_pairs):
    """Map each metabolite to the positions in ``gene_pairs`` of its gene pairs in ``table``."""
    gene_pair_position = _first_index_by_key(gene_pairs)
    gene_pair_dict = {}
    for metabolite, group in table.groupby("metabolite"):
        idxs = (
            group["gene_pair"]
            .apply(lambda gp: _pair_position(gene_pair_position, gp))
            .dropna()
            .tolist()
        )
        idxs = [int(ind) for ind in idxs if ind is not None]
        if idxs:
            gene_pair_dict[metabolite] = idxs
    return gene_pair_dict


def compute_cell_communication(
    adata: AnnData,
    layer_key_p_test: Literal["use_raw"] | str | None = None,
    layer_key_np_test: Literal["use_raw"] | str | None = None,
    model: str = None,
    center_counts_for_np_test: bool | None = False,
    subset_gene_pairs: list | None = None,
    M: int | None = 1000,
    seed: int | None = 42,
    test: Literal["parametric"] | Literal["non-parametric"] | Literal["both"] | None = "both",
    mean: Literal["algebraic"] | Literal["geometric"] | None = "algebraic",
    check_analytic_null: bool | None = False,
    device: torch.device | str = "auto",
    verbose: bool | None = False,
    umi_counts_obs_key: str | None = None,
    store_permutations: bool = False,
) -> None:
    """Compute spatially informed cell-type-agnostic CCC scores.

    Scores and significance are computed across all gene pairs using both parametric and
    non-parametric statistical tests.

    Parameters
    ----------
    adata : AnnData
        Annotated data object. Required fields include:
            - `uns["gene_pairs"]`: list of gene pairs to evaluate.
            - `uns["gene_pairs_per_metabolite"]`: dictionary mapping metabolites to gene pairs.
            - `obsp["weights"]`: sparse matrix encoding spatial cell-cell proximity.
            - (Optional) `uns["LR_database"]`: interaction metadata for pathway annotation.
            - (Optional) `uns["sample_key"]`: if modeling includes sample-specific factors.
    layer_key_p_test : str or "use_raw", optional
        Data layer to use for the parametric test. If `"use_raw"`, uses `adata.raw`.
    layer_key_np_test : str or "use_raw", optional
        Data layer to use for the non-parametric test. If `"use_raw"`, uses `adata.raw`.
    model : str, optional
        Normalization model to use for centering gene expression. Options include "none",
        "normal", "bernoulli", or "danb".
    center_counts_for_np_test : bool, optional (default: False)
        Whether to center expression counts using the specified model before non-parametric
        testing.
    subset_gene_pairs : list, optional
        If provided, restricts the analysis to this subset of gene pairs.
    M : int, optional (default: 1000)
        Number of permutations of the non-parametric test.
    seed : int, optional (default: 42)
        Random seed for permutation reproducibility.
    test : {'parametric', 'non-parametric', 'both'}, optional (default: 'both')
        Specifies which statistical test(s) to run.
    mean : {'algebraic', 'geometric'}, optional (default: 'algebraic')
        Averaging method for multi-gene interactions.
    check_analytic_null : bool, optional (default: False)
        Whether to evaluate the permutation scores with the parametric (analytic) moments, to
        check the analytic null (stored in ``uns["ccc_results"]["np"]["analytic_null"]``).
        Requires ``test="both"``, ``center_counts_for_np_test=True`` and
        ``layer_key_np_test == layer_key_p_test``, so that both tests use the same
        standardized values; a `ValueError` is raised otherwise (``test="parametric"`` only
        warns, as no permutations are run).
    device : torch.device, optional
        PyTorch device to run computations on. Defaults to CUDA if available.
    verbose : bool, optional (default: False)
        Whether to print progress and status messages.
    umi_counts_obs_key : str, optional
        Key in `adata.obs` with the per-cell library size used by the `danb`, `normal` and
        `bernoulli` models (e.g. ``"total_counts"``). If `None` (default), the library size
        is the per-cell sum over the gene-pair genes only. That sum depends on which other
        interactions are in the database and can track the tested genes themselves, so a
        warning is emitted when it enters the parametric test or the centering of the
        non-parametric test. The default permutation test (no centering) does not use it.
        The key is stored in ``uns`` and also used by :func:`compute_interacting_cell_scores`.
        A warning is emitted when it is used with the RESOLVI denoised layer, whose per-cell
        fractions do not match raw totals.
    store_permutations : bool, optional (default: False)
        Keep the score of every permutation of the non-parametric test, in
        ``uns["ccc_results"]["np"][level]["perm_cs_a"]`` and ``["perm_cs_b"]`` (shape
        ``(n_tests, M)``; ``a`` permutes the second gene of each pair, ``b`` the first). Used to
        combine posterior draws
        (:func:`~scviva.tools.harreman.tools.compute_cell_communication_posterior`).

    Returns
    -------
    None
        Results are stored in the following `adata.uns` fields:

        - `uns["ccc_results"]["p"]`: Parametric test results (scores, Z, p-values, FDR).
        - `uns["ccc_results"]["np"]`: Non-parametric results (scores, p-values, FDR).
        - `uns["lc_zs"]`: Symmetric matrix of ligand-receptor Z-scores across genes.
        - `uns["gene_pair_dict"]`: Dictionary mapping metabolites to gene pair indices.
        - `uns["D"]`: Vector of total node degrees per cell (spatial connectivity).
        - `uns["genes"]`: Ordered list of involved genes.
        - `uns["gene_pairs_ind"]`: Index-referenced version of `uns["gene_pairs"]`.
    """
    start = time.time()
    device = resolve_device(device)
    if verbose:
        print("Starting cell-cell communication analysis...")

    if test not in ["both", "parametric", "non-parametric"]:
        raise ValueError(
            'The "test" variable should be one of ["both", "parametric", "non-parametric"].'
        )

    if mean not in ["algebraic", "geometric"]:
        raise ValueError('The "mean" variable should be one of ["algebraic", "geometric"].')

    check_analytic_null_option(
        check_analytic_null,
        test,
        center_counts_for_np_test=center_counts_for_np_test,
        layer_key_p_test=layer_key_p_test,
        layer_key_np_test=layer_key_np_test,
    )

    # Validates umi_counts_obs_key before anything is written to adata.uns.
    set_ccc_umi_counts_obs_key(
        adata,
        umi_counts_obs_key,
        model,
        test,
        center_counts_for_np_test,
        "compute_cell_communication",
        layer_key_p_test,
        layer_key_np_test,
    )
    warn_imputed_point_estimates(
        adata, test, layer_key_p_test, layer_key_np_test, "compute_cell_communication"
    )
    adata.uns["ccc_results"] = {}
    adata.uns["layer_key_p_test"] = layer_key_p_test
    adata.uns["layer_key_np_test"] = layer_key_np_test
    adata.uns["model"] = model
    adata.uns["center_counts_for_np_test"] = center_counts_for_np_test
    adata.uns["mean"] = mean

    run_cell_communication_analysis(
        adata,
        layer_key_p_test,
        layer_key_np_test,
        model,
        center_counts_for_np_test,
        subset_gene_pairs,
        M,
        seed,
        test,
        mean,
        check_analytic_null,
        device,
        verbose,
        store_permutations=store_permutations,
    )

    if verbose:
        print("Obtaining communication results...")
    get_cell_communication_results(
        adata,
        adata.uns["genes"],
        layer_key_p_test,
        layer_key_np_test,
        model,
        adata.uns["D"],
        test,
        device,
        gene_pairs=subset_gene_pairs,
    )

    if verbose:
        print(
            "Finished computing cell-cell communication analysis in %.3f seconds"
            % (time.time() - start)
        )

    return


def run_cell_communication_analysis(
    adata: AnnData,
    layer_key_p_test: Literal["use_raw"] | str | None,
    layer_key_np_test: Literal["use_raw"] | str | None,
    model: str | None,
    center_counts_for_np_test: bool | None,
    subset_gene_pairs: list | None,
    M: int | None,
    seed: int | None,
    test: Literal["parametric"] | Literal["non-parametric"] | Literal["both"] | None,
    mean: Literal["algebraic"] | Literal["geometric"] | None,
    check_analytic_null: bool | None,
    device: torch.device | str,
    verbose: bool | None,
    store_permutations: bool = False,
) -> None:
    """Run the cell-type-agnostic CCC score and significance workflow."""
    # `obs_names` never differs between `adata` and `adata.raw`, and `Raw` has
    # no `.obs`/`.obs_names.values` to read regardless.
    cells = adata.obs_names.values.astype(str)

    sample_specific = "sample_key" in adata.uns

    gene_pairs = adata.uns["gene_pairs"] if subset_gene_pairs is None else subset_gene_pairs
    genes = list(np.unique(list(flatten(adata.uns["gene_pairs"]))))
    adata.uns["genes"] = genes
    adata.uns["cells"] = cells

    # Map gene_pairs to index
    index_of = _gene_index_lookup(genes)
    gene_pairs_ind = []
    for pair in gene_pairs:
        idx1 = [index_of(g) for g in pair[0]] if isinstance(pair[0], list) else index_of(pair[0])
        idx2 = [index_of(g) for g in pair[1]] if isinstance(pair[1], list) else index_of(pair[1])
        gene_pairs_ind.append((idx1, idx2))
    adata.uns["gene_pairs_ind"] = gene_pairs_ind

    # Compute weights
    # CSR, with the transpose built once: the CPU products are several times faster than COO.
    weights, weights_t = _csr_weights(get_non_redundant_weights(adata), device)

    # Compute node degree
    # row sums + column sums
    ones = torch.ones((weights.shape[0], 1), dtype=weights.dtype, device=device)
    D = (_spmm(weights, ones) + _spmm(weights_t, ones))[:, 0]

    adata.uns["D"] = D.cpu().numpy()

    metabolite_gene_pair_df = _metabolite_gene_pair_table(adata)
    gene_pair_dict = _gene_pair_dict(metabolite_gene_pair_df, gene_pairs)

    adata.uns["gene_pair_dict"] = gene_pair_dict

    if test in ["parametric", "both"]:
        if verbose:
            print("Running the parametric test...")

        adata.uns["ccc_results"]["p"] = {"gp": {}, "m": {}}

        Wtot2 = (weights.values() ** 2).sum()

        # Load counts
        counts = counts_from_anndata_for_genes(
            adata, genes, layer_key_p_test, dense=True, cells=cells
        )
        counts = torch.tensor(counts, dtype=stats_dtype(device), device=device)
        num_umi = library_size_tensor(adata, counts, cells, device)
        warn_unstandardized_none_model(model, counts, "compute_cell_communication")

        counts_1, counts_2 = _pair_counts(counts, gene_pairs_ind, mean)

        # Standardize counts
        counts_1 = _standardize(adata, counts_1, model, num_umi, sample_specific)
        counts_2 = _standardize(adata, counts_2, model, num_umi, sample_specific)

        # Compute CCC scores
        WX2t = _spmm(weights, counts_2.T)
        WtX2t = _spmm(weights_t, counts_2.T)
        cs_gp = (counts_1.T * WX2t).sum(0) + (counts_1.T * WtX2t).sum(0)
        same_gene_mask = _homomeric_mask(gene_pairs, device)
        cs_gp[same_gene_mask] = cs_gp[same_gene_mask] / 2
        adata.uns["ccc_results"]["p"]["gp"]["cs"] = cs_gp.detach().cpu().numpy()

        # Compute metabolite-level scores
        cs_m = compute_metabolite_cs(cs_gp, gene_pair_dict, interacting_cell_scores=False)
        adata.uns["ccc_results"]["p"]["m"]["cs"] = cs_m.detach().cpu().numpy()

        # Compute second moments
        WX1t = _spmm(weights, counts_1.T)
        WtX1t = _spmm(weights_t, counts_1.T)
        eg2_a = (WX1t + WtX1t).pow(2).sum(dim=0)
        eg2_b = (WX2t + WtX2t).pow(2).sum(dim=0)
        eg2s_gp = (eg2_a, eg2_b)

        # Z-score computation
        Z_gp, Z_m = compute_p_results(cs_gp, cs_m, gene_pairs_ind, Wtot2, eg2s_gp, gene_pair_dict)
        # Convert tensors to numpy for statsmodels and pandas
        Z_gp_np = Z_gp.detach().cpu().numpy()
        Z_m_np = Z_m.detach().cpu().numpy()
        # Compute p-values and FDRs
        Z_pvals_gp, FDR_gp = z_to_pval_fdr(Z_gp_np)
        Z_pvals_m, FDR_m = z_to_pval_fdr(Z_m_np)

        # Store in AnnData
        adata.uns["ccc_results"]["p"]["gp"]["Z"] = Z_gp_np
        adata.uns["ccc_results"]["p"]["gp"]["Z_pval"] = Z_pvals_gp
        adata.uns["ccc_results"]["p"]["gp"]["Z_FDR"] = FDR_gp
        adata.uns["ccc_results"]["p"]["m"]["Z"] = Z_m_np
        adata.uns["ccc_results"]["p"]["m"]["Z_pval"] = Z_pvals_m
        adata.uns["ccc_results"]["p"]["m"]["Z_FDR"] = FDR_m

        # Symmetric LC Z-score matrix
        genes_ = [
            tuple(i) if isinstance(i, list) else i
            for i in pd.Series([g for pair in gene_pairs for g in pair]).drop_duplicates()
        ]
        gene_pairs_ = [
            (tuple(a) if isinstance(a, list) else a, tuple(b) if isinstance(b, list) else b)
            for a, b in gene_pairs
        ]
        lc_zs = pd.DataFrame(np.zeros((len(genes_), len(genes_))), index=genes_, columns=genes_)
        gene_index_of = _gene_index_lookup(genes_)
        for i, (g1, g2) in enumerate(gene_pairs_):
            lc_zs.iloc[gene_index_of(g1), gene_index_of(g2)] = Z_gp_np[i]
        # Force diagonal to 0 and symmetrize
        lc_zs_arr = lc_zs.to_numpy(copy=True)
        np.fill_diagonal(lc_zs_arr, 0)
        lc_zs.loc[:, :] = lc_zs_arr
        adata.uns["lc_zs"] = (lc_zs + lc_zs.T) / 2

        if verbose:
            print("Parametric test finished.")

    if test in ["non-parametric", "both"]:
        if verbose:
            print("Running the non-parametric test...")

        adata.uns["ccc_results"]["np"] = {"gp": {}, "m": {}}

        # Load counts
        counts = counts_from_anndata_for_genes(
            adata, genes, layer_key_np_test, dense=True, cells=cells
        )
        counts = torch.tensor(counts, dtype=stats_dtype(device), device=device)

        counts_1, counts_2 = _pair_counts(counts, gene_pairs_ind, mean)

        if center_counts_for_np_test:
            num_umi = library_size_tensor(adata, counts, cells, device)
            counts_1 = _standardize(adata, counts_1, model, num_umi, sample_specific)
            counts_2 = _standardize(adata, counts_2, model, num_umi, sample_specific)

        n_cells = counts_1.shape[1]
        same_gene_mask = _homomeric_mask(gene_pairs, device)

        # W @ counts_2 of the observed data: the observed scores, and the permutations of
        # counts_1 (which leave it unchanged).
        c1_t = counts_1.T.contiguous()
        c2_t = counts_2.T.contiguous()
        WX2t_obs = _spmm(weights, c2_t)
        WtX2t_obs = _spmm(weights_t, c2_t)

        # The centered parametric scores are the observed non-parametric scores only when
        # both tests read the same layer; otherwise score the non-parametric layer.
        if center_counts_for_np_test and test == "both" and layer_key_np_test == layer_key_p_test:
            adata.uns["ccc_results"]["np"]["gp"]["cs"] = np.array(
                adata.uns["ccc_results"]["p"]["gp"]["cs"]
            )
            adata.uns["ccc_results"]["np"]["m"]["cs"] = np.array(
                adata.uns["ccc_results"]["p"]["m"]["cs"]
            )
        else:
            cs_gp = (c1_t * WX2t_obs).sum(0) + (c1_t * WtX2t_obs).sum(0)
            cs_gp[same_gene_mask] = cs_gp[same_gene_mask] / 2
            adata.uns["ccc_results"]["np"]["gp"]["cs"] = cs_gp.detach().cpu().numpy()
            cs_m = compute_metabolite_cs(cs_gp, gene_pair_dict, interacting_cell_scores=False)
            adata.uns["ccc_results"]["np"]["m"]["cs"] = cs_m.detach().cpu().numpy()

        # Only the exceedance counts are kept, not the per-permutation scores (unless
        # ``store_permutations``).
        if store_permutations:
            perm = {
                (lvl, side): torch.zeros((n, M), dtype=stats_dtype(device), device=device)
                for lvl, n in (("gp", cs_gp.shape[0]), ("m", cs_m.shape[0]))
                for side in ("a", "b")
            }
        x_gp_a = torch.zeros(cs_gp.shape, dtype=torch.long, device=device)
        x_gp_b = torch.zeros_like(x_gp_a)
        x_m_a = torch.zeros(cs_m.shape, dtype=torch.long, device=device)
        x_m_b = torch.zeros_like(x_m_a)

        if check_analytic_null:
            gp_zs_perm_array = torch.zeros(
                (counts_1.shape[0], M), dtype=stats_dtype(device), device=device
            )
            gp_pvals_perm_array = torch.zeros_like(gp_zs_perm_array)
            m_zs_perm_array = torch.zeros(
                (len(gene_pair_dict), M), dtype=stats_dtype(device), device=device
            )
            m_pvals_perm_array = torch.zeros_like(m_zs_perm_array)

        torch.manual_seed(seed)
        for i in tqdm(range(M), desc="Permutation test"):
            idx = torch.randperm(n_cells, device=device)
            c1_perm_t = c1_t[idx]
            c2_perm_t = c2_t[idx]

            # (a) counts_2 permuted; homomeric pairs permute both sides together.
            c1_a_t = torch.where(same_gene_mask, c1_perm_t, c1_t)
            WX2t_a = _spmm(weights, c2_perm_t)
            WtX2t_a = _spmm(weights_t, c2_perm_t)
            cs_a = (c1_a_t * WX2t_a).sum(0) + (c1_a_t * WtX2t_a).sum(0)
            cs_a[same_gene_mask] = cs_a[same_gene_mask] / 2
            cs_m_a = compute_metabolite_cs(cs_a, gene_pair_dict, interacting_cell_scores=False)

            # (b) counts_1 permuted; for homomeric pairs this is the same draw as (a).
            cs_b = (c1_perm_t * WX2t_obs).sum(0) + (c1_perm_t * WtX2t_obs).sum(0)
            cs_b[same_gene_mask] = cs_a[same_gene_mask]
            cs_m_b = compute_metabolite_cs(cs_b, gene_pair_dict, interacting_cell_scores=False)

            if store_permutations:
                perm["gp", "a"][:, i] = cs_a
                perm["gp", "b"][:, i] = cs_b
                perm["m", "a"][:, i] = cs_m_a
                perm["m", "b"][:, i] = cs_m_b

            x_gp_a += cs_a > cs_gp
            x_gp_b += cs_b > cs_gp
            x_m_a += cs_m_a > cs_m
            x_m_b += cs_m_b > cs_m

            if check_analytic_null:
                Z_gp_perm, Z_m_perm = compute_p_results(
                    (cs_a, cs_b), (cs_m_a, cs_m_b), gene_pairs_ind, Wtot2, eg2s_gp, gene_pair_dict
                )
                gp_zs_perm_array[:, i] = Z_gp_perm
                gp_pvals_perm_array[:, i] = torch.tensor(
                    norm.sf(Z_gp_perm.cpu().numpy()), dtype=stats_dtype(device), device=device
                )
                m_zs_perm_array[:, i] = Z_m_perm
                m_pvals_perm_array[:, i] = torch.tensor(
                    norm.sf(Z_m_perm.cpu().numpy()), dtype=stats_dtype(device), device=device
                )

        pvals_gp_a = (x_gp_a + 1).float() / (M + 1)
        pvals_gp_b = (x_gp_b + 1).float() / (M + 1)
        pvals_m_a = (x_m_a + 1).float() / (M + 1)
        pvals_m_b = (x_m_b + 1).float() / (M + 1)

        pvals_gp = torch.where(pvals_gp_a > pvals_gp_b, pvals_gp_a, pvals_gp_b)
        pvals_m = torch.where(pvals_m_a > pvals_m_b, pvals_m_a, pvals_m_b)

        adata.uns["ccc_results"]["np"]["gp"]["pval"] = pvals_gp.cpu().numpy()
        adata.uns["ccc_results"]["np"]["gp"]["FDR"] = multipletests(
            pvals_gp.cpu().numpy(), method="fdr_bh"
        )[1]
        adata.uns["ccc_results"]["np"]["m"]["pval"] = pvals_m.cpu().numpy()
        adata.uns["ccc_results"]["np"]["m"]["FDR"] = multipletests(
            pvals_m.cpu().numpy(), method="fdr_bh"
        )[1]
        if store_permutations:
            for (lvl, side), arr in perm.items():
                adata.uns["ccc_results"]["np"][lvl][f"perm_cs_{side}"] = arr.cpu().numpy()

        if check_analytic_null:
            adata.uns["ccc_results"]["np"]["analytic_null"] = {
                "gp_zs_perm": gp_zs_perm_array.detach().cpu().numpy(),
                "gp_pvals_perm": gp_pvals_perm_array.detach().cpu().numpy(),
                "m_zs_perm": m_zs_perm_array.detach().cpu().numpy(),
                "m_pvals_perm": m_pvals_perm_array.detach().cpu().numpy(),
            }

        if verbose:
            print("Non-parametric test finished.")

    return


def select_significant_interactions(
    adata: AnnData,
    ct_aware: bool | None = False,
    test: Literal["parametric"] | Literal["non-parametric"] | None = "parametric",
    use_FDR: bool | None = True,
    threshold: float | None = 0.05,
) -> None:
    """Select significant gene pairs or metabolite-mediated interactions.

    Selection is based on FDR/p-value thresholds and optional cell-type-aware tests.

    Parameters
    ----------
    adata : AnnData
        AnnData object containing:

        - ``uns['ccc_results']`` or ``uns['ct_ccc_results']``, each of which includes:

            * ``cell_com_df_gp``: DataFrame with statistics for gene pairs
            * ``cell_com_df_m``:  DataFrame with statistics for metabolites
    ct_aware : bool, default False
        If True, use cell-type–aware CCC results (``uns['ct_ccc_results']``).
        If False, use cell-type-agnostic CCC results (``uns['ccc_results']``).
    test : {"parametric", "non-parametric"}, default "parametric"
        Determines which statistical columns to use:
        - Parametric: ``Z_FDR`` / ``Z_pval``, ``C_p``
        - Non-parametric: ``FDR_np`` / ``pval_np``, ``C_np``
        For sparse genes or small regions (few neighbouring cells between two cell types), prefer
        "non-parametric" (the results must have been computed with ``test="non-parametric"`` or
        ``"both"``): the parametric p-value is a normal approximation, and for sparse genes the
        score distribution is skewed, so the parametric tail is anti-conservative.
    use_FDR : bool, default True
        If True, threshold significance using FDR values.
        If False, use raw p-values.
    threshold : float, default 0.05
        Significance cutoff applied to the selected statistic (FDR or p-value).
    """
    ccc_key = "ct_ccc_results" if ct_aware else "ccc_results"
    sig_key = "FDR" if use_FDR else "pval"

    if ct_aware and test == "parametric" and adata.uns.get("fix_gp", False):
        raise ValueError(FIX_GP_PARAMETRIC_MESSAGE)

    if test == "parametric":
        FDR_values_gp = adata.uns[ccc_key]["cell_com_df_gp"][f"Z_{sig_key}"].values
        C_values_gp = adata.uns[ccc_key]["cell_com_df_gp"]["C_p"].values
        FDR_values_m = adata.uns[ccc_key]["cell_com_df_m"][f"Z_{sig_key}"].values
        C_values_m = adata.uns[ccc_key]["cell_com_df_m"]["C_p"].values
    elif test == "non-parametric":
        FDR_values_gp = adata.uns[ccc_key]["cell_com_df_gp"][f"{sig_key}_np"].values
        C_values_gp = adata.uns[ccc_key]["cell_com_df_gp"]["C_np"].values
        FDR_values_m = adata.uns[ccc_key]["cell_com_df_m"][f"{sig_key}_np"].values
        C_values_m = adata.uns[ccc_key]["cell_com_df_m"]["C_np"].values
    else:
        raise ValueError('The "test" variable should be one of ["parametric", "non-parametric"].')

    # Gene pair
    adata.uns[ccc_key]["cell_com_df_gp"]["selected"] = (
        (FDR_values_gp < threshold) & (C_values_gp > 0)
        if test == "non-parametric"
        else (FDR_values_gp < threshold)
    )
    cell_com_df_gp = adata.uns[ccc_key]["cell_com_df_gp"]
    adata.uns[ccc_key]["cell_com_df_gp_sig"] = cell_com_df_gp[cell_com_df_gp["selected"]].copy()

    # Metabolite
    adata.uns[ccc_key]["cell_com_df_m"]["selected"] = (
        (FDR_values_m < threshold) & (C_values_m > 0)
        if test == "non-parametric"
        else (FDR_values_m < threshold)
    )
    cell_com_df_m = adata.uns[ccc_key]["cell_com_df_m"]
    adata.uns[ccc_key]["cell_com_df_m_sig"] = cell_com_df_m[cell_com_df_m["selected"]].copy()

    return


def compute_interacting_cell_scores(
    adata: AnnData,
    center_counts_for_np_test: bool | None = None,
    test: Literal["parametric"] | Literal["non-parametric"] | Literal["both"] | None = "both",
    restrict_significance: Literal["gene pairs"]
    | Literal["metabolites"]
    | Literal["both"]
    | None = "both",
    compute_significance: Literal["parametric"]
    | Literal["non-parametric"]
    | Literal["both"]
    | None = "both",
    M: int | None = 1000,
    seed: int | None = 42,
    check_analytic_null: bool | None = False,
    device: torch.device | str = "auto",
    verbose: bool | None = False,
) -> None:
    """
    Compute interacting cell scores for gene pairs and metabolites.

    Parameters
    ----------
    adata : AnnData or str
        AnnData object containing:
        - ``uns['model']`` and ``uns['mean']`` (expression normalization model)
        - ``uns['gene_pairs']``, ``uns['gene_pairs_per_metabolite']``
        - ``obsp['weights']``: sparse spatial weight matrix
        - ``uns['ccc_results']`` (for significance filtering)
    center_counts_for_np_test : bool, optional
        If True, standardize counts with the expression model prior to the non-parametric
        test. ``None`` (default) uses the value of the last :func:`compute_cell_communication`
        call (``uns["center_counts_for_np_test"]``, False when absent).
    test : {"parametric", "non-parametric", "both"}
        Which interacting cell score tests to compute.
    restrict_significance : {"gene pairs", "metabolites", "both"}
        Use only significant gene pairs/metabolites from CCC results.
    compute_significance : {"parametric", "non-parametric", "both"}
        Whether to compute significance (p-values, FDR) in each test. ``None`` computes the
        scores only.
    M : int, default 1000
        Number of permutations for the non-parametric test.
    seed : int, default 42
        Random seed for permutation reproducibility.
    check_analytic_null : bool, default False
        If True, evaluate the permutation scores with the parametric (analytic) per-cell
        moments (stored in ``uns["interacting_cell_results"]["np"]["analytic_null"]``).
        Requires ``test="both"`` and ``compute_significance="both"``, centering
        (``center_counts_for_np_test=True``, or True in ``uns``) and the same layer for both
        tests in :func:`compute_cell_communication`; a `ValueError` is raised otherwise, or a
        warning when no permutations are run.
    device : torch.device
        CPU or GPU device for tensor operations.
    verbose : bool, default False
        Print status updates.

    Returns
    -------
    None
        Results are stored in ``adata.uns['interacting_cell_results']``.

    Notes
    -----
    The expression model, mean, layers and library size (``umi_counts_obs_key``) are those of
    the last :func:`compute_cell_communication` call, read from ``adata.uns``.
    """
    start = time.time()
    device = resolve_device(device)
    if verbose:
        print("Computing gene pair and metabolite scores...")

    model = adata.uns["model"]
    mean = adata.uns["mean"]
    if center_counts_for_np_test is None:
        center_counts_for_np_test = adata.uns.get("center_counts_for_np_test", False)

    if test not in ["both", "parametric", "non-parametric"]:
        raise ValueError(
            'The "test" variable should be one of ["both", "parametric", "non-parametric"].'
        )

    if restrict_significance is not None and restrict_significance not in [
        "both",
        "gene pairs",
        "metabolites",
    ]:
        raise ValueError(
            'The "restrict_significance" variable should be one of '
            '["both", "gene pairs", "metabolites"].'
        )

    if compute_significance is not None and compute_significance not in [
        "both",
        "parametric",
        "non-parametric",
    ]:
        raise ValueError(
            'The "compute_significance" variable should be one of '
            '["both", "parametric", "non-parametric"].'
        )

    layer_key_p_test = adata.uns.get("layer_key_p_test", None)
    layer_key_np_test = adata.uns.get("layer_key_np_test", None)
    use_raw = (layer_key_p_test == "use_raw") and (layer_key_np_test == "use_raw")

    # The analytic null takes the per-cell parametric moments (parametric test with
    # significance) and evaluates the permutation scores with them (non-parametric test with
    # significance).
    if check_analytic_null:
        runs_perm = test in ("non-parametric", "both") and compute_significance in (
            "non-parametric",
            "both",
        )
        runs_moments = test in ("parametric", "both") and compute_significance in (
            "parametric",
            "both",
        )
        tests_given = f"test={test!r} and compute_significance={compute_significance!r}"
        if not runs_perm:
            warnings.warn(
                f"check_analytic_null=True has no effect with {tests_given} (no permutations "
                'are run); use test="both" and compute_significance="both".',
                UserWarning,
                stacklevel=2,
            )
        elif not runs_moments:
            raise ValueError(
                "check_analytic_null=True compares the parametric (analytic) null with the "
                'permutation null and needs test="both" and compute_significance="both"; with '
                f"{tests_given} the parametric moments are not computed."
            )
        else:
            check_analytic_null_standardization(
                center_counts_for_np_test, layer_key_p_test, layer_key_np_test
            )

    warn_library_size(
        adata,
        adata.uns.get("umi_counts_obs_key"),
        model,
        test,
        center_counts_for_np_test,
        "compute_interacting_cell_scores",
        layer_key_p_test,
        layer_key_np_test,
    )

    adata.uns["interacting_cell_results"] = {}

    sample_specific = "sample_key" in adata.uns

    gene_pairs = adata.uns.get("gene_pairs", None)

    metabolite_gene_pair_df = _metabolite_gene_pair_table(adata, as_tuples=True)

    if restrict_significance in ["both", "gene pairs"]:
        cell_com_gp_df = adata.uns["ccc_results"]["cell_com_df_gp_sig"].copy()
        cell_com_gp_df[["Gene 1", "Gene 2"]] = cell_com_gp_df[["Gene 1", "Gene 2"]].map(
            lambda x: tuple(x) if isinstance(x, list) else x
        )

        gene_pairs_set = {tuple(x) for x in cell_com_gp_df[["Gene 1", "Gene 2"]].values}
        metabolite_gene_pair_df = metabolite_gene_pair_df[
            metabolite_gene_pair_df["gene_pair"].isin(gene_pairs_set)
        ]

    if restrict_significance in ["both", "metabolites"]:
        cell_com_m_df = adata.uns["ccc_results"]["cell_com_df_m_sig"].copy()
        metabolite_set = set(cell_com_m_df["Metabolite"].values)
        metabolite_gene_pair_df = metabolite_gene_pair_df[
            metabolite_gene_pair_df["metabolite"].isin(metabolite_set)
        ]

    genes = adata.uns["genes"]
    gene_pairs_sig = []
    if gene_pairs:
        # Keys of the pairs present in the table, in place of one equality scan per gene pair.
        present_pair_keys = _pair_key_set(metabolite_gene_pair_df["gene_pair"])
        for g1, g2 in gene_pairs:
            g1 = tuple(g1) if isinstance(g1, list) else g1
            g2 = tuple(g2) if isinstance(g2, list) else g2
            if _pair_key((g1, g2)) in present_pair_keys:
                gene_pairs_sig.append((g1, g2))

    if not gene_pairs_sig:
        raise ValueError(
            "There are no significant gene pairs to score; check the threshold used in "
            "select_significant_interactions."
        )
    adata.uns["gene_pairs_sig"] = gene_pairs_sig

    index_of = _gene_index_lookup(genes)
    gene_pairs_sig_ind = []
    for g1, g2 in gene_pairs_sig:
        idx1 = tuple([index_of(g) for g in g1]) if isinstance(g1, tuple) else index_of(g1)
        idx2 = tuple([index_of(g) for g in g2]) if isinstance(g2, tuple) else index_of(g2)
        gene_pairs_sig_ind.append((idx1, idx2))

    adata.uns["gene_pairs_sig_ind"] = gene_pairs_sig_ind

    cells = adata.obs_names if not use_raw else adata.raw.obs_names

    # Compute weights
    # CSR, with the transpose built once: the CPU products are several times faster than COO.
    weights, weights_t = _csr_weights(get_non_redundant_weights(adata), device)

    gene_pair_dict = _gene_pair_dict(metabolite_gene_pair_df, gene_pairs_sig)
    metabolites = list(gene_pair_dict.keys())

    adata.uns["metabolites"] = metabolites

    gene_pairs_sig_names = [
        "_".join("_".join(g) if isinstance(g, tuple) else g for g in gp) for gp in gene_pairs_sig
    ]

    adata.uns["gene_pairs_sig_names"] = gene_pairs_sig_names

    if test in ["parametric", "both"]:
        if verbose:
            print("Running the parametric test...")

        adata.uns["interacting_cell_results"]["p"] = {"gp": {}, "m": {}}

        Wtot2 = (weights.values() ** 2).sum()

        # Load counts
        counts = counts_from_anndata_for_genes(
            adata, genes, layer_key_p_test, dense=True, cells=cells
        )
        counts = torch.tensor(counts, dtype=stats_dtype(device), device=device)
        num_umi = library_size_tensor(adata, counts, cells, device)
        warn_unstandardized_none_model(model, counts, "compute_interacting_cell_scores")

        counts_1, counts_2 = _pair_counts(counts, gene_pairs_sig_ind, mean)

        counts_1 = _standardize(adata, counts_1, model, num_umi, sample_specific)
        counts_2 = _standardize(adata, counts_2, model, num_umi, sample_specific)

        # Compute CCC scores
        WX2t = _spmm(weights, counts_2.T)
        WtX2t = _spmm(weights_t, counts_2.T)
        cs_gp = (counts_1.T * WX2t) + (counts_1.T * WtX2t)
        same_gene_mask = _homomeric_mask(gene_pairs_sig, device)
        cs_gp[:, same_gene_mask] = cs_gp[:, same_gene_mask] / 2
        adata.uns["interacting_cell_results"]["p"]["gp"]["cs"] = cs_gp.detach().cpu().numpy()

        # Compute metabolite-level scores
        cs_m = compute_metabolite_cs(cs_gp, gene_pair_dict, interacting_cell_scores=True)
        adata.uns["interacting_cell_results"]["p"]["m"]["cs"] = cs_m.detach().cpu().numpy()

        if compute_significance in ["parametric", "both"]:
            # Compute second moments
            WX1t = _spmm(weights, counts_1.T)
            WtX1t = _spmm(weights_t, counts_1.T)
            eg2_a = (WX1t + WtX1t).pow(2)
            eg2_b = (WX2t + WtX2t).pow(2)
            eg2s_gp = (eg2_a, eg2_b)

            Z_gp, Z_m = compute_p_results(
                cs_gp,
                cs_m,
                gene_pairs_sig_ind,
                Wtot2,
                eg2s_gp,
                gene_pair_dict,
                interacting_cell_scores=True,
            )

            Z_gp_np = Z_gp.detach().cpu().numpy()
            Z_m_np = Z_m.detach().cpu().numpy()
            # Compute p-values and FDRs
            Z_pvals_gp, FDR_gp = z_to_pval_fdr(Z_gp_np)
            Z_pvals_m, FDR_m = z_to_pval_fdr(Z_m_np)

            adata.uns["interacting_cell_results"]["p"]["gp"]["Z"] = Z_gp_np
            adata.uns["interacting_cell_results"]["p"]["gp"]["Z_pval"] = Z_pvals_gp
            adata.uns["interacting_cell_results"]["p"]["gp"]["Z_FDR"] = FDR_gp
            adata.uns["interacting_cell_results"]["p"]["m"]["Z"] = Z_m_np
            adata.uns["interacting_cell_results"]["p"]["m"]["Z_pval"] = Z_pvals_m
            adata.uns["interacting_cell_results"]["p"]["m"]["Z_FDR"] = FDR_m

            # P-value
            mask_gp = adata.uns["interacting_cell_results"]["p"]["gp"]["Z_pval"] < 0.05
            mask_m = adata.uns["interacting_cell_results"]["p"]["m"]["Z_pval"] < 0.05

            cs_gp_sig = adata.uns["interacting_cell_results"]["p"]["gp"]["cs"].copy()
            cs_m_sig = adata.uns["interacting_cell_results"]["p"]["m"]["cs"].copy()

            cs_gp_sig[~mask_gp] = np.nan
            cs_m_sig[~mask_m] = np.nan
            adata.uns["interacting_cell_results"]["p"]["gp"]["cs_sig_pval"] = cs_gp_sig
            adata.uns["interacting_cell_results"]["p"]["m"]["cs_sig_pval"] = cs_m_sig

            # FDR
            mask_gp = adata.uns["interacting_cell_results"]["p"]["gp"]["Z_FDR"] < 0.05
            mask_m = adata.uns["interacting_cell_results"]["p"]["m"]["Z_FDR"] < 0.05

            cs_gp_sig = adata.uns["interacting_cell_results"]["p"]["gp"]["cs"].copy()
            cs_m_sig = adata.uns["interacting_cell_results"]["p"]["m"]["cs"].copy()

            cs_gp_sig[~mask_gp] = np.nan
            cs_m_sig[~mask_m] = np.nan
            adata.uns["interacting_cell_results"]["p"]["gp"]["cs_sig_FDR"] = cs_gp_sig
            adata.uns["interacting_cell_results"]["p"]["m"]["cs_sig_FDR"] = cs_m_sig

        if verbose:
            print("Parametric test finished.")

    if test in ["non-parametric", "both"]:
        if verbose:
            print("Running the non-parametric test...")

        adata.uns["interacting_cell_results"]["np"] = {"gp": {}, "m": {}}

        # Load counts
        counts = counts_from_anndata_for_genes(
            adata, genes, layer_key_np_test, dense=True, cells=cells
        )
        counts = torch.tensor(counts, dtype=stats_dtype(device), device=device)

        counts_1, counts_2 = _pair_counts(counts, gene_pairs_sig_ind, mean)

        if center_counts_for_np_test:
            num_umi = library_size_tensor(adata, counts, cells, device)
            counts_1 = _standardize(adata, counts_1, model, num_umi, sample_specific)
            counts_2 = _standardize(adata, counts_2, model, num_umi, sample_specific)

        n_cells = counts_1.shape[1]
        same_gene_mask = _homomeric_mask(gene_pairs_sig, device)

        # W @ counts_2 of the observed data: the observed scores, and the permutations of
        # counts_1 (which leave it unchanged).
        c1_t = counts_1.T.contiguous()
        c2_t = counts_2.T.contiguous()
        WX2t_obs = _spmm(weights, c2_t)
        WtX2t_obs = _spmm(weights_t, c2_t)

        # The centered parametric scores are the observed non-parametric scores only when
        # both tests read the same layer; otherwise score the non-parametric layer.
        if center_counts_for_np_test and test == "both" and layer_key_np_test == layer_key_p_test:
            adata.uns["interacting_cell_results"]["np"]["gp"]["cs"] = np.array(
                adata.uns["interacting_cell_results"]["p"]["gp"]["cs"]
            )
            adata.uns["interacting_cell_results"]["np"]["m"]["cs"] = np.array(
                adata.uns["interacting_cell_results"]["p"]["m"]["cs"]
            )
        else:
            cs_gp = (c1_t * WX2t_obs) + (c1_t * WtX2t_obs)
            cs_gp[:, same_gene_mask] = cs_gp[:, same_gene_mask] / 2
            adata.uns["interacting_cell_results"]["np"]["gp"]["cs"] = cs_gp.detach().cpu().numpy()
            cs_m = compute_metabolite_cs(cs_gp, gene_pair_dict, interacting_cell_scores=True)
            adata.uns["interacting_cell_results"]["np"]["m"]["cs"] = cs_m.detach().cpu().numpy()

        if compute_significance in ["non-parametric", "both"]:
            # Only the exceedance counts are kept: the per-permutation scores are
            # (cells x pairs x M), several GiB each at tutorial scale, and nothing reads them.
            x_gp_a = torch.zeros(cs_gp.shape, dtype=torch.long, device=device)
            x_gp_b = torch.zeros_like(x_gp_a)
            x_m_a = torch.zeros(cs_m.shape, dtype=torch.long, device=device)
            x_m_b = torch.zeros_like(x_m_a)

            if check_analytic_null:
                # Opt-in diagnostics of the same (cells x pairs x M) size: kept on the host.
                np_dtype = torch.empty(0, dtype=stats_dtype(device)).numpy().dtype
                gp_zs_perm_array = np.zeros((*cs_gp.shape, M), dtype=np_dtype)
                gp_pvals_perm_array = np.zeros_like(gp_zs_perm_array)
                m_zs_perm_array = np.zeros((*cs_m.shape, M), dtype=np_dtype)
                m_pvals_perm_array = np.zeros_like(m_zs_perm_array)

            torch.manual_seed(seed)
            for i in tqdm(range(M), desc="Permutation test"):
                idx = torch.randperm(n_cells, device=device)
                c1_perm_t = c1_t[idx]
                c2_perm_t = c2_t[idx]

                # (a) counts_2 permuted; homomeric pairs permute both sides together.
                c1_a_t = torch.where(same_gene_mask, c1_perm_t, c1_t)
                WX2t_a = _spmm(weights, c2_perm_t)
                WtX2t_a = _spmm(weights_t, c2_perm_t)
                cs_a = (c1_a_t * WX2t_a) + (c1_a_t * WtX2t_a)
                cs_a[:, same_gene_mask] = cs_a[:, same_gene_mask] / 2
                cs_m_a = compute_metabolite_cs(cs_a, gene_pair_dict, interacting_cell_scores=True)

                # (b) counts_1 permuted; for homomeric pairs this is the same draw as (a).
                cs_b = (c1_perm_t * WX2t_obs) + (c1_perm_t * WtX2t_obs)
                cs_b[:, same_gene_mask] = cs_a[:, same_gene_mask]
                cs_m_b = compute_metabolite_cs(cs_b, gene_pair_dict, interacting_cell_scores=True)

                x_gp_a += cs_a > cs_gp
                x_gp_b += cs_b > cs_gp
                x_m_a += cs_m_a > cs_m
                x_m_b += cs_m_b > cs_m

                if check_analytic_null:
                    # per-cell scores and second moments: the interacting-cell variant
                    Z_gp_perm, Z_m_perm = compute_p_results(
                        (cs_a, cs_b),
                        (cs_m_a, cs_m_b),
                        gene_pairs_sig_ind,
                        Wtot2,
                        eg2s_gp,
                        gene_pair_dict,
                        interacting_cell_scores=True,
                    )
                    gp_zs_perm_array[:, :, i] = Z_gp_perm.cpu().numpy()
                    gp_pvals_perm_array[:, :, i] = norm.sf(gp_zs_perm_array[:, :, i])
                    m_zs_perm_array[:, :, i] = Z_m_perm.cpu().numpy()
                    m_pvals_perm_array[:, :, i] = norm.sf(m_zs_perm_array[:, :, i])

            pvals_gp_a = (x_gp_a + 1).float() / (M + 1)
            pvals_gp_b = (x_gp_b + 1).float() / (M + 1)
            pvals_m_a = (x_m_a + 1).float() / (M + 1)
            pvals_m_b = (x_m_b + 1).float() / (M + 1)

            pvals_gp = torch.where(pvals_gp_a > pvals_gp_b, pvals_gp_a, pvals_gp_b)
            pvals_m = torch.where(pvals_m_a > pvals_m_b, pvals_m_a, pvals_m_b)

            pvals_gp = pvals_gp.cpu().numpy()
            pvals_m = pvals_m.cpu().numpy()

            adata.uns["interacting_cell_results"]["np"]["gp"]["pval"] = pvals_gp
            adata.uns["interacting_cell_results"]["np"]["gp"]["FDR"] = multipletests(
                pvals_gp.flatten(), method="fdr_bh"
            )[1].reshape(pvals_gp.shape)
            adata.uns["interacting_cell_results"]["np"]["m"]["pval"] = pvals_m
            adata.uns["interacting_cell_results"]["np"]["m"]["FDR"] = multipletests(
                pvals_m.flatten(), method="fdr_bh"
            )[1].reshape(pvals_m.shape)

            if check_analytic_null:
                adata.uns["interacting_cell_results"]["np"]["analytic_null"] = {
                    "gp_zs_perm": gp_zs_perm_array,
                    "gp_pvals_perm": gp_pvals_perm_array,
                    "m_zs_perm": m_zs_perm_array,
                    "m_pvals_perm": m_pvals_perm_array,
                }

            # P-value
            mask_gp = adata.uns["interacting_cell_results"]["np"]["gp"]["pval"] < 0.05
            mask_m = adata.uns["interacting_cell_results"]["np"]["m"]["pval"] < 0.05

            cs_gp_sig = adata.uns["interacting_cell_results"]["np"]["gp"]["cs"].copy()
            cs_m_sig = adata.uns["interacting_cell_results"]["np"]["m"]["cs"].copy()

            cs_gp_sig[~mask_gp] = np.nan
            cs_m_sig[~mask_m] = np.nan
            adata.uns["interacting_cell_results"]["np"]["gp"]["cs_sig_pval"] = cs_gp_sig
            adata.uns["interacting_cell_results"]["np"]["m"]["cs_sig_pval"] = cs_m_sig

            # FDR
            mask_gp = adata.uns["interacting_cell_results"]["np"]["gp"]["FDR"] < 0.05
            mask_m = adata.uns["interacting_cell_results"]["np"]["m"]["FDR"] < 0.05

            cs_gp_sig = adata.uns["interacting_cell_results"]["np"]["gp"]["cs"].copy()
            cs_m_sig = adata.uns["interacting_cell_results"]["np"]["m"]["cs"].copy()

            cs_gp_sig[~mask_gp] = np.nan
            cs_m_sig[~mask_m] = np.nan
            adata.uns["interacting_cell_results"]["np"]["gp"]["cs_sig_FDR"] = cs_gp_sig
            adata.uns["interacting_cell_results"]["np"]["m"]["cs_sig_FDR"] = cs_m_sig

        if verbose:
            print("Non-parametric test finished.")

    if verbose:
        print(
            "Finished computing gene pair and metabolite scores in %.3f seconds"
            % (time.time() - start)
        )

    return


def compute_p_results(
    C_gp: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    C_m: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    gene_pairs_ind: list[tuple[Any, Any]],
    Wtot2: torch.Tensor,
    eg2s_gp: tuple[torch.Tensor, torch.Tensor],
    gene_pair_dict: dict,
    interacting_cell_scores: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute parametric Z-scores for gene pairs and metabolites.

    With ``interacting_cell_scores``, the scores and second moments are per cell
    (cells x gene pairs) instead of one value per gene pair.
    """
    device = Wtot2.device

    same_gene_mask = _homomeric_mask(gene_pairs_ind, device)
    # Gene pairs are the last axis of the per-cell arrays.
    pair_axis = (slice(None), same_gene_mask) if interacting_cell_scores else same_gene_mask

    # Unpack second moments. Homomeric scores are halved (each edge counted once):
    # - summed over cells, their null second moment is Wtot2;
    # - per cell (x_i s_i / 2, s_i the neighbour sum), it is the cell's own s_i^2 / 4.
    #   Wtot2 sums over all cells, so it made every per-cell Z about 0.
    EG2_a = eg2s_gp[0].clone()
    EG2_b = eg2s_gp[1].clone()
    if interacting_cell_scores:
        EG2_a[pair_axis] = EG2_a[pair_axis] / 4
        EG2_b[pair_axis] = EG2_b[pair_axis] / 4
    else:
        EG2_a[pair_axis] = Wtot2
        EG2_b[pair_axis] = Wtot2

    stdG_a = torch.sqrt(EG2_a)
    stdG_b = torch.sqrt(EG2_b)
    stdG_a[stdG_a == 0] = 1
    stdG_b[stdG_b == 0] = 1

    # Compute gene-pair Z-scores: the side with the smaller |Z| (one score per side when
    # C_gp is a pair of permutation scores).
    C_gp_a, C_gp_b = C_gp if isinstance(C_gp, tuple) else (C_gp, C_gp)
    z_a = C_gp_a / stdG_a
    z_b = C_gp_b / stdG_b
    mask = torch.abs(z_a) < torch.abs(z_b)
    Z_gp = torch.where(mask, z_a, z_b)
    EG2_gp = torch.where(mask, EG2_a, EG2_b)

    # Compute metabolite-level expected variance
    EG2_m = compute_metabolite_cs(
        EG2_gp, gene_pair_dict, interacting_cell_scores=interacting_cell_scores
    )
    if not isinstance(EG2_m, torch.Tensor):
        EG2_m = torch.tensor(EG2_m, device=device, dtype=stats_dtype(device))

    stdG_m = torch.sqrt(EG2_m)
    stdG_m[stdG_m == 0] = 1

    # Compute metabolite Z-scores
    if isinstance(C_m, tuple):
        C_m_0, C_m_1 = C_m
        z_0 = C_m_0 / stdG_m
        z_1 = C_m_1 / stdG_m
        Z_m = torch.where(torch.abs(z_0) < torch.abs(z_1), z_0, z_1)
    else:
        Z_m = C_m / stdG_m

    return Z_gp, Z_m


def get_cell_communication_results(
    adata: AnnData,
    genes: list[str],
    layer_key_p_test: Literal["use_raw"] | str | None,
    layer_key_np_test: Literal["use_raw"] | str | None,
    model: str | None,
    D: np.ndarray | torch.Tensor,
    test: Literal["parametric"] | Literal["non-parametric"] | Literal["both"] | None,
    device: torch.device | str,
    gene_pairs: list | None = None,
) -> None:
    """Assemble cell-type-agnostic communication result dataframes.

    ``gene_pairs`` are the tested gene pairs, in the order of the stored scores
    (``subset_gene_pairs`` of :func:`compute_cell_communication`); default ``uns["gene_pairs"]``.
    """
    if gene_pairs is None:
        gene_pairs = adata.uns["gene_pairs"]
    gene_pairs_ind = adata.uns["gene_pairs_ind"]
    gene_pair_dict = adata.uns["gene_pair_dict"]

    sample_specific = "sample_key" in adata.uns

    if isinstance(D, np.ndarray):
        D = torch.tensor(D, dtype=stats_dtype(device), device=device)

    # Initialize dataframes
    cell_com_df_gp = pd.DataFrame(gene_pairs, columns=["Gene 1", "Gene 2"])
    cell_com_df_m = pd.DataFrame({"Metabolite": list(gene_pair_dict.keys())})

    if test in ["parametric", "both"]:
        suffix = "p"
        # Gene pair
        c_values = adata.uns["ccc_results"][suffix]["gp"]["cs"]
        z_values = adata.uns["ccc_results"][suffix]["gp"]["Z"]
        p_values = adata.uns["ccc_results"][suffix]["gp"]["Z_pval"]
        fdr_values = adata.uns["ccc_results"][suffix]["gp"]["Z_FDR"]
        cell_com_df_gp[f"C_{suffix}"] = c_values
        cell_com_df_gp["Z"] = z_values
        cell_com_df_gp["Z_pval"] = p_values
        cell_com_df_gp["Z_FDR"] = fdr_values

        counts = counts_from_anndata_for_genes(adata, genes, layer_key_p_test, dense=True)
        counts = torch.tensor(counts, dtype=stats_dtype(device), device=device)
        num_umi = library_size_tensor(adata, counts, None, device)
        counts_std = _standardize(adata, counts, model, num_umi, sample_specific)

        c_values_norm = normalize_values(counts_std, gene_pairs_ind, c_values, D)
        adata.uns["ccc_results"][suffix]["gp"]["cs_norm"] = c_values_norm.cpu().numpy()
        cell_com_df_gp[f"C_norm_{suffix}"] = c_values_norm.cpu().numpy()

        # Metabolite
        c_values = adata.uns["ccc_results"][suffix]["m"]["cs"]
        z_values = adata.uns["ccc_results"][suffix]["m"]["Z"]
        p_values = adata.uns["ccc_results"][suffix]["m"]["Z_pval"]
        fdr_values = adata.uns["ccc_results"][suffix]["m"]["Z_FDR"]
        cell_com_df_m[f"C_{suffix}"] = c_values
        cell_com_df_m["Z"] = z_values
        cell_com_df_m["Z_pval"] = p_values
        cell_com_df_m["Z_FDR"] = fdr_values

    if test in ["non-parametric", "both"]:
        suffix = "np"
        # Gene pair
        c_values = adata.uns["ccc_results"][suffix]["gp"]["cs"]
        p_values = adata.uns["ccc_results"][suffix]["gp"]["pval"]
        fdr_values = adata.uns["ccc_results"][suffix]["gp"]["FDR"]
        cell_com_df_gp[f"C_{suffix}"] = c_values
        cell_com_df_gp[f"pval_{suffix}"] = p_values
        cell_com_df_gp[f"FDR_{suffix}"] = fdr_values

        counts = counts_from_anndata_for_genes(adata, genes, layer_key_np_test, dense=True)
        counts = torch.tensor(counts, dtype=stats_dtype(device), device=device)
        if adata.uns.get("center_counts_for_np_test", False):
            num_umi = library_size_tensor(adata, counts, None, device)
            counts = _standardize(adata, counts, model, num_umi, sample_specific)

        c_values_norm = normalize_values(counts, gene_pairs_ind, c_values, D)
        adata.uns["ccc_results"][suffix]["gp"]["cs_norm"] = c_values_norm.cpu().numpy()
        cell_com_df_gp[f"C_norm_{suffix}"] = c_values_norm.cpu().numpy()

        # Metabolite
        c_values = adata.uns["ccc_results"][suffix]["m"]["cs"]
        p_values = adata.uns["ccc_results"][suffix]["m"]["pval"]
        fdr_values = adata.uns["ccc_results"][suffix]["m"]["FDR"]
        cell_com_df_m[f"C_{suffix}"] = c_values
        cell_com_df_m[f"pval_{suffix}"] = p_values
        cell_com_df_m[f"FDR_{suffix}"] = fdr_values

    adata.uns["ccc_results"]["cell_com_df_gp"] = cell_com_df_gp
    adata.uns["ccc_results"]["cell_com_df_m"] = cell_com_df_m

    return


def normalize_values(
    counts: torch.Tensor,
    gene_pairs_ind: list[tuple[Any, Any]],
    lcs: torch.Tensor | np.ndarray,
    D: torch.Tensor,
) -> torch.Tensor:
    """Normalize communication scores (lcs) using maximum possible score estimates."""
    lc_maxs = compute_max_cs(D, counts, gene_pairs_ind)
    lc_maxs = torch.where(lc_maxs == 0, torch.tensor(1.0, device=lc_maxs.device), lc_maxs)
    if isinstance(lcs, np.ndarray):
        lcs = torch.tensor(lcs, dtype=lc_maxs.dtype, device=lc_maxs.device)
    c_values_norm = lcs / lc_maxs
    c_values_norm = torch.where(
        torch.isinf(c_values_norm), torch.tensor(1.0, device=c_values_norm.device), c_values_norm
    )
    return c_values_norm


def compute_interaction_module_correlation(
    adata: AnnData,
    cor_method: Literal["pearson"] | Literal["spearman"] | None = "pearson",
    test: Literal["parametric"] | Literal["non-parametric"] | None = None,
    interaction_type: Literal["metabolite"] | Literal["gene_pair"] | None = "metabolite",
    only_sig_values: bool | None = False,
    normalize_values: bool | None = False,
    use_FDR: bool | None = True,
    use_super_modules: bool | None = False,
    ct_aware: bool | None = None,
) -> None:
    """Compute correlations between interacting cell scores and module scores.

    Parameters
    ----------
    adata : AnnData
        Must contain:
        - ``uns['interacting_cell_results']`` with parametric or non-parametric scores
        - ``obsm['module_scores']`` or ``obsm['super_module_scores']``
        - ``uns['metabolites']`` or ``uns['gene_pairs_sig_names']``
    cor_method : {"pearson", "spearman"}, default "pearson"
        Statistical method used to compute correlations.
    test : {"parametric", "non-parametric"}
        Which interacting-cell score set to use.
        - `"parametric"` uses ``uns['interacting_cell_results']['p']``
        - `"non-parametric"` uses ``uns['interacting_cell_results']['np']``
    interaction_type : {"metabolite", "gene_pair"}, default "metabolite"
        Select whether to correlate:
        - metabolite scores, or
        - gene pair scores.
    only_sig_values : bool, default False
        If True, each interaction is correlated over the cells where it is significant
        (`cs_sig_pval` or `cs_sig_FDR`); with fewer than 3 such cells the coefficient is 0
        and the p-value 1.
    normalize_values : bool, default False
        Apply min-max normalization to interacting cell score values per interaction.
    use_FDR : bool, default True
        If ``only_sig_values=True``, determines whether to filter by FDR or raw p-values.
    use_super_modules : bool, default False
        Whether to use super-module scores instead of module scores.
    ct_aware : bool, optional
        Whether to use cell-type-aware interacting cell scores. If ``None``, cell-type-aware
        scores are used only when standard scores are absent and matching cell-type-aware
        scores are present.
    """
    MODULE_KEY = "super_module_scores" if use_super_modules else "module_scores"

    if cor_method not in ["pearson", "spearman"]:
        raise ValueError(f'Invalid method: {cor_method}. Choose either "pearson" or "spearman".')

    adata.uns["interaction_module_correlation_method"] = cor_method

    if test not in ["parametric", "non-parametric"]:
        raise ValueError('The "test" variable should be one of ["parametric", "non-parametric"].')

    test_str = "p" if test == "parametric" else "np"

    if interaction_type not in ["metabolite", "gene_pair"]:
        raise ValueError(
            'The "interaction_type" variable should be one of ["metabolite", "gene_pair"].'
        )

    interaction_type_str = "m" if interaction_type == "metabolite" else "gp"
    ct_scores_key = f"ct_interacting_cell_results_{test_str}_{interaction_type_str}_cs_df"

    if ct_aware is None:
        ct_aware = "interacting_cell_results" not in adata.uns and ct_scores_key in adata.obsm

    if ct_aware:
        if only_sig_values:
            raise ValueError(
                "only_sig_values=True is not supported for cell-type-aware "
                "interaction-module correlations."
            )
        if ct_scores_key not in adata.obsm:
            raise KeyError(
                f"Missing adata.obsm['{ct_scores_key}']. Run "
                "compute_interacting_cell_scores(mode='cell_type') first."
            )
        interaction_scores = pd.DataFrame(adata.obsm[ct_scores_key], index=adata.obs_names)
    else:
        # cs_sig_*: the scores with NaN in the cells where the interaction is not significant
        scores_key = f"cs_sig_{'FDR' if use_FDR else 'pval'}" if only_sig_values else "cs"
        interaction_scores = adata.uns["interacting_cell_results"][test_str][interaction_type_str][
            scores_key
        ]
        interaction_type_names_key = (
            "metabolites" if interaction_type == "metabolite" else "gene_pairs_sig_names"
        )
        interaction_scores = pd.DataFrame(
            interaction_scores,
            index=adata.obs_names,
            columns=adata.uns[interaction_type_names_key],
        )

    if normalize_values:
        interaction_scores = interaction_scores.apply(
            lambda x: (x - x.min()) / (x.max() - x.min()), axis=0
        )  # We apply min-max normalization

    metabolites = interaction_scores.columns.tolist()
    modules = adata.obsm[MODULE_KEY].columns.tolist()

    cor_pval_df = pd.DataFrame(index=modules)
    cor_coef_df = pd.DataFrame(index=modules)

    for metab in metabolites:
        correlation_values = []
        pvals = []

        metab_values = interaction_scores[metab].to_numpy(dtype=float)
        # only_sig_values: the cells where the interaction is significant
        keep = ~np.isnan(metab_values)

        for module in modules:
            module_values = adata.obsm[MODULE_KEY][module].to_numpy(dtype=float)

            if keep.sum() < 3:
                correlation_value, pval = np.nan, np.nan
            elif cor_method == "pearson":
                correlation_value, pval = pearsonr(metab_values[keep], module_values[keep])
            elif cor_method == "spearman":
                correlation_value, pval = spearmanr(metab_values[keep], module_values[keep])

            correlation_values.append(correlation_value)
            pvals.append(pval)

        cor_coef_df[metab] = correlation_values
        cor_pval_df[metab] = pvals

    cor_pval_df = cor_pval_df.replace(np.nan, 1)
    cor_coef_df = cor_coef_df.replace(np.nan, 0)

    if cor_pval_df.size == 0:
        import warnings

        warnings.warn(
            "compute_interaction_module_correlation: no metabolite×module pairs to test "
            "(interaction_scores has 0 columns). Storing empty result DataFrames. "
            "Check that compute_interacting_cell_scores produced non-empty scores.",
            stacklevel=2,
        )
        cor_FDR_df = cor_pval_df.copy()
    else:
        cor_FDR_values = multipletests(cor_pval_df.values.flatten(), method="fdr_bh")[1]
        cor_FDR_df = pd.DataFrame(
            cor_FDR_values.reshape(cor_pval_df.shape),
            index=cor_pval_df.index,
            columns=cor_pval_df.columns,
        )

    adata.uns["interaction_module_correlation_coefs"] = cor_coef_df
    adata.uns["interaction_module_correlation_pvals"] = cor_pval_df
    adata.uns["interaction_module_correlation_FDR"] = cor_FDR_df

    return

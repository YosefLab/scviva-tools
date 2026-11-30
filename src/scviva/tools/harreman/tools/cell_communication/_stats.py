"""Shared statistics helpers used by both cell-type-agnostic and cell-type-aware CCC scoring."""

import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

FIX_GP_PARAMETRIC_MESSAGE = (
    "fix_gp=True tests the null in which cell-type labels are shuffled across cells (expression "
    "fixed). The parametric test assumes a zero mean and a per-pair variance that do not hold "
    "under that null, so its Z-scores and p-values are not valid (on synthetic data its "
    'false-positive rate at alpha 0.05 reached 0.3). Use test="non-parametric", or test="both" '
    'and select significance with test="non-parametric".'
)


# Default of the optional arguments of `check_analytic_null_option`: the argument was not passed
# (older callers), so the requirement it stands for is not checked.
_NOT_CHECKED = object()

ANALYTIC_NULL_STANDARDIZATION_MESSAGE = (
    "check_analytic_null=True evaluates the permutation scores with the parametric moments, which "
    "are computed from the standardized values of layer_key_p_test. The permutation scores must "
    "come from the same values: pass center_counts_for_np_test=True and the same layer for "
    "layer_key_np_test and layer_key_p_test"
)


def check_analytic_null_option(
    check_analytic_null: bool,
    test: str | None,
    *,
    center_counts_for_np_test: Any = _NOT_CHECKED,
    layer_key_p_test: Any = _NOT_CHECKED,
    layer_key_np_test: Any = _NOT_CHECKED,
) -> None:
    """Validate ``check_analytic_null`` against the tests that are run.

    The option compares the parametric (analytic) null with the permutation null, so it needs
    both tests: an error with the non-parametric test alone (there is no analytic null to check),
    a warning with the parametric test alone (no permutations are run, so it has no effect).

    With both tests, the permutation scores are evaluated with the parametric moments, which
    only describe them when they are computed from the same standardized values: when passed,
    ``center_counts_for_np_test`` must be True and ``layer_key_np_test`` must equal
    ``layer_key_p_test`` (an error otherwise). Arguments that are not passed are not checked.
    """
    if not check_analytic_null:
        return
    if test == "non-parametric":
        raise ValueError(
            "check_analytic_null=True compares the parametric (analytic) null with the "
            'permutation null and needs test="both"; with test="non-parametric" there is no '
            "analytic null to check."
        )
    if test == "parametric":
        warnings.warn(
            'check_analytic_null=True has no effect with test="parametric" (no permutations are '
            'run); use test="both".',
            UserWarning,
            stacklevel=3,
        )
        return
    check_analytic_null_standardization(
        center_counts_for_np_test, layer_key_p_test, layer_key_np_test
    )


def check_analytic_null_standardization(
    center_counts_for_np_test: Any = _NOT_CHECKED,
    layer_key_p_test: Any = _NOT_CHECKED,
    layer_key_np_test: Any = _NOT_CHECKED,
) -> None:
    """Raise unless the permutation and parametric tests use the same standardized values.

    See :func:`check_analytic_null_option`; arguments that are not passed are not checked.
    """
    if center_counts_for_np_test is not _NOT_CHECKED and not center_counts_for_np_test:
        raise ValueError(
            f"{ANALYTIC_NULL_STANDARDIZATION_MESSAGE}; got center_counts_for_np_test="
            f"{center_counts_for_np_test!r}."
        )
    if (
        layer_key_p_test is not _NOT_CHECKED
        and layer_key_np_test is not _NOT_CHECKED
        and layer_key_p_test != layer_key_np_test
    ):
        raise ValueError(
            f"{ANALYTIC_NULL_STANDARDIZATION_MESSAGE}; got layer_key_p_test={layer_key_p_test!r} "
            f"and layer_key_np_test={layer_key_np_test!r}."
        )


def z_to_pval_fdr(Z: np.ndarray, method: str = "fdr_bh") -> tuple[np.ndarray, np.ndarray]:
    """Convert an array of Z-scores to (p-values, FDR-corrected p-values).

    Z is expected to already be a numpy array (callers convert torch tensors
    to numpy via ``.detach().cpu().numpy()`` before calling this function,
    matching every existing call site's current behavior).
    """
    pvals = norm.sf(Z)
    flat_pvals = np.asarray(pvals).flatten()
    fdr_flat = multipletests(flat_pvals, method=method)[1]
    fdr = fdr_flat.reshape(np.asarray(pvals).shape)
    return pvals, fdr


def flatten(nested_list: list | tuple) -> Iterator[Any]:
    """Yield scalar values from a nested list or tuple structure."""
    for item in nested_list:
        if isinstance(item, list | tuple):
            yield from flatten(item)
        else:
            yield item


def compute_max_cs_gp(vals: torch.Tensor, node_degrees: torch.Tensor) -> torch.Tensor:
    """Compute max communication score for a single gene (vector)."""
    return 0.5 * torch.sum(node_degrees * vals**2)


def _ct_tested_masks(
    cell_type_pairs: list,
    gene_pairs_per_ct_pair_ind: dict,
    n_gene_pairs: int,
    gene_pair_dict: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Entries actually tested, as (ct pairs x gene pairs) and (ct pairs x metabolites) masks.

    A gene pair is tested in a cell-type pair when it is listed for that pair; a metabolite when
    any of its gene pairs is. When every cell-type pair has every gene pair, both masks are all
    True.
    """
    mask_gp = np.zeros((len(cell_type_pairs), n_gene_pairs), dtype=bool)
    for k, ct_pair in enumerate(cell_type_pairs):
        mask_gp[k, list(gene_pairs_per_ct_pair_ind.get(tuple(ct_pair), []))] = True
    mask_m = np.zeros((len(cell_type_pairs), len(gene_pair_dict)), dtype=bool)
    for j, idxs in enumerate(gene_pair_dict.values()):
        mask_m[:, j] = mask_gp[:, list(idxs)].any(axis=1)
    return mask_gp, mask_m


def _masked_fdr(pvals: np.ndarray, mask: np.ndarray, method: str = "fdr_bh") -> np.ndarray:
    """BH FDR over the tested entries only (NaN elsewhere).

    Equal to the unmasked FDR when every entry is tested.
    """
    pvals = np.asarray(pvals)
    fdr = np.full(pvals.shape, np.nan)
    if mask.any():
        fdr[mask] = multipletests(pvals[mask], method=method)[1]
    return fdr


def _ct_pair_slices(weights_ct_pairs: torch.Tensor, n_ct_pairs: int) -> list[torch.Tensor]:
    """The coalesced 2-D weight matrix of each cell-type pair, sliced once from the 3-D tensor."""
    return [weights_ct_pairs[k].coalesce() for k in range(n_ct_pairs)]


def compute_max_cs(
    node_degrees: torch.Tensor,
    counts: torch.Tensor,
    gene_pairs_ind: list[tuple[Any, Any]],
    max_block_elements: int = 2**25,
) -> torch.Tensor:
    """Compute max communication scores per gene pair.

    The score depends only on the first side of each pair, so single-gene first sides are reduced
    once per distinct gene (in blocks of at most ``max_block_elements`` matrix entries) and indexed
    back to the pairs; complexes (list first sides) are computed once per distinct complex with
    the per-pair call.
    """
    result = torch.empty(len(gene_pairs_ind), dtype=counts.dtype, device=counts.device)

    single = [i for i, (g1, _) in enumerate(gene_pairs_ind) if not isinstance(g1, list)]
    if single:
        first_genes = torch.tensor(
            [gene_pairs_ind[i][0] for i in single], dtype=torch.long, device=counts.device
        )
        unique_genes, inverse = torch.unique(first_genes, return_inverse=True)
        per_gene = torch.empty(unique_genes.shape[0], dtype=counts.dtype, device=counts.device)
        block = max(1, max_block_elements // max(1, counts.shape[1]))
        for start in range(0, unique_genes.shape[0], block):
            vals = counts[unique_genes[start : start + block]]
            per_gene[start : start + block] = 0.5 * torch.sum(node_degrees * vals**2, dim=1)
        result[torch.tensor(single, dtype=torch.long, device=counts.device)] = per_gene[inverse]
    per_complex: dict = {}
    for i, (g1, _) in enumerate(gene_pairs_ind):
        if isinstance(g1, list):
            key = tuple(g1)
            if key not in per_complex:
                per_complex[key] = compute_max_cs_gp(counts[g1].mean(dim=0), node_degrees)
            result[i] = per_complex[key]

    return result


def _key_part(x: Any) -> Any:
    """Hashable stand-in for a gene-pair side, keeping lists and tuples apart.

    A list never compares equal to a tuple, so the two are keyed apart at every level.
    """
    if isinstance(x, list):
        return ("list", tuple(_key_part(v) for v in x))
    if isinstance(x, tuple):
        return ("tuple", tuple(_key_part(v) for v in x))
    return x


def _pair_key(pair: Any) -> Any:
    """Hashable key of a gene pair: two pairs get the same key exactly when they compare equal."""
    return _key_part(pair)


def _first_index_by_key(pairs: list) -> dict:
    """Map each pair's key to the position of its first occurrence, as ``list.index`` returns."""
    index: dict = {}
    for position, pair in enumerate(pairs):
        index.setdefault(_pair_key(pair), position)
    return index


def _pair_position(index: dict, pair: Any) -> int | None:
    """Position of ``pair`` in the list ``index`` was built from, or None when absent.

    Mirrors ``pairs.index(pair) if pair in pairs else None``, including for values that are not
    gene pairs (e.g. NaN rows left by exploding a metabolite with no gene pairs).
    """
    try:
        return index.get(_pair_key(pair))
    except TypeError:  # unhashable leaf
        return None


def _pair_key_set(values: Any) -> set:
    """Keys of every hashable value in ``values`` (for membership tests that mirror ``==``)."""
    keys = set()
    for value in values:
        try:
            keys.add(_pair_key(value))
        except TypeError:
            pass
    return keys


def _to_tuple(x: Any) -> Any:
    """Recursively convert lists (and tuples) to tuples, e.g. a complex given as a list."""
    return tuple(_to_tuple(i) for i in x) if isinstance(x, list | tuple) else x


def _gene_index_lookup(genes: list) -> Any:
    """Return ``index_of(gene)``: ``genes.index(gene)`` in O(1), ValueError when absent."""
    position: dict = {}
    for i, gene in enumerate(genes):
        position.setdefault(gene, i)

    def index_of(gene: Any) -> int:
        try:
            return position[gene]
        except (KeyError, TypeError):
            raise ValueError(f"{gene!r} is not in list") from None

    return index_of

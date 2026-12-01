import numpy as np
import torch


def compute_metabolite_cs(
    cs_gp: torch.Tensor, gene_pair_dict: dict, interacting_cell_scores: bool = False
) -> torch.Tensor:
    """
    Computes metabolite-level communication scores from gene-pair scores.

    Parameters
    ----------
    cs_gp : torch.Tensor
        - If interacting_cell_scores is False: shape (gene_pairs,)
        - If interacting_cell_scores is True: shape (cells, gene_pairs)
    gene_pair_dict : dict
        Maps metabolite names to a list of indices (ints) referring to gene-pairs.
    interacting_cell_scores : bool, optional
        Whether cs_gp contains per-cell scores.

    Returns
    -------
    cs_m : torch.Tensor
        - If interacting_cell_scores is False: shape (num_metabolites,)
        - If interacting_cell_scores is True: shape (cells, num_metabolites)
    """
    device = cs_gp.device
    # One gather and one scatter-add over all (metabolite, gene pair) entries, instead of a
    # gather, a sum and a stack per metabolite. Entries of other metabolites are never mixed
    # in, so a NaN score stays within the metabolites of its gene pair.
    pair_idx = [i for indices in gene_pair_dict.values() for i in indices]
    metabolite_idx = [m for m, indices in enumerate(gene_pair_dict.values()) for _ in indices]
    pair_idx = torch.tensor(pair_idx, device=device, dtype=torch.long)
    metabolite_idx = torch.tensor(metabolite_idx, device=device, dtype=torch.long)
    n_metabolites = len(gene_pair_dict)

    if interacting_cell_scores:
        cs_m = torch.zeros((cs_gp.shape[0], n_metabolites), dtype=cs_gp.dtype, device=device)
        cs_m.index_add_(1, metabolite_idx, cs_gp[:, pair_idx])  # (cells, metabolites)
    else:
        cs_m = torch.zeros(n_metabolites, dtype=cs_gp.dtype, device=device)
        cs_m.index_add_(0, metabolite_idx, cs_gp[pair_idx])  # (metabolites,)

    return cs_m


def compute_metabolite_cs_ct(
    cs_gp: torch.Tensor,
    cell_type_key: str | None,
    gene_pair_dict: dict,
    gene_pairs_per_ct_pair_ind: dict | None = None,
    ct_specific_gene_pairs: list[int] | None = None,
    interacting_cell_scores: bool = False,
) -> torch.Tensor:
    """Compute metabolite scores with optional cell type-pair masking.

    Row ``i`` of ``cs_gp`` belongs to the ``i``-th key of ``gene_pairs_per_ct_pair_ind``, so the
    dict must list the cell-type pairs in the row order of ``cs_gp`` (an empty list for a pair
    with no tested gene pairs). For the rows in ``ct_specific_gene_pairs``, the gene pairs not
    listed for that pair are left out of the sums. ``cs_gp`` itself is not modified.
    """
    device = cs_gp.device
    gp_dim = 2 if interacting_cell_scores else 1

    # The mask is applied to each metabolite's gathered columns rather than to the whole of
    # cs_gp: for per-cell scores, cs_gp is (ct pairs x cells x gene pairs) and a masked copy of
    # it would double the peak memory.
    keep = None
    if cell_type_key and ct_specific_gene_pairs:
        keep = np.ones((cs_gp.shape[0], cs_gp.shape[gp_dim]), dtype=bool)
        for i, ct_pair in enumerate(gene_pairs_per_ct_pair_ind.keys()):
            if i not in ct_specific_gene_pairs:
                continue
            keep[i] = False
            keep[i, list(gene_pairs_per_ct_pair_ind[ct_pair])] = True
        keep = torch.as_tensor(keep, device=device)
    zero = torch.zeros((), dtype=cs_gp.dtype, device=device)

    shape = list(cs_gp.shape)
    shape[gp_dim] = len(gene_pair_dict)
    cs_m = torch.empty(shape, dtype=cs_gp.dtype, device=device)
    for m, indices in enumerate(gene_pair_dict.values()):
        idx_tensor = torch.tensor(indices, device=device, dtype=torch.long)
        part = cs_gp.index_select(gp_dim, idx_tensor)
        if keep is not None:
            part_keep = keep[:, idx_tensor]
            part = torch.where(
                part_keep[:, None, :] if interacting_cell_scores else part_keep, part, zero
            )
        cs_m.select(gp_dim, m).copy_(part.sum(dim=gp_dim))

    return cs_m

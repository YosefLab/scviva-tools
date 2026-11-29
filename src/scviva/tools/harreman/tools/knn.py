import logging
import time
import weakref
from math import ceil

import numpy as np
import pandas as pd
import sparse
from anndata import AnnData
from scipy.sparse import csr_array, csr_matrix, lil_matrix
from sklearn.neighbors import NearestNeighbors, radius_neighbors_graph
from sklearn.preprocessing import normalize
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _gpu_neighbors(
    coords: np.ndarray,
    n_neighbors: int | None = None,
    neighborhood_radius: float | None = None,
):
    """GPU-accelerated neighbor graph via rapids_singlecell / cuML.

    Returns a scipy csr_matrix of distances, or ``None`` if rapids is unavailable
    or the GPU call fails for any reason.
    """
    try:
        import cupy as cp
        import rapids_singlecell  # noqa: F401 — confirms rapids ecosystem present
        from cuml.neighbors import NearestNeighbors as cuNN

        coords_gpu = cp.asarray(coords.astype(np.float32))

        if n_neighbors is not None:
            nn = cuNN(n_neighbors=n_neighbors + 1, metric="euclidean")
            nn.fit(coords_gpu)
            dist = nn.kneighbors_graph(coords_gpu, mode="distance")
            # cuML returns scipy sparse; fall back for cupy sparse
            if hasattr(dist, "get"):
                return dist.get()
            return csr_matrix(dist)
        else:
            # cuML's radius_neighbors_graph has no "mode" kwarg and only returns
            # connectivity (unlike sklearn); compute distances for the matched
            # pairs ourselves.
            nn = cuNN(metric="euclidean")
            nn.fit(coords_gpu)
            conn = nn.radius_neighbors_graph(coords_gpu, radius=float(neighborhood_radius))
            if hasattr(conn, "get"):
                conn = conn.get()
            conn = csr_matrix(conn).tocoo()
            deltas = coords[conn.row] - coords[conn.col]
            data = np.sqrt((deltas**2).sum(axis=-1))
            return csr_matrix((data, (conn.row, conn.col)), shape=conn.shape)

    except (ImportError, RuntimeError, AttributeError):
        return None


def compute_knn_graph(
    adata: AnnData,
    compute_neighbors_on_key: str | None = None,
    distances_obsp_key: str | None = None,
    weighted_graph: bool | None = False,
    neighborhood_radius: int | None = None,
    n_neighbors: int | None = None,
    neighborhood_factor: int | None = 3,
    sample_key: str | None = None,
    tree=None,
    use_gpu: bool | None = None,
    verbose: bool | None = False,
    random_state: int | np.random.Generator | None = 0,
    n_jobs: int | None = None,
    algorithm: str = "auto",
):
    """Computes the neighbourhood graph on spatial coordinates or a latent embedding.

    Parameters
    ----------
    adata
        AnnData object.
    compute_neighbors_on_key
        Key in `adata.obsm` to compute neighbours on: spatial coordinates (e.g. ``"spatial"``) or a
        latent embedding for non-spatial data (e.g. ``"X_pca"`` or an scVI latent). If `None`,
        use the neighbours given by ``distances_obsp_key`` (or ``tree``).
    distances_obsp_key
        Distances encoding cell-cell similarities directly. Shape is (cells x cells). Input is key
        in `adata.obsp`.
    weighted_graph
        Whether or not to create a weighted graph.
    neighborhood_radius
        Neighborhood radius.
    n_neighbors
        Neighborhood size.
    neighborhood_factor
        Used when creating a weighted graph. Sets how quickly weights decay relative to distances
        within the neighborhood. The weight for a cell with distance d decays as exp(-d^2/D), where
        D is the distance to the `n_neighbors`/`neighborhood_factor`-th neighbor.
    sample_key
        Key in `adata.obs`. If given, neighbours are searched within each sample only and the
        statistics centre counts per sample (for spatial sections from different samples or
        conditions). Leave ``None`` (default) for a latent embedding shared across samples,
        where cells of different samples should be able to be neighbours.
    tree
        Root tree node. Can be created using ete3.Tree
    use_gpu
        Whether to use GPU acceleration via rapids_singlecell/cuML. ``None`` (default) tries GPU
        and falls back to CPU automatically; ``False`` forces CPU; ``True`` raises if GPU fails.
    verbose
        Whether to print progress and status messages.
    random_state
        Seed (or generator) for the random tie-breaking in the tree-based
        KNN path (used only when ``tree`` is given), for reproducible
        neighbor selection. Defaults to ``0``.
    n_jobs
        Number of parallel jobs for the CPU (scikit-learn) neighbour search; ``None`` means 1,
        ``-1`` all processors. Results do not depend on it.
    algorithm
        CPU neighbour search for ``compute_neighbors_on_key``: ``"auto"`` (default) uses an exact
        ball tree for coordinates with up to 3 dimensions (spatial data) and exact brute force
        above that (latent embeddings such as ``obsm["X_pca"]`` or an scVI latent, where trees
        are slow); ``"ball_tree"``, ``"kd_tree"`` and ``"brute"`` force an exact method;
        ``"pynndescent"`` uses approximate nearest neighbours (as Hotspot's
        ``approx_neighbors=True``), k-nearest only. Exact brute force is already fast on
        embeddings (177k cells, 50 PCs, k=30: 5.5 s vs 2.2 s), while pynndescent's recall drops
        with dimension (0.9994 on a 10-dim scVI latent, 0.906 on 50 PCs), so prefer ``"auto"``.
    """
    start = time.time()

    if n_neighbors is None and neighborhood_radius is None:
        raise ValueError("Either 'n_neighbors' or 'neighborhood_radius' needs to be provided.")

    if tree is not None:
        try:
            all_leaves = []
            for x in tree:
                if x.is_leaf():
                    all_leaves.append(x.name)
        except Exception as e:
            raise ValueError("Can't parse supplied tree") from e

        if len(all_leaves) != adata.shape[0] or len(set(all_leaves) & set(adata.obs_names)) != len(
            all_leaves
        ):
            raise ValueError("Tree leaf labels don't match observations in supplied AnnData")

        if weighted_graph:
            raise ValueError(
                "When using `tree` as the metric space, `weighted_graph=True` is not supported"
            )
        tree_neighbors_and_weights(adata, tree, n_neighbors=n_neighbors, random_state=random_state)

    if compute_neighbors_on_key is not None:
        if verbose:
            print("Computing the neighborhood graph...")
        compute_neighbors(
            adata=adata,
            compute_neighbors_on_key=compute_neighbors_on_key,
            n_neighbors=n_neighbors,
            neighborhood_radius=neighborhood_radius,
            sample_key=sample_key,
            use_gpu=use_gpu,
            verbose=verbose,
            n_jobs=n_jobs,
            algorithm=algorithm,
            random_state=random_state,
        )
    else:
        if distances_obsp_key is not None and distances_obsp_key in adata.obsp:
            if verbose:
                print("Computing the neighborhood graph from distances...")
            compute_neighbors_from_distances(
                adata,
                distances_obsp_key,
                sample_key,
                verbose,
            )

    if "distances" in adata.obsp:
        if verbose:
            print("Computing the weights...")
        compute_weights(
            adata,
            weighted_graph,
            neighborhood_factor,
        )

    if verbose:
        print("Finished computing the KNN graph in %.3f seconds" % (time.time() - start))

    return


def compute_neighbors(
    adata: AnnData,
    compute_neighbors_on_key: str = None,
    n_neighbors: int | None = None,
    neighborhood_radius: int | None = None,
    sample_key: str | None = None,
    use_gpu: bool | None = None,
    verbose: bool | None = False,
    n_jobs: int | None = None,
    algorithm: str = "auto",
    random_state: int | np.random.Generator | None = 0,
) -> None:
    """Compute a nearest-neighbors graph using either radius-based or k-nearest neighbors.

    Parameters
    ----------
    adata : AnnData
        Annotated data object (AnnData).
    compute_neighbors_on_key : str, optional
        Key in `adata.obsm` to compute neighbors on (e.g., spatial coordinates or PCA).
        If None, defaults to 'spatial'.
    n_neighbors : int, optional
        Number of nearest neighbors to compute (for kNN graph).
    neighborhood_radius : int, optional
        Radius to use for radius-based graph computation (in Euclidean space).
        Only used if `n_neighbors` is not provided.
    sample_key : str, optional
        Key in `adata.obs` indicating batch/sample identity.
        Ensures neighbors are only computed within each sample.
    use_gpu : bool, optional (default: None)
        ``None`` tries GPU and falls back to CPU; ``False`` forces CPU; ``True`` raises on failure.
    verbose : bool, optional (default: False)
        Whether to print progress and status messages.
    n_jobs : int, optional (default: None)
        Parallel jobs for the scikit-learn neighbour search (``None`` = 1, ``-1`` = all).
    algorithm : str, optional (default: "auto")
        CPU search method, see :func:`compute_knn_graph`.
    random_state : int or numpy.random.Generator, optional (default: 0)
        Seed for ``algorithm="pynndescent"``.
    """
    if compute_neighbors_on_key not in adata.obsm:
        raise ValueError(f"{compute_neighbors_on_key} not found in adata.obsm")

    coords = adata.obsm[compute_neighbors_on_key]
    n_cells = adata.n_obs

    if sample_key is not None:
        rows_parts, cols_parts, data_parts = [], [], []
        if verbose:
            print(f"Restricting graph within samples using '{sample_key}'...")
        adata.uns["sample_key"] = sample_key
        samples = adata.obs[sample_key].unique()
        for sample in tqdm(samples):
            sample_mask = adata.obs[sample_key] == sample
            sample_indices = np.where(sample_mask)[0]
            sample_coords = coords[sample_mask]
            if len(sample_indices) == 0:
                continue
            dist = None
            if use_gpu is not False:
                dist = _gpu_neighbors(
                    sample_coords, n_neighbors=n_neighbors, neighborhood_radius=neighborhood_radius
                )
                if dist is None and use_gpu is True:
                    raise RuntimeError(
                        "GPU neighbor computation failed. "
                        "Install rapids_singlecell / cuML or set use_gpu=False."
                    )
                if dist is not None:
                    logger.debug("Using GPU (cuML) for neighbor graph (sample=%s).", sample)
                elif use_gpu is None:
                    logger.debug("GPU unavailable; falling back to sklearn for sample=%s.", sample)
            if dist is None:
                dist = _cpu_neighbors(
                    sample_coords,
                    n_neighbors,
                    neighborhood_radius,
                    algorithm,
                    n_jobs,
                    random_state,
                )
            dist = dist.tocoo()
            off_diag = dist.row != dist.col  # self entries (kNN queries return the cell itself)
            rows_parts.append(sample_indices[dist.row[off_diag]])
            cols_parts.append(sample_indices[dist.col[off_diag]])
            data_parts.append(dist.data[off_diag])
        # Assemble the block-diagonal graph from the per-sample triplets in one pass (a
        # lil_matrix fancy assignment costs a Python-level insert per edge). Explicit zero
        # distances are kept: they are neighbours at identical coordinates.
        distances = csr_matrix(
            (
                np.concatenate(data_parts) if data_parts else np.zeros(0),
                (
                    np.concatenate(rows_parts) if rows_parts else np.zeros(0, dtype=np.int64),
                    np.concatenate(cols_parts) if cols_parts else np.zeros(0, dtype=np.int64),
                ),
            ),
            shape=(n_cells, n_cells),
        )
        distances.sum_duplicates()
    else:
        dist = None
        if use_gpu is not False:
            dist = _gpu_neighbors(
                coords, n_neighbors=n_neighbors, neighborhood_radius=neighborhood_radius
            )
            if dist is None and use_gpu is True:
                raise RuntimeError(
                    "GPU neighbor computation failed. "
                    "Install rapids_singlecell / cuML or set use_gpu=False."
                )
            if dist is not None:
                logger.debug("Using GPU (cuML) for neighbor graph.")
            elif use_gpu is None:
                logger.debug("GPU unavailable; falling back to sklearn.")
        if dist is None:
            dist = _cpu_neighbors(
                coords, n_neighbors, neighborhood_radius, algorithm, n_jobs, random_state
            )
        distances = dist

    # Deconvolution-aware neighborhood
    if adata.uns.get("deconv_data", False):
        if verbose:
            print("Adding intra-spot connections...")
        spot_diameter = adata.uns["spot_diameter"]
        idx = adata.obs.groupby("barcodes").indices
        rows, cols = [], []
        for _barcode, inds in idx.items():
            if len(inds) < 2:
                continue
            # Efficient pairwise combinations without permutations
            inds = np.array(inds)
            i, j = np.meshgrid(inds, inds, indexing="ij")
            mask = i != j
            rows.extend(i[mask])
            cols.extend(j[mask])
        extra_distances = csr_matrix(
            (np.full(len(rows), spot_diameter / 2), (rows, cols)), shape=(n_cells, n_cells)
        )
        distances += extra_distances

    adata.obsp["distances"] = distances.tocsr()

    return


_ALGORITHMS = ("auto", "ball_tree", "kd_tree", "brute", "pynndescent")


def _cpu_neighbors(coords, n_neighbors, neighborhood_radius, algorithm, n_jobs, random_state):
    """CPU neighbour graph (CSR, distances) for one set of coordinates.

    kNN graphs list each cell's ``n_neighbors`` nearest other cells (exact methods query
    ``n_neighbors + 1`` and the cell itself is removed later); radius graphs exclude the cell.
    """
    if algorithm not in _ALGORITHMS:
        raise ValueError(f"algorithm must be one of {_ALGORITHMS}, got {algorithm!r}")
    coords = np.asarray(coords)
    n_dims = coords.shape[1] if coords.ndim == 2 else 1
    if n_neighbors is not None:
        if algorithm == "pynndescent":
            return _pynndescent_graph(coords, n_neighbors, n_jobs, random_state)
        method = algorithm if algorithm != "auto" else ("ball_tree" if n_dims <= 3 else "brute")
        nn = NearestNeighbors(n_neighbors=n_neighbors + 1, algorithm=method, n_jobs=n_jobs)
        return nn.fit(coords).kneighbors_graph(coords, mode="distance")
    if neighborhood_radius is not None:
        if algorithm == "pynndescent":
            raise ValueError("algorithm='pynndescent' supports n_neighbors only")
        extra = {} if algorithm == "auto" else {"algorithm": algorithm}
        return radius_neighbors_graph(
            coords,
            radius=neighborhood_radius,
            mode="distance",
            include_self=False,
            n_jobs=n_jobs,
            **extra,
        )
    raise ValueError("Either n_neighbors or neighborhood_radius must be specified.")


def _pynndescent_graph(coords, n_neighbors, n_jobs, random_state):
    """Approximate kNN graph with pynndescent: ``n_neighbors`` other cells per cell.

    The query includes the cell itself; it is dropped where returned, otherwise the farthest
    candidate is dropped, so every cell keeps exactly ``n_neighbors`` neighbours (Hotspot drops
    the first column). Zero distances (identical coordinates) are kept as edges.
    """
    try:
        from pynndescent import NNDescent
    except ImportError as e:  # pragma: no cover
        raise ImportError("algorithm='pynndescent' requires the pynndescent package") from e
    if isinstance(random_state, np.random.Generator):
        random_state = int(random_state.integers(2**31 - 1))
    n_cells = coords.shape[0]
    index = NNDescent(
        coords,
        n_neighbors=n_neighbors + 1,
        metric="euclidean",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    ind, dist = index.neighbor_graph
    is_self = ind == np.arange(n_cells)[:, None]
    keep = ~is_self & (ind >= 0)
    keep[~is_self.any(axis=1), -1] = False
    rows = np.broadcast_to(np.arange(n_cells)[:, None], ind.shape)
    return csr_matrix(
        (dist[keep].astype(np.float64), (rows[keep], ind[keep])), shape=(n_cells, n_cells)
    )


def compute_neighbors_from_distances(
    adata: AnnData,
    distances_obsp_key: str = "distances",
    sample_key: str | None = None,
    verbose: bool | None = False,
) -> None:
    """
    Builds a neighborhood graph using a precomputed distance matrix.

    Parameters
    ----------
    adata : AnnData
        Annotated data object containing a full distance matrix in `obsp`.
    distances_obsp_key : str
        Key in `adata.obsp` with the full distance matrix.
    sample_key : str, optional
        Key in `adata.obs` to enforce neighbors only within samples.
    verbose : bool, optional (default: False)
        Whether to print progress and status messages.
    """
    if distances_obsp_key not in adata.obsp:
        raise ValueError(f"{distances_obsp_key} not found in adata.obsp")

    distances_raw = adata.obsp[distances_obsp_key]
    distances_raw = (
        csr_matrix(distances_raw) if isinstance(distances_raw, np.ndarray) else distances_raw
    )

    n_cells = adata.shape[0]
    distances_raw = csr_matrix(distances_raw)

    # Restrict by sample: keep each sample's diagonal block, assembled from COO triplets (a
    # lil_matrix fancy assignment with np.ix_ densified every block: O(n_sample^2) memory)
    if sample_key is not None:
        if verbose:
            print(f"Restricting graph within samples using '{sample_key}'...")
        adata.uns["sample_key"] = sample_key
        sample_arr = adata.obs[sample_key].to_numpy()
        rows_parts, cols_parts, data_parts = [], [], []
        for sample in tqdm(adata.obs[sample_key].unique(), desc="Samples"):
            idx = np.where(sample_arr == sample)[0]
            sub = distances_raw[idx, :][:, idx].tocoo()
            rows_parts.append(idx[sub.row])
            cols_parts.append(idx[sub.col])
            data_parts.append(sub.data)
        distances = csr_matrix(
            (
                np.concatenate(data_parts).astype(np.float64),  # lil_matrix default dtype
                (np.concatenate(rows_parts), np.concatenate(cols_parts)),
            ),
            shape=(n_cells, n_cells),
        )
        distances.sum_duplicates()
        distances.eliminate_zeros()  # as the lil_matrix assembly, which stored no zeros
    else:
        distances = distances_raw.copy()  # explicit zeros kept, as before

    if adata.uns.get("deconv_data", False) and "barcodes" in adata.obs:
        if verbose:
            print("Adding intra-spot connections...")
        spot_diameter = adata.uns["spot_diameter"]
        rows, cols = [], []
        for _barcode, inds in adata.obs.groupby("barcodes").indices.items():
            if len(inds) <= 1:
                continue
            i, j = np.meshgrid(inds, inds, indexing="ij")
            off = i != j
            rows.append(i[off])
            cols.append(j[off])
        if rows:
            # intra-spot pairs are set to spot_diameter / 2, overwriting any existing distance;
            # every other stored entry (explicit zeros included) is kept
            spot_rows, spot_cols = np.concatenate(rows), np.concatenate(cols)
            coo = distances.tocoo()
            spot_keys = spot_rows.astype(np.int64) * n_cells + spot_cols
            keep = ~np.isin(coo.row.astype(np.int64) * n_cells + coo.col, spot_keys)
            distances = csr_matrix(
                (
                    np.concatenate(
                        [coo.data[keep], np.full(len(spot_rows), spot_diameter / 2)]
                    ).astype(distances.dtype),
                    (
                        np.concatenate([coo.row[keep], spot_rows]),
                        np.concatenate([coo.col[keep], spot_cols]),
                    ),
                ),
                shape=(n_cells, n_cells),
            )
            distances.sum_duplicates()

    adata.obsp["distances"] = distances.tocsr()

    return


def compute_weights(
    adata: AnnData,
    weighted_graph: bool,
    neighborhood_factor: int,
) -> None:
    """Compute weights on neighbors using a Gaussian kernel and their distances.

    Parameters
    ----------
    adata : AnnData
        Annotated data object containing a full distance matrix in `obsp`.
    weighted_graph : bool
        Whether or not to create a weighted graph.
    neighborhood_factor : int
        Sets how quickly weights decay relative to the distances within the neighborhood.
        The weight for a cell with distance d decays as exp(-d^2/D) where D is the distance
        to the `n_neighbors`/`neighborhood_factor`-th neighbor.
    """
    if not weighted_graph:
        # Unweighted: weight 1 on every stored off-diagonal neighbour (zero distances included),
        # straight from the CSR structure.
        adata.obsp["weights"] = _unweighted_weights(adata.obsp["distances"])
        return

    # Load distance matrix (explicit zero distances = neighbours at identical coordinates are
    # kept, as in Hotspot) and remove diagonal entries
    d = csr_matrix(adata.obsp["distances"], copy=True)
    d.sum_duplicates()
    d = d.tocoo()
    i, j = d.row.astype(np.int64), d.col.astype(np.int64)
    distances = sparse.COO(coords=[i, j], data=d.data, shape=d.shape)
    non_diag_mask = i != j
    i, j, data = i[non_diag_mask], j[non_diag_mask], distances.data[non_diag_mask]
    distances = sparse.COO(coords=[i, j], data=data, shape=distances.shape)

    if not weighted_graph:
        # Unweighted: convert all non-zero distances to 1
        weights = sparse.COO(coords=[i, j], data=np.ones_like(data), shape=distances.shape)
        adata.obsp["weights"] = weights.tocsr()
        return

    # Weighted: Gaussian kernel
    n_cells = distances.shape[0]
    row_starts = np.searchsorted(i, np.arange(n_cells), side="left")
    row_ends = np.searchsorted(i, np.arange(n_cells) + 1, side="left")

    sigmas = np.ones(n_cells, dtype=float)
    for idx in range(n_cells):
        start, end = row_starts[idx], row_ends[idx]
        row_data = data[start:end]
        if row_data.size == 0:
            continue
        radius_idx = ceil(len(row_data) / neighborhood_factor) - 1
        sigmas[idx] = np.partition(row_data, radius_idx)[radius_idx]
    sigmas[sigmas == 0] = 1.0  # all reference neighbours at distance 0 (as in Hotspot)

    # Build exp(-d^2 / sigma^2) weights
    sigma_lookup = sigmas[i]  # map sigma per row
    gaussian_weights = np.exp(-1.0 * data**2 / sigma_lookup**2)

    weights = sparse.COO(coords=[i, j], data=gaussian_weights, shape=distances.shape)
    weights_csr = weights.tocsr()
    weights_norm = normalize(weights_csr, norm="l1", axis=1)

    adata.obsp["weights"] = weights_norm

    return


# In-process cache of make_weights_non_redundant(adata.obsp["weights"]), keyed by the identity of
# the weights matrix object and validated with a cheap fingerprint, so autocorrelation, pairwise
# correlation, module scores and CCC scoring fold the graph once instead of once per call/module.
# Nothing is written to the AnnData object.
_NON_REDUNDANT_CACHE: dict = {}


def _weights_fingerprint(weights):
    data = np.asarray(weights.data)
    return (
        type(weights).__name__,
        tuple(weights.shape),
        int(weights.nnz),
        float(np.sum(data)),
        float(np.sum(data * data)),
        int(np.sum(getattr(weights, "indices", np.zeros(0)), dtype=np.int64)),
    )


def get_non_redundant_weights(adata: AnnData):
    """``make_weights_non_redundant(adata.obsp["weights"])``, computed once per weights matrix.

    The result is cached in-process for as long as the same ``adata.obsp["weights"]`` object is
    alive and unchanged (shape, nnz and value/index checksums); replacing or modifying the weights
    recomputes it. Callers must not modify the returned matrix in place.
    """
    weights = adata.obsp["weights"]
    key = id(weights)
    fp = _weights_fingerprint(weights)
    hit = _NON_REDUNDANT_CACHE.get(key)
    if hit is not None:
        ref, cached_fp, w_nr = hit
        if ref() is weights and cached_fp == fp:
            return w_nr
    w_nr = make_weights_non_redundant(weights)
    try:
        ref = weakref.ref(weights, lambda _r, k=key: _NON_REDUNDANT_CACHE.pop(k, None))
    except TypeError:  # not weak-referenceable: don't cache
        return w_nr
    _NON_REDUNDANT_CACHE[key] = (ref, fp, w_nr)
    return w_nr


def _unweighted_weights(distances):
    """Unweighted graph from the distances CSR: weight 1 on every stored off-diagonal neighbour.

    Explicit zero distances (neighbours at identical coordinates) get an edge, as in Hotspot.
    Returns a ``csr_array`` with int64 indices.
    """
    d = csr_matrix(distances, copy=True)
    d.sum_duplicates()
    rows = np.repeat(np.arange(d.shape[0], dtype=np.int64), np.diff(d.indptr))
    keep = rows != d.indices
    indptr = np.concatenate(([0], np.cumsum(np.bincount(rows[keep], minlength=d.shape[0]))))
    return csr_array(
        (
            np.ones(int(keep.sum()), dtype=d.data.dtype),
            d.indices[keep].astype(np.int64),
            indptr.astype(np.int64),
        ),
        shape=d.shape,
    )


def make_weights_non_redundant(weights):
    """Collapse reciprocal weights into one triangle of the matrix.

    For every stored nonzero ``w[i, j]`` with ``i < j``: ``w[i, j] += w[j, i]`` and ``w[j, i]``
    is removed. Lower-triangle entries without a nonzero upper partner and the diagonal are kept;
    zeros are dropped. Computed with sparse algebra on the strict triangles (linear in nnz):
    ``U + (L^T * P) + (L - L * P^T) + diag`` with ``P`` the pattern of ``U``.
    """
    from scipy.sparse import diags as sp_diags
    from scipy.sparse import issparse
    from scipy.sparse import tril as sp_tril
    from scipy.sparse import triu as sp_triu

    w = csr_matrix(weights, copy=True) if not issparse(weights) else weights.tocsr(copy=True)
    w.sum_duplicates()
    w.eliminate_zeros()
    upper = sp_triu(w, k=1, format="csr")
    lower = sp_tril(w, k=-1, format="csr")
    pattern = upper.copy()
    pattern.data = np.ones_like(pattern.data)
    folded = upper + lower.T.tocsr().multiply(pattern)  # w_ij + w_ji on nonzero upper entries
    unpaired = lower - lower.multiply(pattern.T.tocsr())  # lower entries without upper partner
    out = (folded + unpaired + sp_diags(w.diagonal())).tocsr()
    out.sum_duplicates()
    out.eliminate_zeros()
    return out if type(out) is type(w) else type(w)(out)


def tree_neighbors_and_weights(adata, tree, n_neighbors, random_state=0):
    """Compute nearest neighbors and weights using distance along the tree object.

    Names of the leaves of the tree must match the columns in counts.

    Parameters
    ----------
    adata
        AnnData object.
    tree: ete3.TreeNode
        The root of the tree
    n_neighbors: int
        Number of neighbors to find
    random_state
        Seed (or generator) for the random tie-breaking in :func:`_knn`, for
        reproducible neighbor selection. Defaults to ``0``.
    """
    K = n_neighbors
    cell_labels = adata.obs_names
    rng = np.random.default_rng(random_state)

    all_leaves = []
    for x in tree:
        if x.is_leaf():
            all_leaves.append(x)

    all_neighbors = {}

    for leaf in tqdm(all_leaves):
        neighbors = _knn(leaf, K, rng)
        all_neighbors[leaf.name] = neighbors

    cell_ix = {c: i for i, c in enumerate(cell_labels)}

    knn_ix = lil_matrix((len(all_neighbors), len(all_neighbors)), dtype=np.int8)
    for cell in all_neighbors:
        row = cell_ix[cell]
        nn_ix = [cell_ix[x] for x in all_neighbors[cell]]
        knn_ix[row, nn_ix] = 1

    weights = knn_ix.tocsr()

    adata.obsp["weights"] = weights

    return


def _knn(leaf, K, rng):

    dists = _search(leaf, None, 0)
    dists = pd.Series(dists)
    dists = dists + rng.random(len(dists)) * 0.9  # to break ties randomly, reproducibly

    neighbors = dists.sort_values().index[0:K].tolist()

    return neighbors


def _search(current_node, previous_node, distance):

    if current_node.is_root():
        nodes_to_search = current_node.children
    else:
        nodes_to_search = current_node.children + [current_node.up]
    nodes_to_search = [x for x in nodes_to_search if x != previous_node]

    if len(nodes_to_search) == 0:
        return {current_node.name: distance}

    result = {}
    for new_node in nodes_to_search:
        res = _search(new_node, current_node, distance + 1)
        for k, v in res.items():
            result[k] = v

    return result

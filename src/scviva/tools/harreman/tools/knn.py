import hashlib
import logging
import time
import weakref
from math import ceil

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix, lil_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _gpu_neighbors(
    coords: np.ndarray,
    n_neighbors: int | None = None,
    neighborhood_radius: float | None = None,
):
    """GPU-accelerated exact (brute-force) neighbor graph via cuML.

    Returns a scipy csr_matrix of distances (kNN: ``n_neighbors + 1`` candidates per cell, the
    cell itself usually among them), or ``None`` if cupy/cuML is unavailable or the GPU call
    fails (no device, CUDA error, out of GPU memory, input rejected by cuML).
    """
    try:
        import cupy as cp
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

    # cupy's OutOfMemoryError subclasses MemoryError; CUDA errors subclass RuntimeError
    except (ImportError, RuntimeError, AttributeError, MemoryError, ValueError) as e:
        logger.debug("GPU neighbor search failed: %r", e)
        return None


def compute_knn_graph(
    adata: AnnData,
    compute_neighbors_on_key: str | None = None,
    distances_obsp_key: str | None = None,
    weighted_graph: bool | None = False,
    neighborhood_radius: float | None = None,
    n_neighbors: int | None = None,
    neighborhood_factor: int | None = 3,
    sample_key: str | None = None,
    tree=None,
    use_gpu: bool | None = None,
    verbose: bool | None = False,
    random_state: int | np.random.Generator | None = 0,
    n_jobs: int | None = None,
    algorithm: str = "auto",
    intra_spot_edges: bool = True,
):
    """Computes the neighbourhood graph on spatial coordinates or a latent embedding.

    Parameters
    ----------
    adata
        AnnData object.
    compute_neighbors_on_key
        Key in `adata.obsm` to compute neighbours on: spatial coordinates (e.g. ``"spatial"``) or a
        latent embedding for non-spatial data (e.g. ``"X_pca"`` or an scVI latent). If `None`,
        use the neighbours given by ``distances_obsp_key`` (or ``tree``). One of the three is
        required; a `ValueError` is raised otherwise.
    distances_obsp_key
        Distances encoding cell-cell similarities directly. Shape is (cells x cells). Input is key
        in `adata.obsp`; a missing key raises ``KeyError``. Used when ``compute_neighbors_on_key``
        is `None`. ``obsp["weights"]`` is only recomputed from a graph built in this call (from
        ``compute_neighbors_on_key`` or ``distances_obsp_key``), never from a pre-existing
        ``obsp["distances"]``.
    weighted_graph
        Whether or not to create a weighted graph.
    neighborhood_radius
        Neighborhood radius.
    n_neighbors
        Neighborhood size. Every cell gets exactly ``n_neighbors`` neighbours other than itself,
        also when more than ``n_neighbors + 1`` cells share its coordinates (the farthest
        candidate is then dropped).
    neighborhood_factor
        Used when creating a weighted graph. Sets how quickly weights decay relative to distances
        within the neighborhood. The weight for a cell with distance d decays as exp(-d^2/D), where
        D is the distance to the `n_neighbors`/`neighborhood_factor`-th neighbor.
    sample_key
        Key in `adata.obs`. If given, neighbours are searched within each sample only and the
        statistics centre counts per sample (for spatial sections from different samples or
        conditions). Leave ``None`` (default) for a latent embedding shared across samples,
        where cells of different samples should be able to be neighbours; any
        ``adata.uns["sample_key"]`` left by a previous call is then removed once the new graph
        is built (a call that raises leaves it in place).
    tree
        Root tree node, e.g. an ``ete3.Tree`` (``ete3`` does not import on Python >= 3.13). Any
        object with its node interface works: iteration over the leaves, ``is_leaf()``,
        ``is_root()``, ``children``, ``up`` and ``name``. Every leaf searches the whole tree,
        so the cost grows with the square of the number of cells.
    use_gpu
        Whether to use GPU acceleration via cuML (exact brute-force search), only with
        ``algorithm="auto"``. ``None`` (default) tries GPU and falls back to CPU automatically;
        ``False`` forces CPU; ``True`` raises if GPU fails or ``algorithm`` is not ``"auto"``.
    verbose
        Whether to print progress and status messages.
    random_state
        Seed (or generator) for the random tie-breaking in the tree-based KNN path (``tree``) and
        for ``algorithm="pynndescent"``, for reproducible neighbor selection. Defaults to ``0``.
    n_jobs
        Number of parallel jobs for the CPU neighbour search (scikit-learn and pynndescent);
        ``None`` means 1, ``-1`` all processors. Results do not depend on it. Ignored on the GPU.
    algorithm
        CPU neighbour search for ``compute_neighbors_on_key``: ``"auto"`` (default) uses an exact
        ball tree for coordinates with up to 3 dimensions (spatial data) and exact brute force
        above that (latent embeddings such as ``obsm["X_pca"]`` or an scVI latent, where trees
        are slow); ``"ball_tree"``, ``"kd_tree"`` and ``"brute"`` force an exact method;
        ``"pynndescent"`` uses approximate nearest neighbours (as Hotspot's
        ``approx_neighbors=True``), k-nearest only. Exact brute force is already fast on
        embeddings (177k cells, 50 PCs, k=30: 5.5 s vs 2.2 s), while pynndescent's recall drops
        with dimension (0.9994 on a 10-dim scVI latent, 0.906 on 50 PCs), so prefer ``"auto"``.
        Any value other than ``"auto"`` runs on the CPU.
    intra_spot_edges
        Deconvolved data only (``adata.uns["deconv_data"]`` with ``obs["barcodes"]``): connect the
        cell-type observations deconvolved from the same spot to each other, at distance
        ``spot_diameter / 2``. The neighbourhood between spots is always searched on the spots
        themselves (see :func:`compute_neighbors`), so ``n_neighbors`` counts neighbouring spots.

    Notes
    -----
    On deconvolved data the intra-spot edges link observations whose values were estimated from
    the same spot, so they are correlated by construction. Cell type-aware communication scores
    computed on such a graph should be tested with ``permutation="spot"`` (see
    :func:`~scviva.tools.harreman.tools.compute_ct_cell_communication`), which keeps the
    observations of a spot together; or the edges should be left out (``intra_spot_edges=False``).
    """
    start = time.time()

    if n_neighbors is None and neighborhood_radius is None:
        raise ValueError("Either 'n_neighbors' or 'neighborhood_radius' needs to be provided.")

    if tree is None and compute_neighbors_on_key is None and distances_obsp_key is None:
        raise ValueError(
            "Provide one of 'compute_neighbors_on_key', 'distances_obsp_key' or 'tree' to "
            "build the graph."
        )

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

    graph_built = False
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
            intra_spot_edges=intra_spot_edges,
        )
        graph_built = True
    elif distances_obsp_key is not None:
        if distances_obsp_key not in adata.obsp:
            raise KeyError(f"{distances_obsp_key!r} not found in adata.obsp")
        if verbose:
            print("Computing the neighborhood graph from distances...")
        compute_neighbors_from_distances(
            adata,
            distances_obsp_key,
            sample_key,
            verbose,
            intra_spot_edges=intra_spot_edges,
        )
        graph_built = True

    # Weights only from the graph built above: a stale obsp["distances"] (e.g. from
    # sc.pp.neighbors) must not overwrite the tree weights or be picked up silently.
    if graph_built:
        if verbose:
            print("Computing the weights...")
        compute_weights(
            adata,
            weighted_graph,
            neighborhood_factor,
        )

    if sample_key is None:
        # The statistics centre per sample whenever "sample_key" is in uns: drop a stale one,
        # only once the new graph is built (a call that raises leaves adata as it was).
        adata.uns.pop("sample_key", None)

    if verbose:
        print("Finished computing the KNN graph in %.3f seconds" % (time.time() - start))

    return


def compute_neighbors(
    adata: AnnData,
    compute_neighbors_on_key: str = None,
    n_neighbors: int | None = None,
    neighborhood_radius: float | None = None,
    sample_key: str | None = None,
    use_gpu: bool | None = None,
    verbose: bool | None = False,
    n_jobs: int | None = None,
    algorithm: str = "auto",
    random_state: int | np.random.Generator | None = 0,
    intra_spot_edges: bool = True,
) -> None:
    """Compute a nearest-neighbors graph using either radius-based or k-nearest neighbors.

    On deconvolved data (``adata.uns["deconv_data"]`` and ``obs["barcodes"]``, one observation per
    cell type and spot) the neighbours are searched among the spots (at the mean coordinates of
    their observations) and every edge between two spots connects all their observations. A
    search on the observations themselves would spend the ``n_neighbors`` slots on the
    observations of the same spot (distance 0), leaving fewer neighbouring spots for spots with
    more cell types.

    Parameters
    ----------
    adata : AnnData
        Annotated data object (AnnData).
    compute_neighbors_on_key : str
        Key in `adata.obsm` to compute neighbors on (e.g., spatial coordinates or PCA).
    n_neighbors : int, optional
        Number of nearest neighbors to compute (for kNN graph): exactly ``n_neighbors`` other
        cells per cell.
    neighborhood_radius : float, optional
        Radius to use for radius-based graph computation (in Euclidean space).
        Only used if `n_neighbors` is not provided.
    sample_key : str, optional
        Key in `adata.obs` indicating batch/sample identity.
        Ensures neighbors are only computed within each sample.
    use_gpu : bool, optional (default: None)
        GPU (cuML) search, only with ``algorithm="auto"``. ``None`` tries GPU and falls back to
        CPU; ``False`` forces CPU; ``True`` raises on failure or with another ``algorithm``.
    verbose : bool, optional (default: False)
        Whether to print progress and status messages.
    n_jobs : int, optional (default: None)
        Parallel jobs for the CPU (scikit-learn, pynndescent) neighbour search (``None`` = 1,
        ``-1`` = all).
    algorithm : str, optional (default: "auto")
        CPU search method, see :func:`compute_knn_graph`.
    random_state : int or numpy.random.Generator, optional (default: 0)
        Seed for ``algorithm="pynndescent"``.
    intra_spot_edges : bool, optional (default: True)
        Deconvolved data only: connect the observations of the same spot, at distance
        ``spot_diameter / 2``.
    """
    if compute_neighbors_on_key not in adata.obsm:
        raise ValueError(f"{compute_neighbors_on_key} not found in adata.obsm")
    if algorithm not in _ALGORITHMS:
        raise ValueError(f"algorithm must be one of {_ALGORITHMS}, got {algorithm!r}")
    if algorithm == "pynndescent" and n_neighbors is None:
        raise ValueError("algorithm='pynndescent' supports n_neighbors only")
    if use_gpu is True and algorithm != "auto":
        raise ValueError(f"use_gpu=True requires algorithm='auto', got {algorithm!r}")

    coords = np.asarray(adata.obsm[compute_neighbors_on_key])
    n_cells = adata.n_obs

    def _graph(c, label=""):
        return _neighbor_graph(
            c, n_neighbors, neighborhood_radius, algorithm, n_jobs, random_state, use_gpu, label
        )

    deconv = bool(adata.uns.get("deconv_data", False)) and "barcodes" in adata.obs
    if deconv:
        spot_codes, spot_coords, spot_samples = _spots_of_observations(
            adata.obs["barcodes"], coords, adata.obs[sample_key] if sample_key else None
        )
        if sample_key is not None:
            adata.uns["sample_key"] = sample_key
        if verbose:
            print(f"Searching neighbours among {len(spot_coords)} spots...")
        spot_graph = _block_graph(spot_coords, spot_samples, _graph, verbose)
        distances = _lift_spot_graph(spot_graph, spot_codes)
        adata.uns["intra_spot_edges"] = bool(intra_spot_edges)
        if intra_spot_edges:
            if verbose:
                print("Adding intra-spot connections...")
            distances = _set_intra_spot_distances(
                distances, adata.obs["barcodes"], adata.uns["spot_diameter"]
            )
        adata.obsp["distances"] = distances.tocsr()
        return

    if sample_key is not None:
        rows_parts, cols_parts, data_parts = [], [], []
        if verbose:
            print(f"Restricting graph within samples using '{sample_key}'...")
        adata.uns["sample_key"] = sample_key
        samples = adata.obs[sample_key].unique()
        for sample in tqdm(samples):
            sample_mask = adata.obs[sample_key] == sample
            sample_indices = np.where(sample_mask)[0]
            if len(sample_indices) == 0:
                continue
            dist = _graph(coords[sample_mask], f" (sample={sample})").tocoo()
            rows_parts.append(sample_indices[dist.row])
            cols_parts.append(sample_indices[dist.col])
            data_parts.append(dist.data)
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
        distances = _graph(coords)

    # Deconvolution-aware neighborhood
    if adata.uns.get("deconv_data", False):
        if verbose:
            print("Adding intra-spot connections...")
        distances = _set_intra_spot_distances(
            distances, adata.obs["barcodes"], adata.uns["spot_diameter"]
        )

    adata.obsp["distances"] = distances.tocsr()

    return


_ALGORITHMS = ("auto", "ball_tree", "kd_tree", "brute", "pynndescent")


def _neighbor_graph(
    coords, n_neighbors, neighborhood_radius, algorithm, n_jobs, random_state, use_gpu, label=""
):
    """Distances graph (CSR) for one set of coordinates, without self edges.

    Tries cuML first when ``use_gpu`` is not ``False`` and ``algorithm == "auto"`` (the GPU
    search is exact, like the CPU default; other algorithms and ``n_jobs`` are CPU-only), then
    falls back to the CPU search unless ``use_gpu is True``. kNN rows hold exactly
    ``n_neighbors`` entries (see :func:`_drop_self_edges`).
    """
    dist = None
    if use_gpu is not False and algorithm == "auto":
        dist = _gpu_neighbors(
            coords, n_neighbors=n_neighbors, neighborhood_radius=neighborhood_radius
        )
        if dist is None and use_gpu is True:
            raise RuntimeError(
                "GPU neighbor computation failed. Install cupy / cuML or set use_gpu=False."
            )
        if dist is not None:
            logger.debug("Using GPU (cuML) for neighbor graph%s.", label)
        else:
            logger.debug("GPU unavailable; falling back to sklearn%s.", label)
    if dist is None:
        dist = _cpu_neighbors(
            coords, n_neighbors, neighborhood_radius, algorithm, n_jobs, random_state
        )
    return _drop_self_edges(dist, n_neighbors)


def _drop_self_edges(dist, n_neighbors):
    """Remove self edges; for kNN keep each row's ``n_neighbors`` nearest other cells.

    Exact kNN queries return ``n_neighbors + 1`` candidates, normally the cell itself plus its
    neighbours. When more than ``n_neighbors + 1`` cells share coordinates the cell itself may
    not be among the (all zero-distance) candidates, so dropping the diagonal alone would leave
    ``n_neighbors + 1`` neighbours; the farthest candidate (ties: highest index) is dropped
    instead, as in :func:`_pynndescent_graph`. Explicit zero distances are kept as edges.
    """
    d = csr_matrix(dist)
    d.sum_duplicates()
    coo = d.tocoo()
    off = coo.row != coo.col
    row, col, data = coo.row[off], coo.col[off], coo.data[off]
    if n_neighbors is not None:
        # only rows left with more than n_neighbors entries need sorting (rare: coincident cells)
        over = np.bincount(row, minlength=d.shape[0])[row] > n_neighbors
        if over.any():
            r, c, v = row[over], col[over], data[over]
            order = np.lexsort((c, v, r))
            r, c, v = r[order], c[order], v[order]
            keep = np.arange(len(r)) - np.searchsorted(r, r, side="left") < n_neighbors
            row = np.concatenate([row[~over], r[keep]])
            col = np.concatenate([col[~over], c[keep]])
            data = np.concatenate([data[~over], v[keep]])
    return csr_matrix((data, (row, col)), shape=d.shape)


def _cpu_neighbors(coords, n_neighbors, neighborhood_radius, algorithm, n_jobs, random_state):
    """CPU neighbour graph (CSR, distances) for one set of coordinates.

    kNN graphs list each cell's ``n_neighbors + 1`` nearest candidates for exact methods (the
    cell itself is removed by :func:`_drop_self_edges`) and ``n_neighbors`` other cells for
    pynndescent; radius graphs exclude the cell. ``algorithm`` is validated by the caller.
    """
    coords = np.asarray(coords)
    n_dims = coords.shape[1] if coords.ndim == 2 else 1
    if n_neighbors is not None:
        if algorithm == "pynndescent":
            return _pynndescent_graph(coords, n_neighbors, n_jobs, random_state)
        method = algorithm if algorithm != "auto" else ("ball_tree" if n_dims <= 3 else "brute")
        nn = NearestNeighbors(n_neighbors=n_neighbors + 1, algorithm=method, n_jobs=n_jobs)
        return nn.fit(coords).kneighbors_graph(coords, mode="distance")
    if neighborhood_radius is not None:
        # The estimator, not sklearn.neighbors.radius_neighbors_graph, which takes no
        # `algorithm`; querying with X=None leaves each cell out of its own neighbours.
        nn = NearestNeighbors(radius=neighborhood_radius, algorithm=algorithm, n_jobs=n_jobs)
        return nn.fit(coords).radius_neighbors_graph(None, mode="distance")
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
    intra_spot_edges: bool = True,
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
    intra_spot_edges : bool, optional (default: True)
        Deconvolved data only: connect the observations of the same spot, at distance
        ``spot_diameter / 2``; ``False`` removes any stored distance between them.
    """
    if distances_obsp_key not in adata.obsp:
        raise ValueError(f"{distances_obsp_key} not found in adata.obsp")

    distances_raw = csr_matrix(adata.obsp[distances_obsp_key])
    n_cells = adata.shape[0]

    # Restrict by sample: keep each sample's diagonal block, assembled from COO triplets (a
    # lil_matrix fancy assignment with np.ix_ densified every block: O(n_sample^2) memory).
    # Explicit zero distances (neighbours at identical coordinates) are kept, as without
    # sample_key.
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
    else:
        distances = distances_raw.copy()  # explicit zeros kept

    if adata.uns.get("deconv_data", False) and "barcodes" in adata.obs:
        adata.uns["intra_spot_edges"] = bool(intra_spot_edges)
        if intra_spot_edges:
            if verbose:
                print("Adding intra-spot connections...")
            distances = _set_intra_spot_distances(
                distances, adata.obs["barcodes"], adata.uns["spot_diameter"]
            )
        else:
            distances = _drop_intra_spot_entries(distances, adata.obs["barcodes"])

    adata.obsp["distances"] = distances.tocsr()

    return


def _spots_of_observations(barcodes, coords, samples=None):
    """Spot code of every observation, and the coordinates (mean) and sample of every spot."""
    spot_codes, spot_names = pd.factorize(np.asarray(barcodes).astype(str))
    n_spots = len(spot_names)
    counts = np.bincount(spot_codes, minlength=n_spots).astype(np.float64)
    spot_coords = np.zeros((n_spots, coords.shape[1]), dtype=np.float64)
    np.add.at(spot_coords, spot_codes, coords)
    spot_coords /= counts[:, None]
    spot_samples = None
    if samples is not None:
        samples = np.asarray(samples)
        first = np.zeros(n_spots, dtype=np.int64)
        first[spot_codes[::-1]] = np.arange(len(spot_codes))[::-1]
        spot_samples = samples[first]
        if not np.array_equal(spot_samples[spot_codes], samples):
            raise ValueError("Every spot (obs['barcodes']) must belong to a single sample.")
    return spot_codes, spot_coords, spot_samples


def _block_graph(coords, samples, graph_fn, verbose=False):
    """Neighbour graph of ``coords``, searched within each sample when ``samples`` is given."""
    n = coords.shape[0]
    if samples is None:
        return csr_matrix(graph_fn(coords))
    rows_parts, cols_parts, data_parts = [], [], []
    for sample in tqdm(pd.unique(samples), disable=not verbose):
        idx = np.flatnonzero(samples == sample)
        dist = graph_fn(coords[idx], f" (sample={sample})").tocoo()
        rows_parts.append(idx[dist.row])
        cols_parts.append(idx[dist.col])
        data_parts.append(dist.data)
    out = csr_matrix(
        (np.concatenate(data_parts), (np.concatenate(rows_parts), np.concatenate(cols_parts))),
        shape=(n, n),
    )
    out.sum_duplicates()
    return out


def _lift_spot_graph(spot_graph, spot_codes):
    """Observation graph in which every spot edge connects all observations of the two spots.

    Distances are carried over exactly, explicit zeros (coincident spots) included: the lifted
    entries are indexed by edge id rather than multiplied as values.
    """
    n_obs, n_spots = len(spot_codes), spot_graph.shape[0]
    g = csr_matrix(spot_graph).tocoo()
    edge_id = csr_matrix(
        (np.arange(1, g.nnz + 1, dtype=np.int64), (g.row, g.col)), shape=(n_spots, n_spots)
    )
    member = csr_matrix(
        (np.ones(n_obs, dtype=np.int64), (np.arange(n_obs), spot_codes)), shape=(n_obs, n_spots)
    )
    lifted = (member @ edge_id @ member.T).tocsr()
    lifted.sort_indices()
    return csr_matrix(
        (g.data[lifted.data - 1].astype(np.float64), lifted.indices, lifted.indptr),
        shape=(n_obs, n_obs),
    )


def _drop_intra_spot_entries(distances, barcodes):
    """Remove every stored distance between two observations of the same spot."""
    codes = pd.factorize(np.asarray(barcodes).astype(str))[0]
    coo = csr_matrix(distances).tocoo()
    keep = codes[coo.row] != codes[coo.col]
    return csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=distances.shape)


def _set_intra_spot_distances(distances, barcodes, spot_diameter):
    """Set the distance of every pair of cells deconvolved from the same spot to spot_diameter/2.

    Intra-spot pairs overwrite any existing distance (they share the spot's coordinates, so a
    kNN distance between them carries no information beyond the spot radius); every other
    stored entry (explicit zeros included) is kept.
    """
    n_cells = distances.shape[0]
    rows, cols = [], []
    for _barcode, inds in pd.DataFrame({"b": np.asarray(barcodes)}).groupby("b").indices.items():
        if len(inds) <= 1:
            continue
        i, j = np.meshgrid(inds, inds, indexing="ij")
        off = i != j
        rows.append(i[off])
        cols.append(j[off])
    if not rows:
        return distances
    spot_rows, spot_cols = np.concatenate(rows), np.concatenate(cols)
    coo = csr_matrix(distances).tocoo()
    spot_keys = spot_rows.astype(np.int64) * n_cells + spot_cols
    keep = ~np.isin(coo.row.astype(np.int64) * n_cells + coo.col, spot_keys)
    out = csr_matrix(
        (
            np.concatenate([coo.data[keep], np.full(len(spot_rows), spot_diameter / 2)]).astype(
                distances.dtype
            ),
            (
                np.concatenate([coo.row[keep], spot_rows]),
                np.concatenate([coo.col[keep], spot_cols]),
            ),
        ),
        shape=(n_cells, n_cells),
    )
    out.sum_duplicates()
    return out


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
    # kept, as in Hotspot) and remove diagonal entries; COO triplets are row-sorted
    d = csr_matrix(adata.obsp["distances"], copy=True)
    d.sum_duplicates()
    d = d.tocoo()
    i, j = d.row.astype(np.int64), d.col.astype(np.int64)
    non_diag_mask = i != j
    i, j, data = i[non_diag_mask], j[non_diag_mask], d.data[non_diag_mask]

    # Weighted: Gaussian kernel
    n_cells = d.shape[0]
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

    weights_csr = csr_matrix((gaussian_weights, (i, j)), shape=d.shape)
    weights_norm = normalize(weights_csr, norm="l1", axis=1)

    adata.obsp["weights"] = weights_norm

    return


# In-process cache of make_weights_non_redundant(adata.obsp["weights"]), keyed by the identity of
# the weights matrix object and validated with a content hash, so autocorrelation, pairwise
# correlation, module scores and CCC scoring fold the graph once instead of once per call/module.
# Nothing is written to the AnnData object.
_NON_REDUNDANT_CACHE: dict = {}


def _weights_fingerprint(weights):
    """Shape, type and a blake2b digest of the stored arrays (order-sensitive, O(nnz))."""
    h = hashlib.blake2b(digest_size=16)
    arrays = (
        (weights.data, weights.indices, weights.indptr)
        if hasattr(weights, "indptr")
        else (np.asarray(weights),)
    )
    for arr in arrays:
        arr = np.ascontiguousarray(arr)
        h.update(arr.dtype.str.encode())
        h.update(arr.view(np.uint8) if arr.size else b"")
    return type(weights).__name__, tuple(weights.shape), h.digest()


def get_non_redundant_weights(adata: AnnData):
    """``make_weights_non_redundant(adata.obsp["weights"])``, computed once per weights matrix.

    The result is cached in-process for as long as the same ``adata.obsp["weights"]`` object is
    alive and its content is unchanged (shape, type and a hash of its ``data``, ``indices`` and
    ``indptr``); replacing the weights or modifying them in place recomputes it. The cached
    matrix is read-only (its arrays are not writeable): copy it before modifying.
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
    for arr in (w_nr.data, w_nr.indices, w_nr.indptr):
        arr.flags.writeable = False  # shared between callers
    _NON_REDUNDANT_CACHE[key] = (ref, fp, w_nr)
    return w_nr


def _unweighted_weights(distances):
    """Unweighted graph from the distances CSR: weight 1 on every stored off-diagonal neighbour.

    Explicit zero distances (neighbours at identical coordinates) get an edge, as in Hotspot.
    Returns a ``csr_matrix``, like the weighted and tree paths.
    """
    d = csr_matrix(distances, copy=True)
    d.sum_duplicates()
    rows = np.repeat(np.arange(d.shape[0], dtype=np.int64), np.diff(d.indptr))
    keep = rows != d.indices
    indptr = np.concatenate(([0], np.cumsum(np.bincount(rows[keep], minlength=d.shape[0]))))
    return csr_matrix(
        (
            np.ones(int(keep.sum()), dtype=d.data.dtype),
            d.indices[keep],
            indptr,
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

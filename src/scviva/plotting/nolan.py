"""Plots of NOLAN niches."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from anndata import AnnData
    from matplotlib.axes import Axes

__all__ = ["niche_composition", "niche_graph"]


def _get_categories(adata: AnnData, key: str) -> pd.Series:
    if key not in adata.obs:
        raise KeyError(f"{key!r} not found in `adata.obs`.")
    values = adata.obs[key].astype("category")
    return values.cat.remove_unused_categories()


def _get_colors(adata: AnnData, key: str, categories: pd.Index) -> dict:
    """Colors of scanpy for ``key`` if there are any, so that they match its spatial plots."""
    from matplotlib.colors import to_hex
    from scanpy.plotting import palettes

    stored = adata.uns.get(f"{key}_colors")
    column = adata.obs[key]
    if stored is not None and isinstance(column.dtype, pd.CategoricalDtype):
        if len(stored) >= len(column.cat.categories):
            colors = dict(zip(column.cat.categories, stored, strict=False))
            return {category: colors[category] for category in categories}
    if len(categories) <= 20:
        palette = palettes.default_20
    else:
        palette = palettes.default_102
    return {c: to_hex(palette[i % len(palette)]) for i, c in enumerate(categories)}


def niche_composition(
    adata: AnnData,
    category_key: str,
    *,
    niche_key: str = "nolan_niche",
    normalize: Literal["niche", "category"] = "niche",
    kind: Literal["heatmap", "bar"] = "heatmap",
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Plot what the niches consist of, or how abundant they are per slide or condition.

    Parameters
    ----------
    adata
        AnnData with niches.
    category_key
        Key in ``adata.obs`` of the categories, e.g. cell types, slides or conditions.
    niche_key
        Key in ``adata.obs`` of the niches.
    normalize
        ``"niche"`` shows the fraction of every category within each niche, e.g. its cell types.
        ``"category"`` shows the fraction of every niche within each category, e.g. the niche
        abundances of each slide.
    kind
        ``"heatmap"`` or stacked ``"bar"`` plot. Bars use the colors that scanpy stored in
        ``adata.uns`` for the same key, if any.
    ax
        Axes to plot into. ``None`` creates a figure.
    **kwargs
        Passed to :func:`seaborn.heatmap` or :meth:`pandas.DataFrame.plot`.

    Returns
    -------
    The axes.

    Examples
    --------
    >>> scviva.pl.nolan.niche_composition(adata, "cell_type")
    >>> scviva.pl.nolan.niche_composition(adata, "slide", normalize="category", kind="bar")
    """
    if normalize not in ("niche", "category"):
        raise ValueError("`normalize` must be 'niche' or 'category'.")
    if kind not in ("heatmap", "bar"):
        raise ValueError("`kind` must be 'heatmap' or 'bar'.")
    keys = (niche_key, category_key) if normalize == "niche" else (category_key, niche_key)
    rows, columns = (_get_categories(adata, key) for key in keys)
    fractions = pd.crosstab(rows, columns, normalize="index")

    if ax is None:
        n_rows, n_columns = fractions.shape
        if kind == "heatmap":
            figsize = (2 + 0.3 * n_columns, 1.5 + 0.3 * n_rows)
        else:
            figsize = (3 + 0.35 * n_rows, 4)
        _, ax = plt.subplots(figsize=figsize)
    if kind == "heatmap":
        import seaborn as sns

        options = {"cmap": "viridis", "vmin": 0, "cbar_kws": {"label": "Fraction"}} | kwargs
        sns.heatmap(fractions, ax=ax, xticklabels=True, yticklabels=True, **options)
        ax.tick_params(axis="y", labelrotation=0)
    else:
        colors = _get_colors(adata, keys[1], fractions.columns)
        options = {"width": 0.85, "color": [colors[c] for c in fractions.columns]} | kwargs
        fractions.plot.bar(stacked=True, ax=ax, **options)
        ax.set(ylabel="Fraction", ylim=(0, 1))
        ax.legend(
            title=keys[1],
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            frameon=False,
            ncols=1 + (len(fractions.columns) - 1) // 15,
        )
    ax.grid(False)
    return ax


def _contact_fractions(
    niches: pd.Series, xy: np.ndarray, groups: np.ndarray, n_neighbors: int
) -> np.ndarray:
    """Fraction of the contacts of each niche (row) with other niches that go to each niche."""
    from scipy.spatial import cKDTree

    n_niches = len(niches.cat.categories)
    codes = niches.cat.codes.to_numpy().astype(int)  # int8 overflows in `pairs`
    contacts = np.zeros((n_niches, n_niches))
    for group in pd.unique(groups):
        cells = np.flatnonzero(groups == group)
        k = min(n_neighbors + 1, len(cells))
        if k < 2:
            continue
        neighbors = cells[cKDTree(xy[cells]).query(xy[cells], k)[1][:, 1:]]
        pairs = codes[np.repeat(cells, k - 1)] * n_niches + codes[neighbors.ravel()]
        contacts += np.bincount(pairs, minlength=n_niches**2).reshape(n_niches, n_niches)
    contacts += contacts.T
    np.fill_diagonal(contacts, 0)
    return contacts / np.maximum(contacts.sum(1, keepdims=True), 1)


def niche_graph(
    adata: AnnData,
    *,
    niche_key: str = "nolan_niche",
    category_key: str | None = None,
    spatial_key: str | None = None,
    sample_key: str | None = None,
    n_neighbors: int = 6,
    min_fraction: float = 0.1,
    node_size: float = 1.0,
    ax: Axes | None = None,
) -> Axes:
    """Plot which niches touch each other in the tissue.

    Nodes are niches, with an area that grows with their number of cells. Two niches are
    connected if enough of the contacts of one of them with other niches go to the other, where
    the contacts of a cell are its nearest neighbors. Wider edges mean higher fractions. The
    positions of the nodes reflect these contacts, not the tissue.

    Parameters
    ----------
    adata
        AnnData with niches.
    niche_key
        Key in ``adata.obs`` of the niches.
    category_key
        Key in ``adata.obs`` of categories, e.g. cell types, whose fractions are drawn as pie
        charts. ``None`` draws every niche in its color.
    spatial_key
        Key in ``adata.obsm`` of the spatial coordinates. Defaults to the key used by
        :func:`~scviva.tools.nolan.find_niches`.
    sample_key
        Key in ``adata.obs`` of the slide of every cell; contacts never cross slides. Defaults
        to the key used by :func:`~scviva.tools.nolan.find_niches`.
    n_neighbors
        Number of nearest neighbors of every cell.
    min_fraction
        Minimum fraction of the contacts for an edge. Increase it for a sparser graph.
    node_size
        Scales the nodes.
    ax
        Axes to plot into. ``None`` creates a figure.

    Returns
    -------
    The axes.

    Examples
    --------
    >>> scviva.pl.nolan.niche_graph(adata, category_key="cell_type")
    """
    import networkx as nx
    from matplotlib.patches import Patch, Wedge
    from scipy.sparse.csgraph import shortest_path

    niches = _get_categories(adata, niche_key)
    if niches.isna().any():
        raise ValueError(f"`adata.obs[{niche_key!r}]` has missing values.")
    names = niches.cat.categories
    info = adata.uns.get(niche_key, {})
    spatial_key = spatial_key or info.get("spatial_key", "spatial")
    sample_key = sample_key or info.get("sample_key")
    if spatial_key not in adata.obsm:
        raise KeyError(f"{spatial_key!r} not found in `adata.obsm`.")
    if sample_key is None:
        groups = np.zeros(adata.n_obs, dtype=int)
    else:
        groups = _get_categories(adata, sample_key).cat.codes.to_numpy()

    fractions = _contact_fractions(
        niches, np.asarray(adata.obsm[spatial_key]), groups, n_neighbors
    )
    weights = np.maximum(fractions, fractions.T)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(names)))
    graph.add_weighted_edges_from(
        (int(i), int(j), weights[i, j])
        for i, j in zip(*np.triu_indices(len(names), 1), strict=True)
        if weights[i, j] > 0 and weights[i, j] >= min_fraction
    )
    distances = shortest_path(
        nx.to_scipy_sparse_array(graph).astype(bool).astype(float), directed=False
    )
    finite = distances[np.isfinite(distances)].max()
    distances[~np.isfinite(distances)] = finite + 1  # keeps unconnected niches close
    layout = nx.kamada_kawai_layout(
        graph, dist={i: dict(enumerate(row)) for i, row in enumerate(distances)}
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    for i, j, weight in graph.edges(data="weight"):
        ax.plot(*np.array([layout[i], layout[j]]).T, color="0.7", linewidth=8 * weight, zorder=1)

    if category_key is None:
        colors = _get_colors(adata, niche_key, names)
        slices = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    else:
        categories = _get_categories(adata, category_key)
        colors = _get_colors(adata, category_key, categories.cat.categories)
        slices = pd.crosstab(niches, categories, normalize="index").reindex(names, fill_value=0)
    sizes = niches.value_counts().reindex(names).to_numpy()
    radii = 0.12 * node_size * np.sqrt(sizes / sizes.max()).clip(0.3)
    for i, name in enumerate(names):
        x, y = layout[i]
        angle = 90.0
        for category, fraction in slices.loc[name].items():
            if fraction > 0:
                end = angle + 360 * fraction
                ax.add_patch(
                    Wedge((x, y), radii[i], angle, end, facecolor=colors[category], zorder=2)
                )
                angle = end
        ax.annotate(
            str(name),
            (x, y + radii[i]),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            zorder=3,
        )
    if category_key is not None:
        ax.legend(
            handles=[Patch(color=color, label=str(name)) for name, color in colors.items()],
            title=category_key,
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            frameon=False,
            ncols=1 + (len(colors) - 1) // 20,
        )
    ax.set_aspect("equal")
    ax.margins(0.1)
    ax.axis("off")
    return ax

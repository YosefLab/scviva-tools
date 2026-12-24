"""Neighbor graph from a lineage tree (``compute_knn_graph(tree=...)``).

The tree only needs the node interface of ``ete3.TreeNode`` used by the search (iteration over
the leaves, ``is_leaf``, ``is_root``, ``children``, ``up``, ``name``), so a minimal stand-in is
used: ``ete3`` itself does not import on Python >= 3.13.
"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scviva.tools.harreman.tools import knn


class Node:
    def __init__(self, name=None, children=()):
        self.name, self.children, self.up = name, list(children), None
        for child in self.children:
            child.up = self

    def is_leaf(self):
        return not self.children

    def is_root(self):
        return self.up is None

    def __iter__(self):  # leaves, as ete3
        if self.is_leaf():
            yield self
        for child in self.children:
            yield from child


def _balanced_tree(names):
    nodes = [Node(name) for name in names]
    while len(nodes) > 1:
        nodes = [Node(children=nodes[i : i + 2]) for i in range(0, len(nodes), 2)]
    return nodes[0]


def _adata(names):
    return ad.AnnData(X=np.ones((len(names), 2)), obs=pd.DataFrame(index=names))


def test_tree_neighbors_are_the_closest_leaves():
    names = [f"c{i}" for i in range(8)]
    adata = _adata(names[::-1])  # obs order differs from the leaf order
    knn.compute_knn_graph(adata, tree=_balanced_tree(names), n_neighbors=1)
    weights = pd.DataFrame(
        adata.obsp["weights"].toarray(), index=adata.obs_names, columns=adata.obs_names
    )
    for i, name in enumerate(names):
        sibling = names[i + 1] if i % 2 == 0 else names[i - 1]
        assert weights.loc[name].to_dict() == {n: int(n == sibling) for n in adata.obs_names}

    # 3 neighbors: the sibling and the two cousins (the other leaves are farther)
    knn.compute_knn_graph(adata, tree=_balanced_tree(names), n_neighbors=3)
    weights = pd.DataFrame(
        adata.obsp["weights"].toarray(), index=adata.obs_names, columns=adata.obs_names
    )
    assert set(weights.columns[weights.loc["c0"] == 1]) == {"c1", "c2", "c3"}
    assert set(weights.columns[weights.loc["c6"] == 1]) == {"c7", "c4", "c5"}
    assert (weights.sum(axis=1) == 3).all()


def test_tree_neighbors_are_reproducible_and_reject_weighted_graph():
    names = [f"c{i}" for i in range(16)]
    graphs = []
    for _ in range(2):
        adata = _adata(names)
        knn.compute_knn_graph(adata, tree=_balanced_tree(names), n_neighbors=2, random_state=0)
        graphs.append(adata.obsp["weights"].toarray())
    np.testing.assert_array_equal(graphs[0], graphs[1])  # ties among cousins are broken by seed

    with pytest.raises(ValueError, match="weighted_graph=True"):
        knn.compute_knn_graph(
            _adata(names), tree=_balanced_tree(names), n_neighbors=2, weighted_graph=True
        )

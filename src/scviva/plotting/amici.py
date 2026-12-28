"""Plots of the results of :class:`~scviva.external.AMICI`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes


def plot_sender_genes(
    ablation_scores: pd.DataFrame,
    receiver_type: str,
    n_top_genes: int = 5,
    significance_threshold: float = 0.05,
    segmentation_test: pd.DataFrame | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Dot plot of the genes that each sender cell type increases most in a receiver cell type.

    Parameters
    ----------
    ablation_scores
        Result of :meth:`~scviva.external.AMICI.get_neighbor_ablation_scores`.
    receiver_type
        Cell type of the receiver.
    n_top_genes
        Number of genes per sender cell type, among those with a significant contribution.
    significance_threshold
        Threshold on the adjusted p-values, and on ``p_max`` of ``segmentation_test``.
    segmentation_test
        Result of :meth:`~scviva.external.AMICI.get_segmentation_test`. If given, only genes that
        pass this test are selected.
    ax
        Matplotlib axes. If ``None``, a new figure is created.

    Returns
    -------
    Axes with senders as rows and genes as columns. The color is the contribution of the sender,
    the area of the dots the z-value. Only significant dots are drawn.
    """
    df = ablation_scores
    df = df[
        (df["receiver"] == receiver_type)
        & (df["sender"] != receiver_type)
        & (df["pval_adj"] < significance_threshold)
    ]
    candidates = df[df["contribution"] > 0]
    if segmentation_test is not None:
        passing = segmentation_test[segmentation_test["p_max"] < significance_threshold]
        candidates = candidates.merge(passing[["receiver", "sender", "gene"]])
    top = (
        candidates.sort_values("contribution", ascending=False)
        .groupby("sender", observed=True)
        .head(n_top_genes)
        .sort_values(["sender", "contribution"], ascending=[True, False])
    )
    if top.empty:
        raise ValueError(f"No significant genes for the receiver type {receiver_type!r}.")
    genes = list(dict.fromkeys(top["gene"]))
    senders = list(dict.fromkeys(top["sender"]))
    df = df[df["gene"].isin(genes) & df["sender"].isin(senders)]
    if segmentation_test is not None:
        # Negative contributions are not tested: transcripts of a sender cannot cause them.
        tested = df.merge(passing[["receiver", "sender", "gene"]], how="left", indicator=True)
        df = tested[(tested["_merge"] == "both") | (tested["contribution"] < 0)]

    own_figure = ax is None
    if own_figure:
        size = (2.5 + 0.28 * len(genes), 2 + 0.3 * len(senders))
        _, ax = plt.subplots(figsize=size, layout="constrained")
    limit = df["contribution"].abs().max()
    max_z = df["z_value"].max()
    dots = ax.scatter(
        [genes.index(gene) for gene in df["gene"]],
        [senders.index(sender) for sender in df["sender"]],
        s=120 * df["z_value"] / max_z,
        c=df["contribution"],
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        edgecolors="0.4",
        linewidths=0.4,
    )
    ax.set_xticks(range(len(genes)), genes, rotation=90)
    ax.set_yticks(range(len(senders)), senders)
    ax.set_xlim(-0.7, len(genes) - 0.3)
    ax.set_ylim(len(senders) - 0.3, -0.7)
    ax.set_ylabel("Sender")
    ax.set_title(f"Receiver: {receiver_type}")
    ax.figure.colorbar(dots, ax=ax, label="Contribution")
    for z_value in (max_z / 4, max_z / 2, max_z):
        ax.scatter([], [], s=120 * z_value / max_z, c="0.6", label=f"{z_value:.0f}")
    if own_figure:
        ax.figure.legend(title="z-value", loc="outside lower center", ncols=3)
    else:
        ax.legend(title="z-value")
    return ax


def plot_length_scales(length_scales: pd.DataFrame, ax: Axes | None = None) -> Axes:
    """Box plot of the length scales of each sender cell type and attention head.

    Parameters
    ----------
    length_scales
        Result of :meth:`~scviva.external.AMICI.get_length_scales`.
    ax
        Matplotlib axes. If ``None``, a new figure is created.

    Returns
    -------
    Axes with one box (quartiles; whiskers without outliers) per attention head and sender.
    """
    heads = np.unique(length_scales["head"])
    senders = np.unique(length_scales["sender"].astype(str))
    if ax is None:
        size = (2 + 0.2 * len(heads) * (len(senders) + 1), 3.5)
        _, ax = plt.subplots(figsize=size, layout="constrained")
    colors = plt.get_cmap("tab10" if len(senders) <= 10 else "tab20").colors
    width = 0.8 / len(senders)
    handles = []
    for i, sender in enumerate(senders):
        df = length_scales[length_scales["sender"] == sender]
        color = colors[i % len(colors)]
        boxes = ax.boxplot(
            [df.loc[df["head"] == head, "length_scale"] for head in heads],
            positions=np.arange(len(heads)) - 0.4 + width * (i + 0.5),
            widths=0.9 * width,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": color, "linewidth": 0.6},
            medianprops={"color": "black"},
            manage_ticks=False,
        )
        handles.append(boxes["boxes"][0])
    ax.set_xticks(range(len(heads)), heads)
    ax.set_xlabel("Attention head")
    ax.set_ylabel("Length scale")
    ax.legend(handles, senders, title="Sender", loc="upper left", bbox_to_anchor=(1, 1))
    return ax

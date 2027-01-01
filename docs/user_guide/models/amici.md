# AMICI

**AMICI** {cite:p}`Hong25` (Attention Mechanism Interpretation of Cell-cell Interactions; Python class {class}`~scviva.external.AMICI`) infers cell-cell interactions from single-cell resolved spatial transcriptomics data.

This is a reimplementation of AMICI, which can originally be found [here](https://github.com/azizilab/amici).

:::{admonition} Patent notice
AMICI is patent pending. Justin Hong, Khushi Desai, and Elham Azizi are inventors on a provisional patent application having U.S. Serial No. 63/884,704, filed on September 19, 2025, by The Trustees of Columbia University in the City of New York.
:::

The advantages of AMICI are:

-   It estimates the length scale of each interaction from the data.
-   It links a sender cell type to the genes it affects in a receiver cell type.
-   Attention heads separate interactions with different length scales or target genes.

The limitations of AMICI include:

-   It needs cell-type labels, and only models interactions between different cell types.
-   It is a predictive model: an association with the neighbors is not proof of an interaction. Transcripts assigned to the wrong cell by the segmentation can look like one.
-   Its results depend on the penalties on the attention and values, which should be tuned on held-out cells.

```{topic} Tutorials:

-   {doc}`/tutorials/amici_tutorial`
```

## Preliminaries

AMICI takes normalized, log-transformed expression $x_i$, a cell-type label $c_i$ and the spatial coordinates of each cell $i$. {meth}`~scviva.external.AMICI.setup_anndata` finds the `n_neighbors` nearest cells of _other_ cell types, $\mathcal{N}(i)$, and their distances $d_{ij}$.

## Model

The expression of a receiver cell is its cell-type mean $\mu_{c_i}$ plus a residual explained by its neighbors (senders):

```{math}
:nowrap: true

\begin{align}
 x_i \sim \mathcal{N}\left(\mu_{c_i} + W \, \mathrm{LayerNorm}\Big(q_i + O \sum_{j \in \mathcal{N}(i)} a_{ij} v_j\Big), I\right)
\end{align}
```

In each attention head, the query $q_i$ is computed from the cell type of the receiver, and the key $k_j$ and value $v_j$ from the expression of the sender. The attention is

```{math}
:nowrap: true

\begin{align}
 a_{ij} = \frac{\exp(s_{ij})}{\exp(s_0) + \sum_{l \in \mathcal{N}(i)} \exp(s_{il})}, \qquad
 s_{ij} = \frac{q_i^\top k_j}{\sqrt{D}} - \beta_{ij} d_{ij}
\end{align}
```

where $D$ is the dimension of the keys, the coefficient $\beta_{ij} > 0$ depends on the receiver's cell type and the sender's expression, and $s_0$ is the constant score of a dummy neighbor with a value of zero, which lets a cell ignore all its neighbors.

The loss is the Gaussian negative log-likelihood, plus an entropy penalty on the attention and an L1 penalty on the values. {class}`~scviva.external.amici.AttentionPenaltyMonitor` increases the entropy penalty during training.

## Tasks

### Interactions and target genes

{meth}`~scviva.external.AMICI.get_neighbor_ablation_scores` removes the senders of one cell type at a time and measures the change of the predicted expression. {meth}`~scviva.external.AMICI.get_interaction_matrix` counts the significant genes for each pair:

```
>>> scores = model.get_neighbor_ablation_scores()
>>> interactions = model.get_interaction_matrix(scores)
```

### Segmentation artifacts

Transcripts of a sender that are assigned to a bordering receiver look like a response of the receiver. {meth}`~scviva.external.AMICI.get_segmentation_test` tests whether receivers near a sender express a gene more than distant senders and distant receivers do. Keep the genes with a low `p_max`:

```
>>> segmentation_test = model.get_segmentation_test(scores)
>>> scviva.pl.amici.plot_sender_genes(scores, "Astro", segmentation_test=segmentation_test)
```

### Length scales

{meth}`~scviva.external.AMICI.get_length_scales` returns the distance at which the attention of a receiver cell type to each sender cell falls to a threshold:

```
>>> length_scales = model.get_length_scales("Astro", attention_threshold=0.1)
>>> scviva.pl.amici.plot_length_scales(length_scales)
```

### Attention

{meth}`~scviva.external.AMICI.get_attention_patterns` returns the attention of each cell to its neighbors, for each head:

```
>>> attention = model.get_attention_patterns()
```

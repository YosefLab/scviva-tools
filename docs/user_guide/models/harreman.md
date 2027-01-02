# Harreman

**Harreman** {cite:p}`Etxezarreta-Arrastoa25` (`scviva.tl.harreman`) is a framework for inferring metabolic exchanges and cell-cell communication in tissues using spatial transcriptomics data.

The advantages of Harreman include:

-   Inference of spatially-resolved metabolic gene programs using local autocorrelation.
-   Identification of cell-cell metabolic communication and ligand-receptor interactions using spatial proximity graphs.
-   Support for multiple spatial technologies (Visium, Slide-seq, and others).
-   Scalability to large spatial datasets.
-   Support for both parametric and non-parametric significance testing.

The limitations of Harreman include:

-   Requires coordinates in `adata.obsm` to build the neighbor graph: spatial coordinates for cell-cell communication; the Hotspot steps also accept a latent embedding (see Usage).
-   Cell communication inference requires a ligand-receptor or metabolite transporter database.

```{topic} Tutorials:

-   {doc}`/tutorials/Visium_colon_Harreman_pipeline`
```

```{topic} External links:

- [Harreman documentation](https://harreman.readthedocs.io)
- [Harreman GitHub](https://github.com/YosefLab/Harreman)
```

## Overview

Harreman operates in three main steps:

1.  **Graph construction** ({func}`~scviva.tl.harreman.tl.compute_knn_graph`): Builds a spatial proximity graph from cell coordinates, supporting both k-nearest neighbors and radius-based neighborhoods, with optional Gaussian kernel weighting. The Hotspot steps (local autocorrelation, pairwise correlation, modules) also run on non-spatial data: build the k-nearest-neighbor graph on a latent embedding such as `obsm["X_pca"]` or an scVI latent instead (see Usage).
2.  **Local autocorrelation** ({func}`~scviva.tl.harreman.hs.compute_local_autocorrelation`): Identifies spatially variable genes using the local autocorrelation statistic from the Hotspot algorithm (DeTomaso and Yosef, _Cell Systems_, 2021), supporting DANB, Bernoulli, and normal count models.
3.  **Cell communication** ({func}`~scviva.tl.harreman.tl.compute_cell_communication`, after loading the database with {func}`~scviva.tl.harreman.pp.extract_interaction_db` and building gene pairs with {func}`~scviva.tl.harreman.tl.compute_gene_pairs`): Infers spatially-resolved metabolic exchanges and ligand-receptor interactions between neighboring cells using HarremanDB and CellChatDB.

## Generative process

At the coarsest level, Harreman partitions the tissue into modules of different metabolic functions based on enzyme co-expression. In the next stage, Harreman formulates hypotheses about which metabolites are exchanged across the tissue or within each spatial zone. Finally, at a finer resolution, Harreman can also infer which specific cell subsets participate in the exchange of distinct metabolic activities within each zone.

For proteins composed of multiple subunits, Harreman computes either an arithmetic or geometric mean of the expression values of the corresponding genes:

```{math}
:nowrap: true

\begin{align}
    X_{ai} &= \frac{\sum_{l \in S_l} X_{a_li}}{|S_l|}; \quad X_{bj} = \frac{\sum_{r \in S_r} X_{b_rj}}{|S_r|}
\end{align}
```

### Test statistic 1: Spatial autocorrelation

Spatially variable genes are identified using the following autocorrelation statistic:

```{math}
:nowrap: true

\begin{align}
    H_{a} &= \sum_{i}\sum_{j} w_{ij}X_{ai}X_{aj}
\end{align}
```

where $w_{ij}$ represents the communication strength between neighboring cells, computed using a Gaussian kernel:

```{math}
:nowrap: true

\begin{align}
    \hat{w}_{ij} &= e^{-d_{ij}^2/\sigma_{i}^2}
\end{align}
```

Significance is assessed by converting $H_a$ to a Z-score and adjusting p-values using the Benjamini-Hochberg procedure.

### Test statistic 2: Spatial co-localization

Pairwise spatial correlation between genes is computed as:

```{math}
:nowrap: true

\begin{align}
    H_{ab} &= \sum_{i}\sum_{j} w_{ij} \left(X_{ai}X_{bj} + X_{bi}X_{aj}\right)
\end{align}
```

This statistic is used to group genes into spatial modules and to identify cell-type-agnostic metabolic exchange events.

### Test statistic 3: Metabolite autocorrelation

Gene-pair results are integrated at the metabolite level:

```{math}
:nowrap: true

\begin{align}
    H_{m} &= \sum_{a,b \in m} H_{ab}
\end{align}
```

where $m$ is a metabolite exchanged by genes $a$ and $b$.

## Usage

```python
from scviva import tl

harreman = tl.harreman

# 1. Build spatial KNN graph
harreman.tl.compute_knn_graph(adata, compute_neighbors_on_key="spatial", n_neighbors=10)

# 2. Identify spatially variable genes
harreman.hs.compute_local_autocorrelation(adata, model="danb")

# 3. Compute pairwise local correlation
harreman.hs.compute_local_correlation(adata)

# 4. Load the interaction database and build the gene pairs to test
harreman.pp.extract_interaction_db(adata, species="mouse", database="both")
harreman.tl.compute_gene_pairs(adata, ct_specific=False)

# 5. Infer cell-cell communication
harreman.tl.compute_cell_communication(adata, model="danb")
```

For non-spatial data (Hotspot on a latent embedding), build the graph on the embedding and
leave `sample_key` unset so that cells from different samples can be neighbors. `algorithm`
selects the neighbor search: the default `"auto"` is exact (a ball tree for 2-3 dimensional
coordinates, brute force for embeddings) and takes seconds for a few hundred thousand cells.
`"pynndescent"` is approximate, like Hotspot's `approx_neighbors=True`; it is only slightly
faster there and can miss neighbors on higher-dimensional embeddings (about 9% of them on 50
PCs of 177k cells, with default settings), so use it only when the exact search is too slow.

```python
harreman.tl.compute_knn_graph(adata, compute_neighbors_on_key="X_scVI", n_neighbors=30)
harreman.hs.compute_local_autocorrelation(adata, layer_key="counts", model="danb")
harreman.hs.compute_local_correlation(adata)
harreman.hs.create_modules(adata)
```

### Genes imputed by gimVI

Database genes missing from a targeted spatial panel can be imputed from scRNA-seq with
{class}`~scviva.model.GIMVI`. Test them on posterior draws, not on a single imputed value:
imputed genes are smooth functions of the latent, so one value understates their uncertainty.
On MERFISH colon data with database genes held out and imputed, the expected counts called
many false gene pairs (cell type-aware: a false-positive rate of 0.17 among pairs that were
null with the measured genes), while 10 count draws combined with Rubin's rules kept it at 0.03,
with precision 0.73 instead of 0.44 and recall 0.40 instead of 0.76. Imputed genes mostly
reflect the cell-type composition of the neighbourhood.

```python
# measured genes keep their counts; imputed genes: expected counts in X, draws in layers
adata_imp = gimvi_model.to_harreman(species="mouse", database="both", n_samples=10)
# same as harreman.pp.setup_adata_from_gimvi(adata_spatial, gimvi_model, ...)
harreman.pp.extract_interaction_db(adata_imp, species="mouse", database="both")
harreman.tl.compute_knn_graph(adata_imp, compute_neighbors_on_key="spatial", n_neighbors=10)
harreman.tl.compute_gene_pairs(adata_imp, ct_specific=False)
harreman.tl.compute_cell_communication_posterior(adata_imp, model="danb", test="both")
```

## API

Please see {mod}`scviva.tl.harreman` and {mod}`scviva.pl.harreman` for the full API reference.

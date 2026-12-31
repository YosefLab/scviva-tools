# NOLAN

**NOLAN** (`scviva.tl.nolan`) finds spatial niches: regions of tissue with the same cellular neighborhood. It takes a per-cell (or per-spot) representation that all slides share, such as an scVI embedding, and the spatial coordinates.

The advantages of NOLAN include:

-   One model labels all slides, so niches are shared rather than slide-specific, and new slides can be labeled with a fitted model.
-   No neural network is trained. It works with any shared representation: scVI, resolVI or scVIVA embeddings, or DestVI cell type proportions for spots.
-   Neighborhood sizes are derived from the cell spacing by default, so they adapt to the coordinate units.
-   Fits are deterministic, and the agreement between the starts shows how stable the niches are.

The limitations of NOLAN include:

-   It does not correct batch effects. The representation must be fitted on all slides together.
-   The number of niches must be chosen.
-   The niche probabilities are normalized mixture assignments, not calibrated confidences.

```{topic} Tutorials:

-   {doc}`/tutorials/NOLAN_tutorial`
-   {doc}`/tutorials/NOLAN_downstream_tutorial`
```

```{topic} External links:

-   [NicheExplorer GitHub](https://github.com/artemy-bakulin/NicheExplorer)
```

## Overview

1.  **Neighborhood descriptor.** The representation is standardized and averaged over three nested disks around every cell, with radii $r_1 < r_2 < r_3$ and the cell included, which gives the means $m_1, m_2, m_3$. The descriptor $[m_3,\; m_1 - m_2,\; m_2 - m_3,\; m_1,\; m_2]$ holds the wide context, the contrasts between consecutive disks, and the near means. It is standardized and reduced with PCA. Neighborhoods never cross slides.
2.  **Spatial programs.** ICA of the outer-disk means $m_3$ yields programs, which are ranked by Moran's I × split-half reliability × $\log(1 + |\text{excess kurtosis}|)$. The top 4 are kept.
3.  **Mixture.** A Gaussian mixture is fitted on both blocks. Each block has one covariance shared by all niches, and the log-likelihood of the ICA block has weight `ica_weight` (0.6).
4.  **Choice of the start.** The mixture is fitted from 34 k-means starts. The _medoid_ start is kept, i.e. the one with the highest mean adjusted Rand index (ARI) to the others.

## Usage

```python
import scviva

model = scviva.tl.nolan.find_niches(
    adata,  # all slides in one object
    n_components=10,
    use_rep="X_scVI",  # shared embedding in adata.obsm
    spatial_key="spatial",  # coordinates in adata.obsm, same units on every slide
    sample_key="slide",  # neighborhoods never cross slides
)
adata.obs["nolan_niche"]
adata.uns["nolan_niche"]["start_agreement"]
```

If `adata` holds several slides, always pass `sample_key`: without it, all cells are treated as one slide.

Label new slides with the fitted niches. The new cells need the same representation, e.g. from the scVI model of the fitted slides:

```python
scviva.tl.nolan.predict_niches(new_adata, model)
```

Pass complete slides: a subset of the cells changes the neighborhoods. The fitted radii are kept; pass `radius` if the coordinates are in other units. Transfer across gene panels or technologies has not been shown.

### From a trained model

resolVI, scVIVA, DestVI and Stereoscope models run NOLAN on their own representation, so it need not be stored in `adata.obsm` first:

```python
nolan_model = resolvi_model.find_niches(
    n_components=10, spatial_key="X_spatial", sample_key="slide"
)
resolvi_model.plot_niche_composition("cell_type")
```

To label new slides, map them into the model first, e.g. for resolVI:

```python
ResolVI = scviva.model.ResolVI
ResolVI.prepare_query_anndata(new_adata, resolvi_model)
ResolVI.setup_anndata(new_adata, batch_key="batch")  # same arguments as for the first model
query_model = ResolVI.load_query_data(new_adata, resolvi_model)
query_model.train()
query_model.predict_niches(new_adata, nolan_model)
```

resolVI and scVIVA use their latent space, DestVI and Stereoscope the cell type proportions (at least 4 cell types, the minimum number of dimensions of NOLAN). Other arguments, such as `radius`, are passed on. The representation is kept in `adata.obsm["nolan_niche_rep"]`. `predict_niches` is not available for DestVI and Stereoscope, because their proportions are only defined for the spots they were trained on: train them on all slides and call `find_niches`.

NOLAN models are saved with `model.save("nolan.joblib")` and loaded with `scviva.tl.Nolan.load("nolan.joblib")`. Load only files you trust, since joblib files can execute code.

For a SpatialData object, pass its table, e.g. `find_niches(sdata["table"], ...)`; the niches are written to the table. The coordinates must be in `obsm` of the table.

## Plots

```python
import scanpy as sc

# Niches in the tissue; the y-axis points downwards, like in an image
sc.pl.spatial(adata, color="nolan_niche", spot_size=30)
# Cell types of every niche
scviva.pl.nolan.niche_composition(adata, "cell_type")
# Abundance of the niches in every slide
scviva.pl.nolan.niche_composition(adata, "slide", normalize="category", kind="bar")
# Niches that touch each other, as pie charts of their cell types
scviva.pl.nolan.niche_graph(adata, category_key="cell_type")
```

`spot_size` is the diameter of the drawn cells, in coordinate units.

## Choosing parameters

| Parameter           | Default            | Guidance                                                                                                                                                                         |
| ------------------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `n_components`      | required           | Number of niches. If a small niche you expect merges into a neighbor, increase it.                                                                                               |
| `radius`            | `"auto"`           | `"auto"` uses `spacing_multiples` × the median nearest-neighbor distance. A number sets the outer radius in coordinate units, and a `{slide: radius}` mapping sets it per slide. |
| `spacing_multiples` | `(10.6, 3.8, 1.3)` | Outer to inner radius, in cell spacings. Use smaller multiples for spots that pool several cells, larger ones for broad anatomy.                                                 |
| `n_pca`             | 64                 | Capped at 5 × the embedding dimensions. Use fewer (e.g. 8) for a few coarse niches.                                                                                              |
| `ica_weight`        | 0.6                | Weight of the 4 ICA programs relative to the PCA block.                                                                                                                          |
| `selection`         | `"medoid"`         | `"objective"` keeps the start with the highest likelihood instead.                                                                                                               |

The authors of NOLAN used these settings in their benchmark, where they were chosen retrospectively on the same tissues:

| Data                                     | `spacing_multiples` | `n_pca` | Niches |
| ---------------------------------------- | ------------------- | ------- | ------ |
| Human lymph node, CosMx                  | (10.6, 3.8, 1.3)    | 8       | 5      |
| Human DLPFC, Visium (DestVI proportions) | (4, 2, 1)           | 64      | 7      |
| Mouse brain, MERFISH, 5 sections         | (12, 6, 3)          | 64      | 50     |

`start_agreement` is the mean pairwise ARI between the starts. It was 0.70–0.76 in that benchmark. Much lower values mean that the niches depend on the start: try fewer niches or other radii.

The mixture is fitted on a CUDA GPU if there is one, else on the CPU. Apple GPUs (MPS) are not used because they lack float64.

## Relationship to NicheExplorer

`scviva.tools.nolan` is a port of the default (`"radial"`) recipe of the `nolan` package 0.3.0 with an added AnnData interface. The earlier `recipe="retained"` and the neural model of the legacy branch are not included, and models saved with the `nolan` package cannot be loaded.

## API

Please see {func}`scviva.tools.nolan.find_niches`, {func}`scviva.tools.nolan.predict_niches` and {class}`scviva.tools.nolan.Nolan` for the full API reference.

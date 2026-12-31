# Spatial Transcriptomics Methods

## Technology overview

Spatial transcriptomics (ST) measures gene expression while preserving the spatial position of
cells or spots within the tissue. Key platforms include:

| Platform          | Resolution                | Typical use case       |
| ----------------- | ------------------------- | ---------------------- |
| Visium (10x)      | Multi-cell spots (~55 µm) | Whole-tissue profiling |
| Xenium / MERSCOPE | Single-cell resolved      | High-plex FISH         |
| Slide-seq         | Near single-cell          | Broad coverage         |

## Key challenges

- **Spot deconvolution** (Visium): multiple cell types per spot → DestVI.
- **Segmentation noise** (resolved ST): transcript assignment errors → ResolVI.
- **Niche modelling**: capturing cellular microenvironment effects → scVIVA.

## Neighbour graphs

Spatial neighbour graphs encode tissue topology. ResolVI and scVIVA use the nearest cells of
each cell, found by {func}`scviva.utils.spatial_knn` with scikit-learn (CPU) or RAPIDS (GPU).
Neighbours never cross samples if the sample of each cell is given.

- **ResolVI** computes them in `setup_anndata()`, within each `batch_key`. To choose them yourself,
  for example if a batch holds several slides, call `compute_neighbors()` first:

    ```python
    ResolVI.compute_neighbors(adata, spatial_key="spatial", n_neighs=10, sample_key="slide")
    ResolVI.setup_anndata(adata, batch_key="batch")
    ```

    They are stored in `adata.obsm` as `index_neighbor` and `distance_neighbor` (squared distances).
- **scVIVA** computes them in `SCVIVA.preprocessing_anndata()`, within each `sample_key`, together
  with the niche composition and expression. They are stored as `niche_indexes` and
  `niche_distances` (distances, not squared).

## SpatialData integration

All models support [SpatialData](https://spatialdata.scverse.org) objects via
`setup_spatialdata()` and `from_spatialdata()`. Arguments of `setup_anndata()` are passed to
`from_spatialdata()` as `setup_kwargs`:

```python
model = scviva.model.ResolVI.from_spatialdata(
    sdata, region="section_1", setup_kwargs={"layer": "counts"}
)
```

With `region`, the model holds a copy of the cells of that region (`model.adata`).

# Downstream Analysis

## Latent space

Extract the latent representation and store it in `adata.obsm`:

```python
adata.obsm["X_scviva"] = model.get_latent_representation()
```

Use RAPIDS for GPU-accelerated downstream analysis:

```python
z = model.get_latent_representation(backend="rapids")  # returns cupy array
```

## Clustering

Apply standard scanpy clustering to the latent space:

```python
import scanpy as sc

sc.pp.neighbors(adata, use_rep="X_scviva")
sc.tl.leiden(adata)
sc.pl.embedding(adata, basis="spatial", color="leiden")
```

## Deconvolution (DestVI)

```python
proportions = model.get_proportions()   # DataFrame (n_spots × n_celltypes)
model.plot_cell_type_map(cell_type="Neuron")
```

## Signatures and cell communication (VISION, Harreman)

DestVI, resolVI and gimVI prepare their output for these tools. The methods return a new AnnData:

```python
vdata = resolvi_model.to_vision()               # counts corrected for spillover
vdata = destvi_model.to_vision("spatial")       # one observation per spot and cell type
hdata = destvi_model.to_harreman("spatial")     # deconvolved counts with posterior draws
hdata = gimvi_model.to_harreman(species="mouse", database="both")  # imputed genes, posterior draws
```

See {doc}`/user_guide/models/vision` and {doc}`/user_guide/models/harreman`. To use Harreman with
resolVI or scVIVA, pass the model to the analysis: `HarremanAnalysis(adata, model=model)`.

## Niche prediction (scVIVA)

```python
ct_composition = model.predict_neighborhood()      # (n_cells, n_celltypes)
niche_activation = model.predict_niche_activation()  # (n_cells, n_niches)
```

## Differential expression

```python
de = model.differential_expression(groupby="cell_type", mode="change")
de[de["is_de_fdr_0.05"]].head(20)
```

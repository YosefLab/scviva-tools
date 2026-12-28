# Naming clusters and niches with an LLM (LAMBDA)

The models of scviva-tools return embeddings, corrected expression, cell-type proportions and niche
compositions. Clustering them gives numbered clusters and niches; what these _are_ is a separate
question. [LAMBDA](https://github.com/YosefLab/scLAMBDA) (Bakulin et al., Yosef Lab) uses a large
language model to answer it: it names cell types for expression clusters and anatomical regions for
spatial niches in an `.h5ad` file. The LLM proposes an identity and has to support it with
measurements that it requests (differential expression, cell-type composition, images of the
section); a second LLM pass reviews the evidence before a label is recorded.

LAMBDA is a separate, optional package. scviva-tools does not import it: the two exchange an
`.h5ad` file and a table of labels, so they can run in different environments.

| Output of scviva-tools                                          | LAMBDA names                | Pass it as                              |
| --------------------------------------------------------------- | --------------------------- | --------------------------------------- |
| {class}`~scviva.model.SCVIVA` niche composition, clustered      | spatial niches              | niche column, with the cell-type column |
| {class}`~scviva.model.DestVI` proportions, clustered            | spatial niches (spots)      | niche column, with the dominant type    |
| {class}`~scviva.model.ResolVI` latent space or predicted labels | cell types                  | cluster column and embedding            |
| {class}`~scviva.model.SCVIVA` latent space, clustered           | cell types and their states | cluster column and embedding            |

## Tutorials

Two tutorials include an optional LAMBDA section, which prepares the input file, gives the request for
Claude Code and joins the labels back to the data:

- **Spatial niches:** [Naming the niches with LAMBDA](../../tutorials/scVIVA_tutorial.ipynb#naming-the-niches-with-lambda-optional) in the scVIVA tutorial (human breast
  cancer, 10x Xenium).
- **Cell types:** [Naming clusters with LAMBDA](../../tutorials/resolVI_tutorial.ipynb#naming-clusters-with-lambda-optional) in the resolVI tutorial (mouse brain, 10x
  Xenium).

## Installation

LAMBDA requires Python 3.10 to 3.12, while scviva-tools supports 3.12 to 3.14. It is not on PyPI
and is installed from GitHub.

**In its own environment (recommended).** This works whatever the Python version of your
scviva-tools environment, and is enough to use LAMBDA from Claude Code or the command line:

```bash
uv tool install --python 3.12 "sclambda[anthropic,excel] @ git+https://github.com/YosefLab/scLAMBDA"
lambdakit doctor  # check the environment
```

**Next to scviva-tools (Python 3.12 only)**, to call its Python API from the same session:

```bash
pip install scviva-tools "sclambda[anthropic,excel] @ git+https://github.com/YosefLab/scLAMBDA"
```

Replace `anthropic` with `openai` or `google` for another provider. From a checkout of scviva-tools,
the `lambda` dependency group installs the version that our tests run against (needs pip 25.1 or
later):

```bash
pip install -e . --group lambda
```

It is a dependency group and not an extra such as `scviva-tools[spatial]`, because PyPI does not
accept extras that point to a git repository. On Python 3.13 and later the group installs nothing.

### Claude Code plugin

LAMBDA ships its skills as a Claude Code plugin. Claude does the reasoning in your session, so a Claude
subscription is enough: **no API key is needed**, and runs count towards the limits of your plan. Only
the Python API calls a provider directly and needs a key. Print the plugin directory:

```bash
lambdakit plugin-path
```

Then, in Claude Code:

```text
/plugin marketplace add <directory printed by lambdakit plugin-path>
/plugin install lambda-annotate@lambda-annotate
```

```{note}
The plugin includes a hook that approves its own `lambdakit` commands, so that a run does not stop
at every measurement. Commands that delete files still ask. See the
[LAMBDA documentation](https://github.com/YosefLab/scLAMBDA/blob/main/docs/skill-workflow.md#permission-prompts)
to turn it off.
```

## Prepare the data

LAMBDA needs gene symbols in `var_names` (or in a column of `var`), a column with the clusters or
niches, and, for niches, 2-D coordinates in `obsm`. Raw counts in `X` are best; scviva-tools usually
keeps them in a layer. For example, with the niche composition that scVIVA computes:

```python
import anndata as ad
from sklearn.cluster import KMeans

# after SCVIVA.preprocessing_anndata(adata, ...)
niches = KMeans(n_clusters=8, n_init=3, random_state=0).fit_predict(adata.obsm["niche_composition"])
adata.obs["niche"] = [f"niche_{i}" for i in niches]

ad.AnnData(
    X=adata.layers["counts"],
    obs=adata.obs[["niche", "cell_type", "sample"]],
    var=adata.var[[]],
    obsm={"spatial": adata.obsm["spatial"], "X_scVIVA": adata.obsm["X_scVIVA"]},
).write_h5ad("niches.h5ad")
```

For DestVI, the proportions give both columns:

```python
proportions = st_model.get_proportions()
st_adata.obs["dominant_cell_type"] = proportions.idxmax(axis=1).astype("category")
niches = KMeans(n_clusters=8, n_init=3, random_state=0).fit_predict(proportions)
```

## Annotate

### From Claude Code

Open Claude Code next to the file and describe the data:

> Name the spatial niches in `niches.h5ad`. Coordinates are in `spatial`, cell types in `cell_type`,
> niches in `niche`, sections in `sample`. Human breast cancer, 10x Xenium. Export the labels to
> `niches.csv`.

> Annotate the cell types in `cells.h5ad`. Clusters are in `leiden`, the embedding is `X_resolVI`.
> Mouse brain, coronal section. Export the labels to `cells.csv`.

An interrupted run resumes from its run directory (`.lambda/<run>`).

### From Python

```python
from sclambda.main import Lambda

lam = Lambda("niches.h5ad", provider="anthropic")  # needs ANTHROPIC_API_KEY, billed per token
lam.annotate(
    pipeline="annotate_spatial",
    obs_columns="niche",
    cell_type_col="cell_type",
    spatial_key="spatial",
    slice_key="sample",
    organism="human",
    tissue="breast cancer, 10x Xenium",
    spatial_comparison_review=True,
    flip_spatial_y=False,
)
lam.get_annotations()  # {niche: label}
```

For cell types:

```python
lam = Lambda("cells.h5ad", provider="anthropic", embedding_key="X_resolVI")
lam.annotate(obs_columns="leiden", organism="mouse", tissue="brain, coronal section", use_dossier=True)
```

The [LAMBDA README](https://github.com/YosefLab/scLAMBDA#readme) and
[PARAMETERS.md](https://github.com/YosefLab/scLAMBDA/blob/main/PARAMETERS.md) describe all options.

## Read the labels back

The table exported from Claude Code or with `lambdakit export --run RUN --csv niches.csv` has one
row per cell:

```python
import pandas as pd

labels = pd.read_csv("niches.csv", index_col=0)
labels.index = labels.index.astype(str)
adata.obs["niche_name"] = labels["cell_type_L1"].reindex(adata.obs_names).astype("category")
```

`cell_type_L1` holds the label (also for niches), `original_cluster` your cluster name (this column is
left out when the names are plain numbers, as from Leiden clustering; `L1` then holds them),
`assessment_status_L1` whether the evidence singled out one identity (`resolved`) or a close
alternative remains (`best_effort`), and `uncertainty_L1` what is left open.

## Before you rely on the labels

- **They are hypotheses.** An LLM proposed them from the evidence it recorded. Read the
  justification and the alternatives, above all for `best_effort` labels, and check key markers.
- **Avoid circular evidence.** Niches clustered from cell-type composition differ in composition by
  construction. Expression and position are the independent evidence for their names.
- **Data leaves your machine.** The statistics are computed locally, but expression tables, cell-type
  compositions, images of the section and your description of the data are sent to the LLM provider.
  In spatial runs LAMBDA can also query public literature and gene-name databases. Check that this is
  allowed for your data.
- **Cost grows with the number of clusters**, each of which takes several LLM calls. Start with a
  coarse clustering. `lambdakit usage --run RUN` reports the tokens spent.

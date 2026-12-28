# scviva-tools

**scviva-tools** is a spatial transcriptomics analysis toolkit built on top of [scvi-tools](https://scvi-tools.org). It brings
these models and tools together:

- <span class="usage-key usage-green"></span> **Denoising and niche modeling:** [ResolVI](user_guide/models/resolvi.md) corrects noise and segmentation errors; [scVIVA](user_guide/models/scviva.md) models cells together with their niche.
- <span class="usage-key usage-red"></span> **Cell-type deconvolution and mapping:** [DestVI](user_guide/models/destvi.md) estimates cell-type proportions and the variation within each type; [Stereoscope](user_guide/models/stereoscope.md) estimates cell-type proportions; [Tangram](user_guide/models/tangram.md) maps single cells to locations.
- <span class="usage-key usage-orange"></span> **Integration and imputation:** [gimVI](user_guide/models/gimvi.md) imputes genes missing from the spatial panel; [DiagVI](user_guide/models/diagvi.md) integrates unpaired modalities, including proteomics.
- <span class="usage-key usage-purple"></span> **Communication and gene programs:** [Harreman](user_guide/models/harreman.md) infers metabolic exchange and cell-cell communication; [VISION](user_guide/models/vision.md) scores gene signatures.
- <span class="usage-key usage-blue"></span> **Niche and cell-type annotation:** [LAMBDA](user_guide/use_cases/lambda_annotation.md) names cell types and spatial niches with an LLM.

```{toctree}
:caption: Getting started
:hidden: true
:maxdepth: 1

installation
```

```{toctree}
:caption: Guides
:hidden: true
:maxdepth: 2
:titlesonly: true

tutorials/index
user_guide/index
developer/index
architecture/index
faq
```

```{toctree}
:caption: Reference
:hidden: true
:maxdepth: 2
:titlesonly: true

api/index
user_guide/models/index
```

```{toctree}
:caption: Project
:hidden: true
:maxdepth: 1

changelog.md
citation
references
GitHub <https://github.com/YosefLab/scviva-tools>
Discourse <https://discourse.scverse.org/c/help/scvi-tools/7>
Model hub <https://huggingface.co/scvi-tools>
```

## Models and tools

The colors show the main use, as in the list above.

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} ResolVI
:link: user_guide/models/resolvi
:link-type: doc
:class-card: usage-green

Correct expression for segmentation errors and background, and transfer cell-type labels.
:::

:::{grid-item-card} DestVI
:link: user_guide/models/destvi
:link-type: doc
:class-card: usage-red

Estimate cell-type proportions per spot, and the continuous variation within each cell type.
:::

:::{grid-item-card} LAMBDA
:link: user_guide/use_cases/lambda_annotation
:link-type: doc
:class-card: usage-blue

Name cell types and spatial niches with an LLM that backs each label with evidence (optional companion package).
:::

:::{grid-item-card} Harreman
:link: user_guide/models/harreman
:link-type: doc
:class-card: usage-purple

Infer metabolic exchange and cell-cell communication from spatial proximity.
:::

:::{grid-item-card} gimVI
:link: user_guide/models/gimvi
:link-type: doc
:class-card: usage-orange

Impute genes that the spatial panel did not measure, from an scRNA-seq dataset.
:::

:::{grid-item-card} scVIVA
:link: user_guide/models/scviva
:link-type: doc
:class-card: usage-green

Embed cells by their own state and their environment, and find genes that differ between niches.
:::

:::{grid-item-card} DiagVI
:link: user_guide/models/diagvi
:link-type: doc
:class-card: usage-orange

Integrate two unpaired modalities, such as scRNA-seq with spatial transcriptomics or proteomics.
:::

:::{grid-item-card} Stereoscope
:link: user_guide/models/stereoscope
:link-type: doc
:class-card: usage-red

Estimate cell-type proportions per spot with a simple two-stage model.
:::

:::{grid-item-card} VISION
:link: user_guide/models/vision
:link-type: doc
:class-card: usage-purple

Score gene signatures per cell, and find those that vary across the tissue or embedding.
:::

:::{grid-item-card} Tangram
:link: user_guide/models/tangram
:link-type: doc
:class-card: usage-red

Map single cells to spatial locations, and project their annotations and genes onto the tissue.
:::

::::

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **VISION per cell type, from DestVI.** `scviva.tools.vision.setup_adata_from_destvi` builds
  one observation per (spot, cell type) above a proportion threshold, with the cell type's
  decoded expression (`layers["scale"]`), the spot counts attributed to it (`layers["attributed"]`
  and posterior draws), its latent (`obsm["gamma"]`) and the spot's proportions, all at the
  posterior mean of the spot latent. `scviva.tools.vision.compute_signatures_per_group` tests
  signature autocorrelation within each group (e.g. a spatial graph among the spots that contain
  a cell type), within each sample (`sample_key`), with a composition control
  (`regress_out_obsm_key`: covariates such as the other cell types' proportions regressed out of
  every signature score, real and random background alike), a leakage check against covariates
  and numeric `obsm` columns (e.g. the latent axes); `summarize_layers` summarises the results
  over posterior draws. `compute_signature_scores` gains `covariates` for the same adjustment.
  New tutorial: `Visium_colon_DestVI_VISION` (Visium mouse colon, with leakage controls,
  replication between sections and posterior draws).
- **VISION on ResolVI-corrected counts.** `scviva.model.ResolVI.sample_corrected_counts` samples the
  share of each cell's observed counts that ResolVI attributes to the cell itself (spillover from
  neighbouring cells and background removed; expected counts or posterior draws).
  `scviva.tools.vision.setup_adata_from_resolvi` builds an AnnData for VISION with the observed
  (`raw`) and corrected (`corrected`, `corrected_draw_<d>`) counts, normalized per cell. In a
  benchmark with simulated spillover on MERFISH colon, testing signature autocorrelation within cell
  types on the raw counts called neighbouring cell types' markers; the corrected counts removed most
  of these calls. The VISION user guide gains a section on inputs from DestVI, ResolVI and gimVI
  (use measured panel genes, not gimVI-imputed ones).
- **scvi-hub for the spatial models: `scviva.hub`** (needs the `hub` extra; like `scvi.hub`, it is
  imported explicitly with `import scviva.hub`). scvi-tools 1.6 removed the spatial models, so
  {class}`scvi.hub.HubModel` can no longer load the hub repositories of these models, among them
  the Tabula Sapiens `RNAStereoscope` references of the
  [scvi-tools organization](https://huggingface.co/scvi-tools) on Hugging Face.
    - {class}`scviva.hub.HubModel` is a {class}`scvi.hub.HubModel` that loads a repository
      recorded under `scvi.model` or `scvi.external` with the scviva-tools class of the same name
      (`hub_model.model` is then, for example, a {class}`scviva.external.RNAStereoscope`), also
      from a checkpoint saved by scvi-tools. Every other model is loaded as by scvi-tools: the
      `CondSCVI` references of DestVI stay {class}`scvi.model.CondSCVI`.
    - {meth}`scviva.hub.HubMetadata.from_dir` and {meth}`scviva.hub.HubModelCardHelper.from_dir`
      record `scviva.model` or `scviva.external` as the parent module of an uploaded scviva-tools
      model; such a repository also loads with {class}`scvi.hub.HubModel` where scviva-tools is
      installed. `HubModel.push_to_huggingface_hub` adds scviva-tools models other than
      Stereoscope to no collection (scvi-tools would file `SCVIVA` under scVI).
- **Harreman: DestVI posterior draws for cell type-aware communication.**
  {meth}`~scviva.model.DestVI.sample_expression_for_ct` samples the counts of every spot
  attributed to each cell type: a multinomial split of the observed counts with the
  probabilities whose mean {meth}`~scviva.model.DestVI.get_expression_for_ct` returns, and,
  with `sample_latent=True` (models with `n_latent_amortization`), the spot latent drawn from
  its posterior. `scviva.tools.harreman.preprocessing.setup_deconv_adata_from_destvi` builds the
  deconvolved AnnData (one observation per cell type and spot above a proportion threshold,
  0.05 by default) straight from a DestVI model, with the posterior mean in `X` and integer
  posterior draws in `layers["posterior_draw_<d>"]`. `scviva.tools.harreman.tools.compute_ct_cell_communication_posterior`
  tests every draw with the same permutations and combines them with Rubin's rules (or as an
  exact permutation test of the draw-averaged score).
- **Harreman: genes imputed by gimVI, with posterior draws.**
  {meth}`~scviva.model.GIMVI.sample_imputed_counts` draws counts of the spatial cells for genes
  of the scRNA-seq reference, on the scale of the spatial counts (latent drawn from its posterior,
  counts from the spatial likelihood). The dispersion is the one learned on the scRNA-seq batches:
  with `dispersion="gene-batch"`, the spatial batches' dispersions of genes absent from the panel
  are never trained. `scviva.tools.harreman.preprocessing.setup_adata_from_gimvi` builds the
  spatial AnnData with the measured genes' counts and the imputed genes (expected counts in `X`,
  integer posterior draws in `layers["posterior_draw_<d>"]`), for
  `compute_cell_communication_posterior` and `compute_ct_cell_communication_posterior`.
  `compute_cell_communication` and `compute_ct_cell_communication` warn when imputed genes are
  tested on a single value. On MERFISH colon data with database genes held out and imputed from
  the gut scRNA-seq reference, the expected counts called many false gene pairs (cell type-aware
  false-positive rate 0.17 among pairs null with the measured genes; parametric precision 0.11),
  while 10 count draws combined with Rubin's rules kept the false-positive rate at 0.03 (0.001
  parametric), with precision 0.73 (0.68) and recall 0.40 instead of 0.76.
  The `gimvi_tutorial` gains a section that imputes the database genes of the osmFISH cortex
  data from the full cortex reference and tests them with Harreman, with an alignment check and
  the limits of a 33-gene panel. With many reference-only genes, gimVI aligned the datasets
  poorly at the default `kappa=5`; the tutorial trains with `kappa=50`.
- `scviva.tools.harreman.tools.compute_cell_communication_posterior`: the cell type-agnostic
  counterpart of `compute_ct_cell_communication_posterior`. It tests every posterior draw with
  the same permutations and combines each permutation side (Rubin's rules, or an exact
  permutation test of the draw-averaged score) before keeping the larger p-value. To support it,
  `compute_cell_communication(store_permutations=True)` keeps the permutation scores of the
  non-parametric test in `uns["ccc_results"]["np"][level]["perm_cs_a"/"perm_cs_b"]`.
- `compute_knn_graph(intra_spot_edges=...)` (deconvolved data): leave out the edges between the
  observations of the same spot.
- `DestVI.to_vision`, `DestVI.to_harreman`, `ResolVI.to_vision` and `GIMVI.to_harreman` build the
  AnnData for VISION or Harreman from a trained model. They call `setup_adata_from_destvi`,
  `setup_deconv_adata_from_destvi`, `setup_adata_from_resolvi` and `setup_adata_from_gimvi`.

### Changed

- `HarremanAnalysis(adata, model=resolvi_model)`: `compute_cell_communication` reads the counts
  (`layer_key`, `adata.X` by default), like every other step, instead of the resolVI denoised
  layer. The layer is still attached as `adata.layers["harreman_denoised"]`, and passing it as
  `layer_key_np_test` now warns. On MERFISH colon data with simulated segmentation errors and
  background, the observed counts recovered the communication of the uncorrupted cells best in
  every setting tested (unsupervised and semi-supervised resolVI, radius and 10-nearest-neighbour
  graphs, with and without cell types); the denoised layer called about three times as many false
  gene pairs between cell types. Results with a resolVI model change; the parametric test can be
  used again.
- resolVI, scVIVA and `compute_neighbors` find spatial neighbors with one function,
  {func}`scviva.utils.spatial_knn` (exact, within samples, scikit-learn or cuML). The neighbors of
  resolVI and scVIVA are unchanged, except for scVIVA cells that share their coordinates with
  another cell (see Fixed).
- `compute_neighbors` is a class method, to be called before `setup_anndata`, and gains
  `sample_key`. The default backend is `"sklearn"`; `backend="squidpy"` and `coord_type` are
  deprecated, and `adata.obsp["spatial_neighbors_*"]` is no longer written.
- `squidpy` moved from the `spatial` extra to `tutorials`: only the Tangram tutorial uses it.
- {meth}`scviva.model.DestVI.from_rna_model` accepts spatial data with a subset of the genes of
  the reference `CondSCVI` model, in any order (0.1.9 raised a `ValueError`). Genes are matched
  by name and the softmax of the reference decoder is restricted to the genes of the spatial
  data, which renormalizes the reference expression profiles over the measured genes; no gene
  is zero-filled. Pretrained scvi-hub references therefore work on spatial data that lacks some
  of their genes. Genes absent from the reference still raise a `ValueError`.
  `scviva.utils.match_reference_genes` loses its `allow_subset` argument.
- Harreman, deconvolved data: the neighbours are searched among the spots and every spot edge
  connects all the observations of the two spots, so `n_neighbors` counts neighbouring spots.
  The search on the observations spent the slots on the observations of the same spot (identical
  coordinates): on the Visium colon data each observation reached 2.7 neighbouring spots instead
  of 5, and 351 of 7,356 none. Results on deconvolved data change.
- scVIVA: {meth}`~scviva.model.SCVIVA.preprocessing_anndata` computes the per-cell-type niche
  embeddings (`niche_activation`) as one sparse product, and the niche composition and niche
  indexes without per-cell loops (100k cells: 6.8 s -> 0.09 s for the embeddings). Results are
  unchanged.
- scVIVA niche differential expression samples the posterior of each population (a group, its
  neighbors) once per group instead of once per comparison it enters.
- resolVI: without `rapids_singlecell`, the spatial neighbors are computed by an exact
  scikit-learn search on the coordinates instead of `scanpy.pp.neighbors` (50k cells:
  21 s -> 0.1 s). On large datasets scanpy's search was approximate, so a few neighbors can
  change. Neighbors cached in `adata.obsm` are not recomputed.
- resolVI: the latent, normalized expression (with and without importance weighting),
  `predict` and `get_neighbor_abundance` no longer fetch, densify and encode the expression of
  every cell's spatial neighbors, which they do not use. The diffusion from the neighbors is
  computed as one batched matrix product.
- scVIVA and resolVI build the label one-hot of the semi-supervised mixture prior in one
  operation instead of a per-cell loop with a GPU sync per cell.
- DiagVI: guidance graphs no longer store an identity feature matrix (`graph.x` is `None`; the
  graph encoder never read it), which was quadratic in the number of features (1.9 GB at 22k).
  `get_latent_representation` and `predict_celltype` no longer run the graph encoder per
  minibatch, and deterministic `get_imputed_values` runs it once.
- The upstream regression tests (`tests/regression/test_*_upstream.py`) skip when scvi-tools no
  longer ships the model they compare against (the spatial models leave scvi-tools in 1.6)
  instead of failing with an `ImportError`.
- CI and the Read the Docs build install `torch<2.16` (`.github/constraints-ci.txt`, through
  `UV_CONSTRAINT`/`PIP_CONSTRAINT`), so they test a torch that pyro supports. The package itself
  does not pin torch. To be dropped, with the shim below, once a pyro release supports torch 2.16.
- GIMVI and DIAGVI share one implementation of saving and loading,
  {class}`scviva.model.base.MultiAnnDataMixin`. Models saved before still load. `DIAGVI.save` now
  accepts keyword arguments for {meth}`anndata.AnnData.write`, e.g. `compression="gzip"`.

### Fixed

- **VISION p-values of signatures with both up and down genes.** The random background of the
  signature autocorrelation test groups signatures by size and by balance of up and down genes, but
  a signature with only down genes (such as the `_DOWN` halves that `load_signatures` adds) was
  not treated as equivalent to one with only up genes, unlike in R VISION. Signatures with both
  signs were then often tested against one-sided random signatures: on the Slide-seq data of the R
  vignette, `HALLMARK_KRAS_SIGNALING` had p = 0.16 instead of 0.77. The number of up genes of the
  random signatures was also up to one too high. P-values and FDRs change when signed signatures
  are loaded, also in `compute_signatures_per_group`; scores and C' do not.
- `VisionAnalysis.compute_signatures` ignored `sig_norm_method` for the signature scores (only the
  random background used it) and `device` for the random background, as did
  `compute_signatures_per_group` for `device`.
- `compute_neighbors` stored plain distances where resolVI expects squared ones, linked cells of
  different slides, filled up missing neighbors with cell 0, and wrote arrays that scVIVA does not
  read. `ResolVI.setup_anndata` now keeps the neighbors from `ResolVI.compute_neighbors` unless
  `prepare_data_kwargs` is passed.
- scVIVA: a cell that shares its coordinates with another cell could be its own neighbor.
  `SCVIVA.preprocessing_anndata` now also works without `sample_key`, its default.
- {meth}`~scviva.model.base.SpatialBaseModel.from_spatialdata` always failed with `region`, because
  it registered one copy of the region and built the model from another. `setup_spatialdata` now
  returns the AnnData it registered (with `region`, a copy that was not accessible before), and
  `from_spatialdata` gains `setup_kwargs` for the arguments of `setup_anndata`.
- `DIAGVI.load` warns if the genes of the data differ from those the model was trained on. It
  compared the names of the data with themselves, so the warning was never raised.
- **resolVI with fewer than 6 spatial neighbors** failed when the model was created. The default
  distance prior now uses the farthest neighbor in that case; it is unchanged for 6 or more.
- **resolVI on panels of fewer than 50 genes:** `train()` failed with an invalid `Gamma` rate
  (`nan`), because the default background prior averaged over `n_genes // 50 = 0` genes. It now uses
  at least one gene. Priors of larger panels are unchanged.
- `gene_likelihood` is now checked. {class}`~scviva.model.SCVIVA` failed in `train()` with an
  `UnboundLocalError` for `"negative_binomial"`, {class}`~scviva.model.ResolVI` silently trained
  a negative binomial for any value other than `"poisson"` (including `"zinb"`), and
  {class}`~scviva.model.GIMVI` failed with a `TypeError` for an unknown entry of
  `generative_distributions`. All three now accept `"negative_binomial"` as an alias for `"nb"`
  and raise a `ValueError` for unsupported values (see scvi-tools#4170).
- **Harreman on Apple Silicon (MPS):** local autocorrelation and correlation, module scores, and
  cell communication and interacting cell scores (cell type-aware or not) failed on MPS, which
  `device="auto"` selects on a Mac: MPS cannot hold sparse CSR tensors
  (`Could not run 'new_compressed_tensor' from the 'mps:0' device`). The spatial weights are
  held as sparse COO on devices without CSR support (`scviva.utils._device.to_torch_sparse`,
  which checks the device once rather than the torch version). Results match CPU to float32
  precision.
- **VISION on MPS:** signature scoring holds the expression matrix dense only while it fits
  in a quarter of the MPS memory limit (dense is ~25-35% faster there), and as sparse COO
  beyond that, instead of always making it dense, which could exhaust memory on large data.
- **resolVI trained on MPS:** `get_latent_representation`, `get_normalized_expression`,
  `predict` and `get_neighbor_abundance` failed with a device mismatch. They chose their device
  with scvi-tools' `"auto"`, which never selects MPS, so the minibatches went to CPU while the
  module (and Pyro's stored priors) stayed on MPS. They now run on the device the model is on.
- **torch 2.16:** `import scviva` failed with `AttributeError: module 'torch.jit' has no attribute
  'script'`, because torch 2.16 removed `torch.jit.script` and every released pyro reads it at
  import time. `scviva` now restores it as a no-op before pyro is imported (neither scviva nor
  scvi-tools uses pyro's JIT). This changes `torch.jit.script` for the whole process: calling it
  returns the function uncompiled instead of raising.
- **DiagVI: `predict_celltype` no longer predicts the unlabeled category** (`"unknown"`), which
  is a sentinel, not a cell type. Its probability is 0 and the others are renormalized (port of
  scverse/scvi-tools#3981).
- **resolVI on Apple Silicon (MPS):** `median_distance`, `sparsity_diffusion`, the prior amounts
  and `downsample_counts_mean`/`downsample_counts_std` are cast to Python floats. Computed from
  the data with numpy, they were float64 and upcast the float32 tensors, which the MPS backend
  cannot hold (port of scverse/scvi-tools#3981).
- The parametric test of `compute_ct_cell_communication` with the default null (`fix_ct=None`)
  assumed that the standardised values have mean 0 and variance 1 within each cell type. The
  per-cell-type models do not give that (with `model="bernoulli"` the within-type means are about
  -0.1 on Slide-seq), and the null mean of a score grows against its SD with the number of
  graph edges: on Slide-seq lung (radius-100 graph) the z-test called 46% of the gene-pair tests
  significant vs 10% for the permutation test. Z now uses the mean and variance of the
  permutation null, computed from the within-type moments; the null means are stored in
  `ct_ccc_results["p"][level]["EG"]`. Scores and the non-parametric test are unchanged.
  Recompute parametric cell-type-aware results.
- `DIAGVI.save(save_anndata=False)` no longer writes the training data into `model.pt`. Files
  saved by earlier versions contain it; load and save them again before sharing them.
- `get_proportions_df(adata)` and `plot_cell_type_map(adata)` of DestVI and Stereoscope ignored
  `adata` and used the proportions of the training spots for any data. They now raise a
  `ValueError` if the `obs_names` differ from those of the training spots.

## [0.1.9] - 2026-12-08

### Added

- **DiagVI: LogitNorm classification loss.** `DIAGVI` (and `DIAGVAE`) take
  `classification_loss` (`"logitnorm"`, the default, or `"ce"`), `logitnorm_tau` (default 0.1)
  and `classifier_logits`. `"logitnorm"` is the loss of Wei et al. (ICML 2022,
  [arXiv:2205.09310](https://arxiv.org/abs/2205.09310)) on the classifier logits. `"ce"` with
  `classifier_logits=False` reproduces earlier results exactly (cross-entropy on softmax
  probabilities); with `classifier_logits=True` it is plain cross-entropy on logits. The new
  arguments are saved with the model.
- **DiagVI: `get_latent_representation(give_mean=...)`** returns the posterior mean with
  `True`; the default still draws one sample per cell (set `scvi.settings.seed` to reproduce it).
- HarremanDB v2 (`HarremanDB/v2`): metabolite-transporter associations from genome-scale
  metabolic models (RECON2, Human-GEM, Mouse-GEM), with the transport direction in
  `Import_genes` and `Export_genes`.
- Harreman `use_directionality=` (default `False`) in `HarremanAnalysis.setup`,
  `extract_interaction_db` and `extract_transporter_info`: importer-importer and
  exporter-exporter pairs are not tested.
- Harreman `transporter_db=` and `heterodimer_info=` in the same functions: a DataFrame or CSV
  path in the HarremanDB format (`Metabolite`, `Gene`, plus `Import_genes` / `Export_genes` for
  `use_directionality=True`) used instead of the bundled HarremanDB. Nothing is downloaded,
  `extracellular_only` does not apply, and no heterodimers are used unless `heterodimer_info` is
  given.
- {func}`scviva.tl.harreman.hs.compute_local_correlation` works over blocks of genes
  (`chunk_memory_gb=4.0` by default, or `gene_chunk_size=`; `chunk_memory_gb=None` for one pass),
  also in the permutation test. Results match to round-off.
- {func}`scviva.tl.harreman.tl.compute_knn_graph` takes `algorithm=` (`"auto"`, `"ball_tree"`,
  `"kd_tree"`, `"brute"`, `"pynndescent"`) and `n_jobs=`. `"auto"` uses exact brute force above 3
  dimensions (177k cells, 50 PCs: 71 min -> 5 s); spatial graphs are unchanged.
- `hs.group_modules_by_correlation` groups Hotspot modules into super-modules for
  `calculate_super_module_scores`.
- `umi_counts_obs_key` in `compute_cell_communication`, `compute_ct_cell_communication`,
  `HarremanAnalysis.filter_genes` and `HarremanAnalysis.compute_cell_communication`, to use the
  full library size. A `UserWarning` points to it when the library size covers only the
  analysed genes.
- `scviva.tl.vision.rank_genes_groups(log_transformed=...)` (default `True`).
- `pl.harreman.plot_sig_mod_correlation` and `plot_sig_mod_enrichment` are exported.

### Changed

- **DiagVI: the default classification loss is now LogitNorm.** Pass
  `classification_loss="ce"` to train as earlier releases did. Models saved before the option
  existed load with `"ce"`.
- Harreman is faster and uses less memory, with unchanged results (to round-off):
    - cell-cell communication permutation tests (30k cells, CPU: 42 s -> 8 s);
    - `compute_ct_cell_communication` works on each cell-type pair's block of the graph
      (500k cells, 20 types: 4.7 h / 250 GB -> 19 min / 56 GB on CPU, 41 s on GPU);
    - Hotspot centering and module / super-module scores (1M cells: 96 s -> 17 s; 952k-bead
      Slide-seq pairwise correlation: 109 GB -> 32 GB);
    - `compute_knn_graph` (1M cells: 23 s -> 16 s) and `HarremanAnalysis.setup` under pandas 3
      (20-45 min -> 4 s).
- VISION: `find_knn` searches up to 3 dimensions exactly, `VisionAnalysis.setup` searches
  neighbors once, and signature scores are ranked with average ranks for ties before Geary's C,
  as in R VISION.
- `compute_knn_graph` uses the GPU (cuML) only with `algorithm="auto"`.
- `HarremanAnalysis` methods forward `center_counts_for_np_test`, `check_analytic_null`,
  `subset_gene_pairs` and the cell-type options; arguments a mode cannot use raise or warn.
- `compute_interacting_cell_scores` and `compute_ct_interacting_cell_scores` default
  `center_counts_for_np_test` to the value of the last cell-cell communication call.
- `check_analytic_null=True` requires `test="both"`, `center_counts_for_np_test=True` and the
  same layer for both tests, and raises a `ValueError` otherwise.
- New warnings: `model="none"` on non-negative values, `filter_genes()` with no filter enabled,
  `setup(spot_diameter=...)` (deprecated, no effect), `compute_local_autocorrelation(accelerator=...)`
  (use `device`), and `ha.hs.integrate_vision_hotspot_results` (deprecated alias).
- `get_ct_cell_communication_results` no longer takes `genes` and `cells` (both were ignored).
- Unused outputs are no longer stored: `uns["cell_types"]` and the per-permutation
  `perm_cs_a` / `perm_cs_b` scores.
- The `vision` extra installs `ete3` on Python < 3.13 only.
- The documentation is built with `scverse-doc` on Sphinx 9 with its sidebar layout (Getting
  started, Guides, Reference, Project) and a new citation page, following
  [scvi-tools#4091](https://github.com/scverse/scvi-tools/pull/4091). Colab, download and full
  screen buttons and tutorial filters are kept; `[source]` links point to GitHub.

### Fixed

- **DiagVI: `predict_celltype` no longer applies a second softmax**, so `probabilities` and
  `confidence` are the classifier's probabilities. `predictions` are unchanged.
- The parametric test of `compute_ct_cell_communication` is calibrated: its variance, mean and
  metabolite covariances are now exact (false-positive rate was 0.11-0.27, up to 0.5 for genes
  absent from the receiver type). Recompute parametric cell-type-aware results.
- Parametric `compute_interacting_cell_scores`: homomeric pairs (including complexes) had Z
  near 0; they now use the per-cell second moment.
- `compute_ct_interacting_cell_scores` no longer drops gene pairs that involve a complex.
- `fix_gp=True` with the parametric test now raises (`"parametric"`) or warns (`"both"`).
- With `test="both"`, the non-parametric scores were computed on the parametric layer when the
  two layers differed.
- `HarremanAnalysis(adata, model=resolvi_model)` ignored the denoised layer. It is now the
  default layer of `compute_cell_communication`, and the parametric test on it raises (use
  `test="non-parametric"`). Results with a resolVI model change.
- `compute_gene_pairs`:
    - replaces the gene pairs of an earlier call instead of keeping them;
    - keeps the database gene order, so `uns["gene_pairs"]`, `uns["gene_pairs_per_metabolite"]`
      and plot axes no longer change with `PYTHONHASHSEED` (statistics unchanged);
    - no longer fails ("The truth value of an array ... is ambiguous") when heterodimer subunits
      have different direction codes (SLC3A1/SLC7A9 for L-lysine and L-ornithine in HarremanDB v2
      with `use_directionality=True`). A specific direction wins over import+export; import mixed
      with export gives import+export.
- Ligand-receptor results are grouped by CellChat pathway again (a pandas 3 copy-on-write no-op).
- pandas 3: `compute_cell_communication(mode="cell_type")` with a `sample_key` no longer raises
  a `KeyError`.
- VISION Wilcoxon: scores and p-values were identical for all features of a group under
  pandas 3, and scores are now the AUC in [0, 1], as in R VISION.
- VISION `logfoldchanges` were `NaN` for signature scores, proteins and numeric `obs`; they
  are now the difference of group means.
- The `_UP` / `_DOWN` halves of signed signatures respect `min_signature_genes`, and a later
  call with a lower threshold adds a missing half.
- Hotspot no longer crashes or returns zeros on CPU when a sparse product exceeds 2**31 elements.
- Non-parametric `compute_interacting_cell_scores` no longer runs out of GPU memory.
- `compute_knn_graph`: cells at identical coordinates are neighbors, every cell gets exactly
  `n_neighbors`, `sample_key=None` clears an old sample key, and weights are not rebuilt from a
  distance graph it did not create.
- Crashes in `compute_cell_communication(subset_gene_pairs=...)`,
  `compute_ct_cell_communication` (cell-type pairs with different gene pairs),
  `compute_interaction_module_correlation(only_sig_values=True)`, `check_analytic_null=True`,
  interacting cell scores on deconvolved data or with a cell type in no pair, and
  `plot_vision_de_results` / `plot_ct_interacting_cell_scores(deconv_adata=...)`.
- Metabolite scores no longer mix gene pairs of different cell-type pairs when the `uns`
  tables differ in order.
- `read_h5ad` returns integer gene indices in the cell-type gene-pair tables.
- Invalid options are checked before `adata` is modified.
- Plots: `figsize` of the interacting-cell-score maps, colorbar labels of the clustered heatmaps,
  separate `uns` keys for the two correlation methods, and no log2 warning in
  `integrate_vision_hotspot_results`.
- `SpatialStereoscope.from_rna_model` matches the reference `RNAStereoscope` parameters by gene
  name, so spatial data with a subset of the reference genes, in any order, works (before: a
  broadcasting error in `train()`, or silently mismatched genes). Genes absent from the
  reference raise a `ValueError`. Pretrained scvi-hub references now work on spatial data that
  lacks some of their genes.
- `DestVI.from_rna_model` raises a `ValueError` unless the spatial data has the same genes, in
  the same order, as the reference `CondSCVI` model (before, only the gene count was compared).
  A subset is not accepted: the CondSCVI decoder normalizes over all of its genes.
- `ResolVI.setup_anndata(..., prepare_data=True)` now stores each cell's true k nearest spatial
  neighbors (`obsm["index_neighbor"]`, squared Euclidean `obsm["distance_neighbor"]`), without
  the cell itself. Before, a sparse matrix power (`**`) gave neighbors of neighbors, and with
  scanpy's approximate search or rapids-singlecell a cell could be its own neighbor (on a
  117k-cell Xenium section, mean diffusion proportion 0.04 -> 0.38). Cached neighbors are
  recomputed on the next `setup_anndata` call; retrain resolVI models fit with
  `prepare_data=True`.
- `pip install "scviva-tools[all]"` works on macOS and Windows again: the RAPIDS packages of the
  `rapids`, `rapids-cuda12` and `rapids-cuda13` extras are installed only on Linux (before,
  `cupy` failed to build on macOS).
- `import scviva` loads the `data`, `external`, `model`, `module`, `train` and `utils`
  subpackages, as `import scvi` does, so paths like `scviva.model.ResolVI` work without a
  separate import (before: `AttributeError`).

### Removed

- The `sparse` (pydata) dependency, used only for intermediate objects in the kNN graph code.

## [0.1.8] - 2026-10-28

### Changed

- Harreman and VISION accessor methods (`ha.hs`, `ha.vs`, `ha.tl`, `ha.pl`, `va.tl`) show the
  real signature and docstring of the function they forward to, via the new
  `scviva.tools._accessor.adata_delegate` helper. Calls are unchanged.
- Accessor classes are public and exported: `scviva.tools.harreman.HarremanHotspotAccessor`,
  `HarremanVisionAccessor`, `HarremanToolsAccessor`, `HarremanPlottingAccessor` and
  `scviva.tools.vision.VisionToolsAccessor`.
- `pooch` and `igraph` are imported lazily, so `import scviva` does not need them; the functions
  that use them raise a clear `ModuleNotFoundError`. `igraph` moved to the `tutorials` extra.

### Documentation

- Installation page expanded as in scvi-tools: environments (conda, venv/uv), GPU notes, all
  optional extras, Colab and Docker.
- Tutorials have an "Open in Colab" button and one shared install cell that runs only in Colab
  (via scvi-colab).
- Tutorials no longer require `rapids_singlecell`; they fall back to scanpy when it or a GPU is
  missing.
- API pages list every public object, the accessor classes have their own section, and class
  pages document every method (a new autosummary template).
- Docstrings: missing arguments documented, `**kwargs` targets stated, stale parameter names and
  RST lists fixed, missing references added, so the `-W` docs build stays clean. No behavior
  change.

### Fixed

- {meth}`scviva.model.DestVI.from_rna_model` with a {class}`scvi.model.CondSCVI` trained with the
  default `prior="normal"` raised a `KeyError` or `TypeError`. The VampPrior of
  {class}`scviva.module.MRDeconv` is now built from buffers, so it follows the module to GPU/MPS.
- `GIMVI.save(..., save_anndata=True, **anndata_write_kwargs)` passes the kwargs (e.g.
  `compression="gzip"`) to `AnnData.write`; they were ignored.
- `scviva.tools.vision.rank_genes_groups` raises a clear `ValueError` for the unported methods
  (`"t-test"`, `"t-test_overestim_var"`, `"logreg"`); `method=None` selects `"wilcoxon"`.

## [0.1.7] - 2026-09-10

### Added

- **Apple Silicon (MPS) support.** `resolve_device("auto")` can return `mps`, and Harreman /
  Hotspot statistics use the new `stats_dtype(device)` (float32 on MPS, which has no float64;
  float64 elsewhere). Lightning-trained models run on MPS with `accelerator="mps"`, or `"auto"`
  with `SCVI_ALLOW_MPS_AUTO=1`. Training verified for ResolVI and SCVIVA; all 271 tests pass on
  CPU and MPS.
- MPS CI workflow (`test_mps.yaml`, `macos-14`) and a `test-metal` hatch environment, triggered
  like the macOS and CUDA workflows.
- **DiagVI** (`scviva.external.diagvi.DIAGVI`), migrated from scvi-tools: cross-modality
  alignment of spatial transcriptomics and proteomics, with two tutorials. Its dependencies are
  in the `spatial` extra.
- Shared `CyclicMultiDataLoader` (`scviva.model.utils._dataloaders`) for GIMVI and DiagVI.
- **VISION** (`scviva.tools.vision.VisionAnalysis`), ported from visionpy / R VISION
  :cite:p:`DeTomaso19`: signature scores, Geary's C, differential expression, gene importance,
  signature clustering and micro-clustering. With a tutorial, a DestVI tutorial section and a
  model page.
- **Harreman-VISION integration** (`HarremanAnalysis.vs`): VISION scores on the Harreman graph,
  compared with Hotspot modules (`integrate_vision_hotspot_results`).
- `scviva.plotting.vision`, split out of `scviva.plotting.harreman`.

### Changed

- DiagVI is built on `SpatialBaseModel` (`setup_spatialdata()`, RAPIDS backend).
- Docs: the search panel is replaced by the logo; scaffolding updated to scverse cookiecutter
  v0.8.
- CI supports Python 3.14; CUDA workflows no longer cache pip installs.
- Docs builds treat warnings as errors (Read the Docs and a CI `docs` job); heading anchors
  enabled, the deprecated `logo_only` option removed, PyTorch intersphinx URL updated.

### Fixed

- **VISION, checked against R VISION:**
    - protein one-vs-all results are stored (they were discarded);
    - degenerate two-site contingency tables are not significant, as in R;
    - gene importance uses covariance, as in R, instead of Pearson correlation;
    - Wilcoxon continuity correction in one-vs-all tests, p-values clipped to 1;
    - one joint BH-FDR over numeric and categorical meta-variable tests per group;
    - signature clustering is a BIC-selected Gaussian mixture (as R's `Mclust` "EII");
    - `sig_norm_method` is used for the Geary's C null signatures;
    - micro-clustering `K` and `filter_threshold` defaults follow R;
    - `pool_metadata` gives `0.0`, not `NaN`, for absent categories;
    - dense signature scores were inflated by `sqrt(n_genes)`;
    - a log-transformed `norm_data_key` is no longer transformed again;
    - `device="cpu"` is deterministic, and clustering, K-means and the null are seeded
      (`random_state=0`).
- VISION: BH-FDR order, tie correction and NaN in `diffexp`; KNN self-loops; `use_raw` and
  signature-splitting regressions.
- VISION: identifier-like `obs` columns are no longer used as metadata (they crashed
  differential expression); `uns["signature_varm_key"]` is restored after the null step; a graph
  built elsewhere (e.g. by Harreman) is reused, not overwritten.
- VISION: `import scviva` does not import scanpy; `ha.vs.compute_vision_signatures()` works
  without arguments; `load_signatures(varm_key=..., use_raw=True)` writes to `raw.varm`; small
  signature sets get aligned background labels.
- VISION: constant numeric `obs` columns are skipped instead of raising `ZeroDivisionError`.
- Harreman: `use_raw` crashes, a database key mismatch, and unseeded random generators.
- DiagVI: reference-batch / library-size imputation, `mapping_df` collisions, and unlabeled
  cells in the classifier loss.
- ResolVI: dataset-dependent priors were numpy float64 and crashed on MPS; they are Python floats.
- 31 Sphinx warnings (docs only): stale tutorial links, numpydoc lists, `np.array` type hints,
  a missing BibTeX entry, non-existent classes in the API listing, an orphaned page, broken
  scvi-tools links, and three missing model figures.

### Removed

- Dead VISION code: `diffexp._calc_frac()` and `_analysis._pearson_cols()`.

## [0.1.6] - 2026-07-08

### Fixed

- Harreman under pandas 3 copy-on-write: `create_modules` and
  `run_cell_communication_analysis` raised `underlying array is read-only`, and
  `extract_lr_pairs` raised `Length of indexer and values mismatch`. They now work on copies.

## [0.1.5] - 2026-07-06

### Added

- **Tangram** (`scviva.external.Tangram`), a PyTorch reimplementation with "cells" and
  "constrained" modes.
- **Harreman** (`scviva.tl.harreman`, `scviva.pl.harreman`) for cell-cell communication and
  metabolic exchange, using DestVI, ResolVI and SCVIVA outputs.
- `SpatialPredictiveMixin`, shared by ResolVI and SCVIVA (replaces `ResolVIPredictiveMixin`).
- `scviva.tl` / `scviva.pl` aliases, as in scanpy.
- CI job for slow integration tests.

### Changed

- Package renamed from `spatialvi-tools` to `scviva-tools` on PyPI (import name `scviva`).

### Fixed

- Tangram: gene-mismatch check in `setup_mudata`; `get_mapper_matrix` with `constrained=True`.
- Harreman: import errors from the port, a broken plotting accessor and a constant typo.

## [0.1.3] - 2026-04-13

### Changed

- Dead code removed (MLflow/JAX settings, a stale re-export, an alias) and the lazy model map
  simplified.
- `SCVIVA` predictive methods share a decoder helper; some internal modules moved to `utils/`.

### Fixed

- `scikit-learn>=1.4` is a core dependency (needed at runtime); redundant test pins removed.

### Documentation

- Installation guide, FAQ, API reference, developer guides and user-guide pages.

## [0.1.2] - 2026-04-12

### Fixed

- `RNADeconv` read `ct_prop` instead of `ct_weight`, so passing `ct_weight` raised a `KeyError`.
- `JVAE.generative` crashed with `dispersion="gene-label"` (`y.type` instead of `y`). Both with regression tests.

## [0.1.1] - 2026-04-12

### Added

- **GIMVI** for imputing missing spatial genes from scRNA-seq :cite:p:`Lopez19`.
- **Stereoscope** for cell-type deconvolution of spatial spots.
- Tutorials: `gimvi_tutorial`, `stereoscope_heart_LV_tutorial`,
  `cell2location_lymph_node_spatial_tutorial` and `tangram_scvi_tools`.
- Parity tests for GIMVI and Stereoscope.

## [0.1.0] - 2026-03-25

### Added

- Initial package with DestVI, ResolVI and scVIVA models.
- `SpatialBaseModel`, `SpatialNeighborhoodMixin` (squidpy and RAPIDS backends, `backend="rapids"`)
  and `SpatialDeconvolutionMixin`.
- SpatialData integration (`setup_spatialdata()`, `from_spatialdata()`).
- AnnData fields `SpatialCoordsField` and `NeighborhoodGraphField`.

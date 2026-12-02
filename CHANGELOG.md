# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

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

## [0.1.9]

### Added

- HarremanDB adds metabolite-transporter associations derived from genome-scale metabolic
  models (RECON2, Human-GEM, Mouse-GEM extracellular transport reactions), with the transport
  direction of each gene in two new columns, `Import_genes` and `Export_genes`. Drugs, xenobiotics,
  water-like molecules and non-physiological ions are removed and synonymous metabolites merged.
  The files are read from a versioned `HarremanDB/v2` folder, so v0.1.8 keeps its own.
- `HarremanAnalysis.setup`, `extract_interaction_db` and `extract_transporter_info` take
  `use_directionality=` (default `False`): genes with only import (export) evidence are labelled
  importers (exporters), so importer-importer and exporter-exporter pairs are not tested. All
  other genes stay bidirectional.
- {func}`scviva.tl.harreman.hs.compute_local_correlation` computes the pairwise statistics over
  blocks of genes sized to a 4 GB working-set budget by default (`chunk_memory_gb=4.0`). Peak
  memory drops from the centered counts plus two full cells x genes products to the centered
  counts plus one block (952k-bead Slide-seq colon, 2,868 genes, together with the other Hotspot
  changes below: 109 GB -> 32 GB and 158 s -> 80 s for the pairwise step).
  Data that fits the budget takes the previous single pass; results match it to round-off.
  `gene_chunk_size=` sets the block size directly and overrides the budget;
  `chunk_memory_gb=None` restores the single pass.
- {func}`scviva.tl.harreman.tl.compute_knn_graph` takes `algorithm=` for the neighbor search:
  `"auto"` (default; an exact ball tree for coordinates with up to 3 dimensions, exact brute
  force above), `"ball_tree"`, `"kd_tree"`, `"brute"`, or `"pynndescent"` (approximate, as
  Hotspot's `approx_neighbors=True`). With `"auto"`, graphs on 2-3 dimensional spatial
  coordinates are unchanged; graphs on latent embeddings (`obsm["X_pca"]`, an scVI latent) are
  built by exact brute force instead of a ball tree, which is much faster there (177k cells,
  50 PCs: 5 s instead of 71 min) and gives the same neighbors except where candidates are
  (near-)equidistant.
- Harreman: `hotspot.group_modules_by_correlation` (`HarremanAnalysis.hs.group_modules_by_correlation`)
  groups Hotspot modules into super-modules from the correlation of their module scores. Like
  `create_modules` one level up, it clusters the modules hierarchically on `1 - r` (average
  linkage by default; `"single"` and `"complete"` are available) and cuts the tree at
  `threshold` (default 0.5). It returns a `{super-module: [modules]}` dictionary that can be
  passed to `calculate_super_module_scores`, replacing a hand-written one.
- `pl.harreman.plot_sig_mod_correlation` and `pl.harreman.plot_sig_mod_enrichment` (also on
  `HarremanAnalysis.pl`) plot the signature-module tables of `integrate_vision_hotspot_results`.
  The functions existed but were not exported.

### Changed

- `model="none"` (no centering) now emits a `UserWarning` when the values are non-negative, in
  `compute_local_autocorrelation` and in the parametric tests of the four cell-communication
  functions. That model takes every gene as already standardized (mean 0, variance 1); on counts
  its parametric Z-scores are not calibrated (unstructured Poisson data: Z around +100, every gene
  pair significant). Results are unchanged.
- `ha.hs.integrate_vision_hotspot_results`, documented as a deprecated alias of
  `ha.vs.integrate_vision_hotspot_results`, now emits a `FutureWarning`.
- The `vision` extra installs `ete3` (trees for `compute_knn_graph(tree=...)`) on Python < 3.13
  only: `ete3` does not import on 3.13. Any tree object with its node interface can be passed.
- `scviva.tl.vision.find_knn` (and so `VisionAnalysis.setup`) searches latent spaces of up to 3
  dimensions, such as spatial coordinates, exactly: the tree search is faster there than
  pynndescent (30k cells in 2-D, K=173: 0.4 s vs 1.5 s) and needs no numba compilation. Higher
  dimensions are unchanged.
- VISION signature scores are ranked with average ranks for ties before Geary's C, as R VISION's
  `colRanks(ties.method="average")`; tied scores took arbitrary consecutive ranks. Scores without
  ties are unchanged.
- `compute_ct_cell_communication` no longer writes `uns["cell_types"]` (a copy of the cell-type
  column, one entry per cell, that nothing read).
- The permutation tests of `compute_cell_communication`, `compute_interacting_cell_scores` and
  `compute_ct_cell_communication` are faster, mostly on CPU: the spatial weights are held as CSR
  (CPU sparse products were 5-10x slower in COO), a permutation takes two sparse products
  instead of four, and metabolite scores are summed in one pass. 30k cells, 60 gene pairs,
  CPU: `compute_cell_communication` (`M=1000`)
  42 s -> 8 s, `compute_interacting_cell_scores` (`M=1000`) 53 s -> 11 s,
  `compute_ct_cell_communication` (25 cell-type pairs, `M=200`) 12 s -> 5 s; on GPU 2.8 -> 1.8 s,
  2.6 -> 1.7 s and 1.1 -> 0.9 s. Results match to round-off. The per-permutation scores
  `uns["ccc_results"]["np"]["gp"|"m"]["perm_cs_a"|"perm_cs_b"]`, which nothing read, are no longer
  stored.
- `VisionAnalysis.setup` searches the nearest neighbors once: the Louvain clustering reads its
  smaller neighborhood from the weight graph instead of running a second search. Clusters are
  unchanged.
- `compute_ct_interacting_cell_scores` with `test="both"` releases the parametric scores before
  the non-parametric ones are computed (peak device memory 0.83 -> 0.61 GB at 30k cells, 25
  cell-type pairs, 60 gene pairs).
- `calculate_super_module_scores` prints its timing only with `verbose=True`, and
  `compute_cell_communication(test="parametric")` no longer prints "Non-parametric test finished.".
- Hotspot centering (autocorrelation, pairwise correlation, module scores) no longer
  materializes the count model's unused genes x cells intermediates: up to five fewer full-size
  copies at the peak (32,701 cells x 6,942 genes: 13.5 -> 8.5 GB), with identical results.
- {func}`scviva.tl.harreman.hs.calculate_module_scores` builds its graph operators once per call
  instead of once per module, as CSR: 1M cells 96 s -> 17 s, 952k-bead Slide-seq colon
  879 s -> 75 s. Scores and loadings are unchanged.
- {func}`scviva.tl.harreman.tl.compute_knn_graph` builds the graph faster and takes `n_jobs=` for
  the neighbor search: the weights and their non-redundant form are built with sparse algebra,
  the non-redundant form is computed once per graph, and the per-sample graph no longer goes
  through `lil_matrix`. At 1M cells (k=30) graph construction takes 16 s instead of 23 s; these
  changes leave the graph unchanged (cells at identical coordinates are now connected, see
  Fixed).
- {func}`scviva.tl.harreman.tl.compute_knn_graph` with `distances_obsp_key=` (a precomputed
  graph, e.g. from `sc.pp.neighbors`) and `sample_key=` no longer densifies each sample's block
  of the distance matrix (memory grew with the square of the sample size); the graph is the same.
- {func}`scviva.tl.harreman.tl.compute_knn_graph` uses the GPU neighbor search (cuML;
  `rapids_singlecell` is no longer required) only with `algorithm="auto"`; `use_gpu=True` with
  another algorithm raises, `algorithm` is validated before any work, and more GPU failures (out of
  memory, `ValueError`) fall back to the CPU. Unweighted `obsp["weights"]` is a `csr_matrix` like
  the weighted and tree graphs, and kNN `obsp["distances"]` no longer stores self entries.
- The documentation is built with `scverse-doc` on Sphinx 9 and uses its sidebar layout:
  Getting started, Guides (tutorials, user guide, developer documentation, architecture, FAQ),
  Reference (API, models) and Project, with a new citation page, following
  [scvi-tools#4091](https://github.com/scverse/scvi-tools/pull/4091). The Colab launch button on
  tutorial pages, the download and full screen buttons, and the tutorial filters are kept, and
  `[source]` links now point to GitHub instead of highlighted copies of the code.
- {meth}`scviva.tl.HarremanAnalysis.filter_genes` logs a warning when it is called with no filter
  enabled, which is the default (`feature_elimination`, `autocorrelation_filt`, `expression_filt`
  and `de_filt` are all `False`). Before, the call returned without filtering any gene and
  without saying so. The defaults are unchanged.
- {func}`scviva.tl.harreman.hs.compute_local_autocorrelation` and
  {func}`scviva.tl.harreman.hs.compute_local_correlation` store the spatial weights as CSR and
  compute the autocorrelation over blocks of genes, which bounds GPU memory.
- Harreman cell-type-aware cell communication is faster.
  `compute_gene_pairs` and `compute_ct_cell_communication` looked up gene pairs and genes in
  Python lists once per gene pair and cell-type pair; they now use dictionaries and sets.
  `compute_max_cs` reduces once per distinct gene and complex, and per-pair weight slices and
  squared counts are computed once. On 857 cells, 10 cell types: 125 s → 10 s; 20 types:
  518 s → 36 s. These changes alone leave the outputs bit-identical; the parametric test
  itself changed (calibrated `fix_ct` second moment, see Fixed).
- `compute_ct_cell_communication` computes scores, second moments and permutations on each
  cell-type pair's own block of the spatial graph (sender cells × receiver cells) instead of on
  all cells. Compared with scoring on all cells, results agree to round-off (Z within 2e-11),
  with identical significance calls and permutation p-values. On 500,000 cells and 20 cell types: 4.7 h and 250 GB → 19 min and 56 GB
  on CPU; on GPU, out of memory on a 94 GB H100 → 41 s.
- Harreman: {func}`scviva.tl.harreman.tl.compute_cell_communication`,
  {func}`scviva.tl.harreman.tl.compute_ct_cell_communication`, `HarremanAnalysis.filter_genes`
  and `HarremanAnalysis.compute_cell_communication` accept `umi_counts_obs_key`, as
  `compute_local_autocorrelation` already did, to use the full per-cell library size (e.g.
  `"total_counts"`) in the `danb`, `normal` and `bernoulli` models. The default is unchanged:
  the library size is the per-cell sum over the analysed genes, i.e. the gene-pair genes in
  cell-cell communication and the selected genes in Hotspot when `genes`, `use_metabolic_genes`
  or `database_varm_key` is set (as in `apply_gene_filtering(autocorrelation_filt=True)`).
  Because that sum covers only those genes, a `UserWarning` now points to `umi_counts_obs_key`
  whenever it enters a model: Hotspot on a restricted gene set, the parametric CCC test, and the
  centered permutation test (`center_counts_for_np_test=True`). Results are unchanged unless the
  key is passed.
- `HarremanAnalysis.setup(spot_diameter=...)` is deprecated and has no effect (it warns): the
  value was stored but never used. A spot diameter is only used by `setup_deconv_adata`.
- Harreman `check_analytic_null=True` (in {func}`scviva.tl.harreman.tl.compute_cell_communication`,
  {func}`scviva.tl.harreman.tl.compute_ct_cell_communication` and
  `compute_interacting_cell_scores`) now requires `center_counts_for_np_test=True` and the same
  `layer_key_p_test` and `layer_key_np_test`, and raises a `ValueError` otherwise: the permuted
  scores are compared with the moments of the standardized parametric values, so the check is only
  meaningful on those values. In `compute_interacting_cell_scores` it also requires `test="both"`
  and `compute_significance="both"`, and warns when no permutations run.
- `HarremanAnalysis.compute_cell_communication` forwards `center_counts_for_np_test`,
  `check_analytic_null` and `subset_gene_pairs`, and in `mode="cell_type"` also
  `subset_metabolites` and `fix_gp`; `HarremanAnalysis.compute_interacting_cell_scores` forwards
  `compute_significance`, `center_counts_for_np_test` and `check_analytic_null`. Arguments a mode
  cannot use raise or warn instead of being dropped silently.
- `compute_interacting_cell_scores` and `compute_ct_interacting_cell_scores` default
  `center_counts_for_np_test` to `None`, which uses the value of the last cell-cell communication
  call. Before, a centered `compute_cell_communication` was followed by uncentered interacting cell
  scores unless the argument was repeated. Both also warn about the gene-pair library size as
  `compute_cell_communication` does, and using `umi_counts_obs_key` with the RESOLVI denoised layer
  (per-cell fractions, not counts) now warns.
- {func}`scviva.tl.harreman.hs.compute_local_correlation` with `permutation_test=True` runs each
  permutation over the same gene blocks as the observed statistic, so `gene_chunk_size` and
  `chunk_memory_gb` also bound the memory of the permutation test. Single-pass results are
  unchanged; chunked permuted statistics agree to round-off.
- `calculate_super_module_scores` builds the graph operators once per call instead of once per
  super-module, and the danb centering allocates one fewer genes x cells temporary; results are
  unchanged.
- `compute_ct_cell_communication` uses less memory and work in its permutation loop: the
  three-dimensional weight tensor is no longer built (D and the second moments come from the
  per-pair blocks) and loop-invariant work is done once. Results are unchanged.
- `get_ct_cell_communication_results` no longer takes `genes` and `cells` (both were ignored).
  With `fix_gp=True` and `test="both"`, the parametric statistics, which are documented as invalid
  under that null, now use the default null.

### Fixed

- `compute_gene_pairs` kept the gene pairs of an earlier call on the same AnnData (it only set
  `uns["gene_pairs"]`, `uns["gene_pairs_per_metabolite"]`, `uns["cell_type_pairs"]` and
  `uns["gene_pairs_per_ct_pair"]` when absent), so a second call after changing the gene filters,
  the database or the cell-type pairs silently tested the old pairs. They are now replaced, and
  the cell-type tables are removed by a call with `ct_specific=False`.
- `read_h5ad` returned the gene indices of `uns["gene_pairs_ind_per_ct_pair"]` and
  `uns["gene_pairs_ind_per_ct_pair_sig"]` as strings (`"3"`, `["1", "2"]`); they are integers
  again, as before `write_h5ad`.
- Non-parametric `compute_interacting_cell_scores` ran out of GPU memory on real data: it held
  four cells x gene pairs x `M` permutation-score tensors on the device (7 GiB each for the
  ResolVI tutorial with `n_permutations=1000`) and copied them to
  `uns["interacting_cell_results"]["np"]["gp"|"m"]["perm_cs_a"|"perm_cs_b"]`, which nothing read.
  The permutation loop now keeps only the per-cell exceedance counts, so memory no longer grows
  with `M`, and it runs two sparse products per permutation instead of four. The `perm_cs_a` /
  `perm_cs_b` entries are no longer stored; scores, p-values and FDRs are unchanged. With
  `check_analytic_null=True` the per-permutation Z and p-value arrays are held on the host.
- Parametric `compute_interacting_cell_scores`: homomeric pairs (the same gene or complex on both
  sides) took the second moment of the whole graph (`Wtot2`) as their per-cell second moment, so
  their per-cell Z was about 0 and never significant (SD 0.01 on null data). They now use the
  cell's own second moment, like the other pairs (SD 1.0 on null data). Complexes, which are tuples
  there, were not recognised as homomeric (SD 0.5). Homomeric complexes are also recognised
  regardless of gene order when the scores are halved. `compute_cell_communication` results are
  unchanged.
- `pl.vision.plot_vision_de_results` read `uns["one_vs_all_*"]` tables that nothing writes and
  raised a `KeyError` after `compute_differential_expression`. It now plots the tables that
  method stores (`uns["vision_signature_differential"][var]`, and the numeric table of
  `uns["vision_meta_differential"][var]`).
- `plot_ct_interacting_cell_scores(deconv_adata=...)` raised a `KeyError` (it looked for the
  scores in `uns`; they are in `obsm`). The scores of the deconvolved rows are now summed per spot
  (`obs["barcodes"]`) and plotted on the spots of `adata`, which is no longer modified.
- `compute_interaction_module_correlation(only_sig_values=True)` failed with `AttributeError:
  'numpy.ndarray' object has no attribute 'columns'`. Each interaction is now correlated over the
  cells where it is significant (fewer than 3 such cells: coefficient 0, p-value 1).
- `figsize` had no effect in `plot_interacting_cell_scores` and
  `plot_ct_interacting_cell_scores`; each map is now drawn on a figure of that size (default
  `(10, 10)`).
- `compute_interaction_module_correlation` and `integrate_vision_hotspot_results` both stored
  their correlation method in `uns["cor_method"]`, so the colorbar label of one plot followed the
  last call of the other. They now store `uns["interaction_module_correlation_method"]` and
  `uns["sig_mod_correlation_method"]`; the plots still read `uns["cor_method"]` from older objects.
- `compute_local_autocorrelation(accelerator=...)` was accepted and ignored; passing it now emits
  a `FutureWarning` (use `device`).
- The colorbar label of the Harreman clustered heatmaps (`local_correlation_plot`,
  `average_local_correlation_plot`, `module_score_correlation_plot`,
  `plot_interaction_module_correlation`) is set on the colorbar itself; the search for it picked
  the last axis of the figure.
- `scviva.tl.vision.rank_genes_groups` with the Wilcoxon test (the default, used by
  `VisionAnalysis.compute_differential_expression` and `compute_one_vs_one_de`) gave every gene
  or signature of a group the same score and p-value under pandas 3. The rank sums were taken
  with `np.sum` on a DataFrame, which in pandas 3 sums over all cells and features. They are now
  summed per feature. Results from pandas 2 are unchanged.
- `HarremanAnalysis.compute_cell_communication(mode="cell_type")` no longer fails with a
  `KeyError` under pandas 3 when `setup()` was given a `sample_key`. The cell types of each
  sample were selected from a Series by position with `[]`, which pandas 3 treats as labels.
- The parametric test of Harreman's `compute_ct_cell_communication` is calibrated with `fix_ct`.
  The second moment used gene a at the receiver cell and only the diagonal of the conditional
  variance; it is now the full conditional variance sum_j (sum_i w_ij x_a,i)^2. The null also
  uses the exact permutation mean and variance of the score (gene b permuted within the receiver
  cell type), and metabolite scores include the covariances between their gene pairs. Before,
  with spatially autocorrelated genes the false-positive rate at alpha = 0.05 was 0.11–0.27, and
  for genes not expressed in the receiver cell type Z was the raw score (false-positive rate
  about 0.5); with `model="bernoulli"`, 90% of the tests on an 857-cell dataset were called
  significant. Without `fix_ct`, metabolite results were mildly anti-conservative for
  co-expressed genes (up to 0.09) and are corrected the same way. Parametric Z-scores, p-values
  and FDRs of the cell-type-aware test should be recomputed. Scores and second moments are now
  stored in float64 (they were rounded to float32; Z moves by less than 1e-6). The
  non-parametric test is unchanged. Known limitation: without `fix_ct`, `model="bernoulli"` is
  conservative for genes absent from the sender cell type. The docstrings now recommend the
  non-parametric test for sparse genes or small regions.
- `compute_ct_cell_communication` no longer fails with `ValueError: Length of values ... does
  not match length of index` when cell-type pairs test different gene pairs (per-cell-type gene
  filtering), and no longer attaches results to the wrong rows when `subset_gene_pairs` is in a
  different order from `uns["gene_pairs"]`. Metabolites are reported only where one of their gene
  pairs is tested, and the BH FDR is computed over tested entries only.
- `compute_ct_interacting_cell_scores` no longer drops gene pairs that involve a complex (37% of
  the significant pairs in our test data): complexes were lists in `uns` but tuples in the list
  of significant pairs, so they never matched. Existing scores are unchanged; the complex pairs
  are added.
- `check_analytic_null=True` with `test="non-parametric"` raised `UnboundLocalError` in
  `compute_cell_communication`, `compute_ct_cell_communication` and
  `compute_interacting_cell_scores`. It now raises a `ValueError` saying that it needs
  `test="both"`, and warns with `test="parametric"`, where it has no effect.
- `compute_interacting_cell_scores(check_analytic_null=True)` failed with an `IndexError` on
  every call: the analytic null of the per-cell scores used the gene-pair Z function. It now uses
  the per-cell one, as the parametric branch does.
- `fix_gp=True` with the parametric test now raises (`test="parametric"`) or warns
  (`test="both"`), and `select_significant_interactions(ct_aware=True, test="parametric")` raises
  on `fix_gp` results: under the label-shuffle null of `fix_gp`, the parametric mean and variance
  are wrong (false-positive rate up to 0.3). Use the non-parametric test with `fix_gp`.
- Hotspot `compute_local_correlation` and `compute_local_autocorrelation` no longer crash or return
  zeros on large inputs on CPU. With the CSR weights (see Changed), torch's CPU
  sparse CSR x dense product fails once its output exceeds 2**31 - 1 elements: it segfaults, or
  returns zeros for every row past that point. Pairwise local correlation reaches this at about
  2,150 genes for 1 million cells; a 952,000-bead Slide-seq colon section with 2,868 genes
  segfaulted. On CPU, these products are now split over output columns, so each piece stays under the
  limit. Results are unchanged. CUDA was not affected.
- `SpatialStereoscope.from_rna_model` accepts spatial data whose genes are a subset of the genes
  of the reference `RNAStereoscope` model, in any order: the gene-specific parameters of the
  reference are matched by gene name. Before, the parameters were used as they were, so a subset
  failed in `train()` with a broadcasting error and reordered genes were silently mismatched.
  Genes absent from the reference now raise a `ValueError` that says how many genes are shared.
  This makes pretrained scvi-hub references usable on spatial data that lacks some of their genes.
- `DestVI.from_rna_model` checks that the spatial data has the same genes, in the same order, as
  the reference `CondSCVI` model and raises a `ValueError` with the gene counts and the fix.
  Before, only the number of genes was compared, so different or reordered genes with the same
  count were silently mismatched. A subset is not accepted, because the CondSCVI decoder
  normalizes expression over all of its genes.
- {func}`scviva.tl.harreman.tl.compute_knn_graph`: cells at identical coordinates (zero
  distance) are now neighbors, as in Hotspot. Before, the zero distances were dropped while
  building the weights (and the per-sample graph), so coincident cells got no edge. Results
  change only for data with coincident cells: in a 952k-bead Slide-seq colon dataset one such
  pair moved autocorrelation Z by at most 0.006 for the 40 genes expressed in the two beads and
  by at most 8e-5 for all other genes; significant genes and modules were unchanged.
- `compute_knn_graph(sample_key=None)` and `HarremanAnalysis.setup(sample_key=None)` remove a
  `sample_key` left by an earlier call, which made every statistic center per sample. It is
  removed only once the new graph is built, so a call that raises keeps it with the graph it
  belongs to.
- `compute_knn_graph` no longer recomputes `obsp["weights"]` from an `obsp["distances"]` it did
  not build (e.g. from `sc.pp.neighbors`, overwriting the weights of a `tree`); a
  `distances_obsp_key` missing from `obsp` raises a `KeyError`, and a call without
  `compute_neighbors_on_key`, `distances_obsp_key` or `tree` raises a `ValueError`.
- Exact kNN (scikit-learn, cuML) gave `n_neighbors + 1` neighbors to cells with more than
  `n_neighbors` others at the same coordinates (e.g. deconvolved cells at a spot centroid); every
  cell now has exactly `n_neighbors`, as with pynndescent.
- `compute_neighbors_from_distances(sample_key=...)` keeps explicit zero distances (cells at
  identical coordinates), as without `sample_key`, and the intra-spot distances of deconvolved
  cells are set to `spot_diameter / 2` in `compute_neighbors` too (they were added to the existing
  distance).
- `ResolVI.setup_anndata(..., prepare_data=True)` now stores each cell's true k nearest spatial
  neighbors in `obsm["index_neighbor"]`, with squared Euclidean distances in
  `obsm["distance_neighbor"]`. Before, the scanpy distance graph was squared with `**`, which on
  a sparse matrix is the matrix power, so cells got neighbors of neighbors (almost no overlap
  with the true spatial kNN). Neighbors cached in an AnnData by an older release are recomputed
  on the next `setup_anndata` call. resolVI models trained with `prepare_data=True` should be
  retrained.
- `ResolVI.setup_anndata(..., prepare_data=True)` no longer stores a cell as its own spatial
  neighbor. With more than a few thousand cells (scanpy's approximate search), or with
  rapids-singlecell, the neighbor graph holds each cell's zero distance to itself, so the cell
  took the first of its `n_neighbors` slots and the farthest true neighbor was dropped. On a
  117,000-cell Xenium section this raised the mean inferred diffusion proportion from 0.04 to
  0.38. Cached neighbors are recomputed on the next `setup_anndata` call, and resolVI models
  trained on such data with `prepare_data=True` should be retrained.
- `pip install "scviva-tools[all]"` works on macOS and Windows again. The RAPIDS packages in the
  `rapids`, `rapids-cuda12` and `rapids-cuda13` extras (cuML, cuGraph, cuPy, rapids-singlecell)
  are now installed only on Linux, the only platform RAPIDS supports. Before, `[all]` pulled in
  `cupy`, whose source build fails on macOS with `Error: macOS is no longer supported`.
- `import scviva` now loads the `data`, `external`, `model`, `module`, `train` and `utils`
  subpackages, as `import scvi` does, so `scviva.model.ResolVI`, `scviva.external.Tangram`
  and similar paths work without a separate import. Before, they raised
  `AttributeError: module 'scviva' has no attribute 'model'` unless the submodule had already
  been imported elsewhere, for example by `from scviva.model._resolvi import ResolVI`.
- {meth}`scviva.tl.HarremanAnalysis.setup` is several hundred times faster under pandas 3:
  about 4 s instead of 20–45 min on a 2,600-spot Visium section with 31k genes. Under pandas 3,
  `AnnData.var_names` is backed by Arrow strings, and the interaction-database builders
  (`extract_lr_pairs`, `build_LR_matrix` and `extract_transporter_info` in
  `scviva.tools.harreman.preprocessing.database`) called `Series.isin` against it once per
  interaction, which re-converts the whole gene index on every call. Gene membership is now
  checked against a set. The resulting tables are unchanged.
- Ligand-receptor interactions are grouped under their CellChat `pathway_name` again in
  {meth}`scviva.tl.HarremanAnalysis.compute_cell_communication`, in both `"standard"` and
  `"cell_type"` mode. The relabeling used a chained assignment, which pandas 3 copy-on-write
  turns into a silent no-op, so metabolite-level results and `adata.uns["gene_pair_dict"]` were
  keyed by individual interaction names (e.g. `CCL19_CCR7`) instead of pathways.
- `HarremanAnalysis(adata, model=resolvi_model)` now uses the denoised expression of the model
  for the cell communication scores. The output of `model.get_normalized_expression()` was stored
  in `adata.layers["harreman_denoised"]`, but `compute_cell_communication` read `adata.X`, so the
  model had no effect on the results. The layer is now the default layer of
  `compute_cell_communication` unless a `layer_key` is passed. It holds normalized expression, not
  counts, so `filter_genes`, `compute_gene_pairs` and Hotspot keep reading `layer_key` (`adata.X`
  by default), and only the non-parametric test applies to it: the parametric test gives Z scores
  close to zero on this layer. `test="parametric"` on the denoised layer now raises a `ValueError`
  in `compute_cell_communication`, `compute_interacting_cell_scores` and
  `select_significant_interactions`, and `test="both"` warns; use `test="non-parametric"` (see the
  Notes of {class}`scviva.tl.HarremanAnalysis`). Results of analyses that passed a resolVI model
  change.
- The `_UP` and `_DOWN` parts that `VisionAnalysis.load_signatures` and `ha.vs.load_signatures`
  add for signed signatures now respect `min_signature_genes`. Before, only the combined
  signature was checked, so a part with fewer genes than the minimum (for example a `_DOWN` part
  with two genes) was scored. `split_signed_signatures` has a new keyword `min_signature_genes`
  for this; its default of 0 keeps every part, as before.
- {meth}`scviva.tl.VisionAnalysis.compute_differential_expression` no longer returns `NaN` in the
  `logfoldchanges` column of `adata.uns["vision_signature_differential"]`,
  `adata.uns["vision_protein_differential"]` and the numeric table of
  `adata.uns["vision_meta_differential"]`. The log2 fold change assumes log-normalized
  expression, and was undefined for signature scores (z-scores, which can be negative), numeric
  `adata.obs` columns with negative values and raw protein counts. For these tables the column
  now holds the difference of the group means (group minus rest). Numeric `adata.obs` columns are
  no longer log-transformed for this comparison, which does not change the rank-based test for
  values above -1.
  `scviva.tools.vision.rank_genes_groups` has a new argument `log_transformed` (default `True`)
  that selects this; gene-level differential expression is unchanged.
- `HarremanAnalysis.compute_interacting_cell_scores(mode="cell_type")` silently ignored
  `n_permutations` and `seed`; the cell-type-aware scores have no permutation step. Passing
  them now warns. In standard mode the defaults are unchanged (1000 and 42).
- `compute_ct_cell_communication` and `compute_ct_interacting_cell_scores` summed another
  cell-type pair's gene pairs into a metabolite score when `uns["cell_type_pairs"]` and
  `uns["gene_pairs_per_ct_pair"]` differed in order or keys (e.g. after trimming the cell-type
  pairs, or when `subset_gene_pairs` left a cell-type pair without gene pairs, which also raised a
  `KeyError`). On CPU the masking also overwrote the gene-pair scores stored in `adata.uns`. The
  default pipeline, where both come from `compute_gene_pairs`, was not affected.
- With `fix_ct=None`, the parametric variance of a gene pair in a same-type cell-type pair (t, t)
  left out the reversed-edge term that the metabolite variance includes, so Z was too large by up
  to sqrt(2) for homomeric or co-expressed pairs (e.g. Z -2.65 instead of -1.87 for a pair whose
  permutation Z is -1.80). Z of pairs between different cell types is unchanged.
- `compute_ct_cell_communication` and `compute_ct_interacting_cell_scores` raised an `IndexError`
  with `sample_key` when a cell type was in no cell-type pair; centered non-parametric interacting
  cell scores are standardized within cell types, so they no longer depend on `test`.
- Invalid options (`model`, a missing `umi_counts_obs_key`, the analytic-null requirements) are
  checked before anything is written to `adata` in `compute_local_autocorrelation`,
  `compute_cell_communication` and `compute_ct_cell_communication`. The default `model=None` of
  `compute_local_autocorrelation` raises a clear `ValueError` (it failed later before), and
  `umi_counts_obs_key` is read as float64 there as in cell-cell communication.
- `compute_cell_communication(subset_gene_pairs=...)` failed with `ValueError: Length of values
  ... does not match length of index` for any proper subset: the result tables were built from
  all of `uns["gene_pairs"]`. They now list the tested gene pairs (`get_cell_communication_results`
  takes them as `gene_pairs`).
- VISION Wilcoxon `scores` are the AUC U / (n1 n2) in [0, 1], as in R VISION (`matrix_wilcox`)
  and `scipy.stats.mannwhitneyu`. They were the rank sum divided by n1 n2, without subtracting
  n1 (n1 + 1) / 2 (perfectly separated groups of 10 scored 1.55 and 0.55). The ranking of features
  within a group and the p-values are unchanged.
- `integrate_vision_hotspot_results` no longer emits a log2 `RuntimeWarning` for signature/module
  pairs that share no gene (the value stays `-inf`, with p-value 1).
- With `center_counts_for_np_test=True` and `test="both"`, the observed non-parametric scores
  of `compute_cell_communication`, `compute_ct_cell_communication` and both interacting-cell-score
  functions were copied from the parametric test even when `layer_key_np_test` differed from
  `layer_key_p_test`, so they did not match the permutations of the non-parametric layer. They are
  now scored on the non-parametric layer; results with the same layer for both tests are unchanged.
- `compute_interacting_cell_scores` on a deconvolution AnnData (`uns["barcode_key"]`) passed the
  spot barcodes as cell labels and failed with a `KeyError`; with no significant gene pair it now
  raises a clear `ValueError` instead of a torch error.

### Removed

- The `sparse` (pydata) dependency, used only for intermediate objects in the kNN graph code.

## [0.1.8] - 2026-10-28

### Changed

- **Harreman and VISION accessor methods now expose their real arguments.** The
  `ha.hs`, `ha.vs`, `ha.tl`, `ha.pl` (`HarremanAnalysis`) and `va.tl` (`VisionAnalysis`)
  methods were `(adata=None, **kwargs)` wrappers without docstrings, so `help()`, IDE
  tooltips and the API docs showed no arguments. They are now built by a new
  `scviva.tools._accessor.adata_delegate` helper that copies the signature and docstring
  of the forwarded function (`adata` optional, remaining arguments keyword-only). Call
  syntax is unchanged and existing code and tutorials keep working.
- Accessor classes renamed to public names and exported:
  `scviva.tools.harreman.HarremanHotspotAccessor`, `HarremanVisionAccessor`,
  `HarremanToolsAccessor`, `HarremanPlottingAccessor`, and
  `scviva.tools.vision.VisionToolsAccessor`.
- Fix {meth}`scviva.model.DestVI.from_rna_model` with a {class}`scvi.model.CondSCVI` trained with
  the default `prior="normal"`: it raised a `KeyError` when `prior` was not passed explicitly and
  a `TypeError` because the VampPrior from {meth}`scvi.model.CondSCVI.get_vamp_prior` was
  registered as numpy buffers. The VampPrior of {class}`scviva.module.MRDeconv` is now built from
  its buffers, so it follows the module to GPU and MPS devices.
- `pooch` and `igraph` are now imported lazily and guarded with the
  {func}`scvi.utils.dependencies` decorator, so `import scviva` no longer requires them.
  `pooch` is needed only by the Harreman dataset/database loaders
  (`load_visium_mouse_colon_dataset`, `load_slide_seq_human_lung_dataset`,
  `load_metabolic_genes`, `extract_transporter_info`, `extract_lr_pairs`) and `igraph` only
  by VISION clustering (`VisionAnalysis._cluster_cells`); calling them without the package
  installed raises a clear `ModuleNotFoundError` naming it. `igraph` moved from the core
  dependencies to the `tutorials` extra (`pooch` is already in the `spatial` extra).

### Documentation

- Expanded the installation page following the scvi-tools one: a "Prerequisites" section on
  creating a virtual environment with `conda` (Miniforge/Mamba) or `venv` (uv), GPU/PyTorch
  notes, the full list of optional extras (`cuda`, `metal`, `tpu`, `hub`, `vision`,
  `rapids-cuda12`, ...), Google Colab and Docker sections.
- Google Colab support for the tutorials: notebook pages now have an "Open in Colab" launch
  button (`launch_buttons` in `docs/conf.py`), and every tutorial starts with the same install
  cell that, only inside Colab, runs the [scvi-colab](https://github.com/scverse/scvi-colab)
  helper and installs `scviva-tools[tutorials]` plus the tutorial-specific packages. This
  replaces the previous per-notebook install cells, which either did not install scviva-tools
  (DiagVI) or installed packages outside of Colab as well.
- Tutorials no longer require `rapids_singlecell`. Each tutorial that uses it has a dedicated
  cell that sets `HAS_RSC` when `rapids_singlecell` is importable and a GPU is usable (so a CPU
  runtime on Google Colab is handled), and the neighbors/UMAP steps fall back to scanpy
  otherwise. Unused `import rapids_singlecell as rsc` lines were removed (cell2location,
  Stereoscope, Tangram, Harreman).
- New "Analysis accessors" section in the User API listing the accessor classes.
- Added an autosummary class template (`docs/_templates/autosummary/class.rst`) so class
  pages render full documentation for every method and attribute, not only a table of
  names. Methods that `scviva.module.*` classes inherit from `torch.nn.Module` are left
  out to keep those pages readable.
- User/Developer API pages now list every public object: `DIAGVI`, the VISION plotting
  functions (`scviva.pl.vision.*`), the `scviva.tools.vision` functions and containers,
  the Harreman hotspot/tools/preprocessing/datasets functions, and `scviva.utils`.
- Docstrings (text only, no signature or behavior changes): documented the missing
  constructor arguments of `DestVI`, `ResolVI`, `Tangram`, `nicheVAE`, `NicheDecoder`,
  `VisionResults` and the accessor classes; documented where `**kwargs` are forwarded in
  model constructors, `setup_anndata`/`from_rna_model`/`from_spatialdata` and other model
  methods, `VisionAnalysis.compute_latent_space`/`generate_projections`/`pool_cells`, and
  `scviva.tools.vision.rank_genes_groups`; fixed parameter names in docstrings that no
  longer matched the signature (`DestVI.from_rna_model` `**module_kwargs`, `Tangram`
  `sc_adata`, `NicheDecoder.forward` `*cat_list`).
- Fixed RST list formatting in the `calculate_super_module_scores`,
  `select_significant_interactions` and `DIAGVI.train` docstrings, and added the
  `Boyeau19` and `Ionides2008` references cited by inherited scvi-tools docstrings, so the
  docs build (`-W`) stays warning-free now that every method is rendered.
- Completed the remaining parameter documentation (text only, no signature changes) for
  the VISION plotting functions, `plot_interaction_module_correlation`,
  `plot_connectivity_distribution`, `VisionAnalysis` methods, `SCVIVA.setup_anndata` and
  `get_latent_representation`, `DIAGVI.from_spatialdata`/`predict_celltype`, the `JVAE`
  and `nicheVAE` module methods, `create_modules`, `rank_genes_groups`,
  `resolve_device`/`stats_dtype`, and the `setup_anndata` methods of `GIMVI` and the
  Stereoscope models; added docstrings to `DirichletDecoder.forward` and the
  `get_field_data` methods of the spatial data fields.

### Fixed

- `GIMVI.save(..., save_anndata=True, **anndata_write_kwargs)` now passes
  `anndata_write_kwargs` (e.g. `compression="gzip"`) to `AnnData.write`; they were
  previously accepted and silently ignored.
- `scviva.tools.vision.rank_genes_groups` now raises a clear `ValueError` for
  `method="t-test"`, `"t-test_overestim_var"` or `"logreg"`, which were advertised but
  never ported (they failed with an `AttributeError`). `method=None` now selects
  `"wilcoxon"` instead of the unported `"t-test"`. Signatures are unchanged.

## [0.1.7] - 2026-09-10

### Added

- **Native Apple Silicon (MPS) support for scviva-tools' own harreman/hotspot code.**
  `scviva.utils.resolve_device` now resolves `device="auto"` to `mps` (previously
  cuda→cpu only, so Mac GPUs were silently ignored). Since MPS has no float64 kernel
  support at all (a Metal hardware limitation, not a version gap), every
  local-correlation/-autocorrelation and cell-cell-communication routine that used to
  hard-code `torch.float64` now uses the new `scviva.utils.stats_dtype(device)` helper,
  which returns `float32` on `mps` and keeps `float64` on `cpu`/`cuda`. Models that
  train via scvi-tools' Lightning trainer (GimVI, DestVI, ResolVI, DiagVI, Stereoscope,
  Tangram, SCVIVA's NicheVAE) can train on `mps` once scvi-tools resolves
  `accelerator="mps"` — either passed explicitly, or via `accelerator="auto"` when the
  `SCVI_ALLOW_MPS_AUTO=1` environment variable is set. scvi-tools' own `auto` resolution
  deliberately keeps defaulting to `cpu` otherwise (see `scvi.model._utils.parse_device_args`)
  so existing users' behavior doesn't silently change; the new `test_mps.yaml` CI workflow
  (below) sets that variable so these models are actually exercised on `mps` in CI, not just
  the harreman/hotspot code. Verified end-to-end training on MPS for ResolVI and SCVIVA
  specifically, since both sample raw `torch`/`pyro`
  Gamma/Dirichlet/Poisson distributions (native MPS kernels as of torch 2.14) outside
  of `scvi.distributions`' own MPS guards. Also fixed `ResolVI.compute_dataset_dependent_priors`
  returning numpy `float64` scalars (`background_ratio`, `median_distance`, etc.) that
  `RESOLVAE` registers as buffers via `torch.tensor(...)`; on MPS this silently inherited
  float64 and crashed on `.to("mps")` during module setup — now cast to Python `float`,
  matching the existing `float(...)` idiom already used for
  `downsample_counts_mean`/`std` in `_resolvae.py`. Full test suite (271 tests) passes
  identically on CPU and MPS.

- Dedicated **MPS CI workflow** (`.github/workflows/test_mps.yaml`), mirroring scvi-tools'
  own `test_mps.yaml`: runs the full test suite on a real Apple Silicon GitHub-hosted
  runner (`macos-14`) with `SCVI_ALLOW_MPS_AUTO=1`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, and
  `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` so `accelerator="auto"`-trained models actually
  exercise `mps` instead of silently staying on `cpu`. Adds the corresponding
  `test-metal` hatch environment (`metal` + `spatial` features) to `pyproject.toml`,
  mirroring the existing `test-cuda` env. Gated the same way as `test_macos.yaml`/
  `test_cuda.yaml`: PR label (`mps tests`/`all tests`), daily schedule, or manual dispatch.

- **DiagVI** model (`scviva.external.diagvi.DIAGVI`), migrated from scvi-tools, for
  cross-modality alignment of paired spatial transcriptomics/proteomics data via a
  shared latent space with graph-guided and optimal-transport (Sinkhorn) losses;
  ships with two new tutorials (`DiagVI_spatial_transcriptomics`,
  `DiagVI_spatial_proteomics`). Its optional `geomloss`/`torch-geometric` dependencies
  are covered by the existing `scviva-tools[spatial]` extra.
- Shared `CyclicMultiDataLoader` (`scviva.model.utils._dataloaders`), consolidating
  the near-identical cyclic-batch dataloader previously duplicated between GIMVI and
  DiagVI.
- **VISION** signature-scoring and differential-expression toolkit
  (`scviva.tools.vision.VisionAnalysis`), ported from `visionpy`/R VISION
  :cite:p:`DeTomaso19` into scviva-tools with a subpackage layout mirroring
  Harreman's (`preprocessing/`, `tools/`, `phylo/`): per-cell signature
  scoring, KNN-graph autocorrelation (Geary's C), one-vs-all/one-vs-one
  differential expression, gene-importance ranking, signature clustering, and
  micro-clustering/meta-cluster pooling. Ships with a standalone
  `Vision_tutorial` notebook, a new VISION section in `DestVI_tutorial`, and
  a `docs/user_guide/models/vision.md` model page.
- **Harreman-VISION integration** (`scviva.tools.harreman.vision`,
  `HarremanAnalysis.vs`), letting VISION signature scores be computed on top
  of an existing Harreman KNN graph and cross-referenced against Harreman's
  Hotspot gene modules (`integrate_vision_hotspot_results`).
- `scviva.plotting.vision`: VISION-specific plotting functions, split out of
  `scviva.plotting.harreman` to mirror the `tools/vision` vs `tools/harreman`
  split.

### Changed

- **DiagVI** now built on `SpatialBaseModel` (`setup_spatialdata()`, RAPIDS
  backend support) instead of a standalone `BaseModelClass`.
- Docs theme: the default Read the Docs search panel was replaced with the
  scviva-tools logo; project scaffolding updated to scverse cookiecutter v0.8.
- CI: GitHub Actions workflows updated for Python 3.14; CUDA workflows no
  longer cache pip installs, avoiding repeated 10GB cache-quota evictions.
- **Docs builds now treat warnings as errors** (`sphinx-build -W`), enforced both on
  Read the Docs (`sphinx.fail_on_warning`) and in a new CI `docs` job, mirroring
  scvi-tools' own doc-build hardening. `myst_heading_anchors` enabled so in-page
  `[text](#anchor)` links resolve; deprecated `logo_only` theme option removed;
  PyTorch's intersphinx inventory URL updated to `docs.pytorch.org`.

### Fixed

- **VISION R-fidelity audit**: correctness and reproducibility fixes found by
  auditing the port against the original R VISION implementation:
  - Protein one-vs-all differential results were computed but discarded (only
    the storage key was written); now persisted
  - Degenerate two-site contingency tables now report "not significant" like
    R's `matrix_chisq`, instead of maximal significance
  - Gene importance now uses covariance (matching R's
    `evalSigGeneImportance`/`sigGeneInner`) instead of a scale-free Pearson
    correlation
  - Added R's Wilcoxon continuity correction to one-vs-all differential
    expression, with a defensive `p<=1` clip
  - Meta-variable one-vs-all differential now applies one joint BH-FDR across
    numeric and categorical tests per group, matching `clusterSigScores`
  - Signature clustering rewritten as a BIC-selected Gaussian mixture over
    significant signatures (approximating R's `Mclust` "EII"), replacing
    plain Ward/Euclidean clustering
  - `sig_norm_method` now threads into the Geary's C permutation-null
    background scoring (previously hardcoded), removing an unnormalized
    raw-matmul code path
  - Micro-clustering's `K`/`filter_threshold` defaults corrected to match R's
    actual formulas (5% of cells, no artificial floor)
  - `pool_metadata` now reports `0.0` (not `NaN`) for categorical levels a
    pool doesn't contain, matching R's `poolMetaData`
  - Fixed a `visionpy`-inherited bug in the dense-matrix path of
    `compute_signatures_anndata`: the z-score denominator divided variance by
    gene count before the square root, inflating scores by an extra
    `sqrt(n_genes)` factor relative to R and this module's own sparse path
  - `norm_data_key` input is now auto-detected as already log-transformed
    (and left alone) instead of being re-transformed; docstring corrected (R's
    actual contract is the opposite of what was documented)
  - `device="cpu"` now forces the deterministic scipy sparse path instead of a
    non-bit-reproducible multi-threaded dense PyTorch path; Louvain
    clustering, K-means readjustment, and permutation-null background
    generation are now all seeded via new `random_state` parameters (default
    `0`, so existing calls are unaffected)
- **VISION correctness**: fixed BH-FDR index scrambling and tie-correction/NaN
  bugs in `diffexp`, KNN self-loop bias, and several silent
  `use_raw`/signature-splitting regressions
- **VISION**: `_infer_obs_columns()` no longer treats all-unique
  non-categorical columns (e.g. barcode/identifier columns) as usable
  metadata, which previously crashed differential expression on real
  metadata; `compute_signature_scores()` now restores
  `adata.uns["signature_varm_key"]` after the permutation-null step instead of
  leaving it pointed at the transient random-signature set (which broke
  `integrate_vision_hotspot_results()`); `VisionAnalysis` now tracks whether
  it built `adata.obsp["weights"]` itself, so it correctly reuses an
  externally-built graph (e.g. from Harreman) instead of silently overwriting
  it
- **VISION**: `import scviva` no longer eagerly pulls in `diffexp` (and
  therefore scanpy); `rank_genes_groups` is now exposed lazily.
  `HarremanAnalysis.vs.compute_vision_signatures()` now has explicit defaults
  instead of forwarding `**kwargs`, fixing the no-arg legacy call path;
  `load_signatures()` now accepts a `varm_key` and writes to
  `adata.raw.varm[varm_key]` under `use_raw=True`, fixing a raw/non-raw
  gene-count mismatch crash; small (`<=5`) signature sets now get correctly
  aligned random-background cluster labels
- **VISION**: `compute_obs_df_scores()`/`_gearysc_for_dataframe()` no longer
  raise `ZeroDivisionError` on constant (zero-variance) numeric `obs`
  columns; these are now skipped and reported as "no detectable
  autocorrelation"
- **Harreman**: fixed `use_raw` crashes and silent bugs (`.raw.obs`,
  gene-subset views into `.raw.X`, a database-storage key mismatch) and
  unseeded RNGs across the hotspot, cell-communication, and KNN modules
- **DiagVI**: corrected reference-batch/libsize imputation, `mapping_df`
  collisions, and unlabeled-cell leakage into the classifier loss
- 31 pre-existing Sphinx warnings uncovered by the new `-W` build, all docs/type-hint
  only with no runtime behavior change:
  - Stale `:doc:` tutorial cross-refs in `DestVI`/`GIMVI`/`SCVIVA`/`RNAStereoscope`/
    `SpatialStereoscope`/`Tangram` docstrings pointed at a scvi-tools-style
    `tutorials/notebooks/...` path that doesn't match this repo's flat
    `docs/tutorials/` layout; also dropped a reference to an R tutorial that was
    never ported here
  - Malformed numpydoc bullet lists (missing blank line before/after) in
    `nicheVAE`'s and `SpatialPredictiveMixin`'s docstrings
  - `np.array`/`Union[np.array, None]` type annotations corrected to `np.ndarray`/
    `np.ndarray | None` in `_de_utils.py`/`_results_dataclass.py`; stray quote
    removed from a docstring summary line
  - Missing `Ingelfinger25` (CytoVI) BibTeX entry, copied from upstream scvi-tools'
    `references.bib`
  - `RESOLVAE`/`MRDeconv` removed from the `docs/api/developer.md` autosummary
    listing — these classes don't exist yet (tracked as future work), so
    autosummary failed to import them
  - `docs/architecture/index.md` added to the developer-docs toctree (was orphaned)
  - Cross-project refs to scvi-tools' own MrVI/CytoVI/scVI docs converted from
    broken local `{doc}` roles to plain external links
  - Three graphical-model SVGs referenced by `diagvi.md`/`stereoscope.md` were
    missing from this repo; imported from upstream scvi-tools'
    `docs/user_guide/models/figures/` into the same path here. One broken ref to a
    never-written `counterfactual_prediction` background page dropped

### Removed

- Confirmed-dead VISION code with no remaining call sites, found via a
  post-audit sweep: `tools/diffexp.py::_calc_frac()` (logic already computed
  inline elsewhere) and `_analysis.py::_pearson_cols()` (orphaned by the
  gene-importance fix above).

## [0.1.6] - 2026-07-08

### Fixed

- **Harreman**: pandas 3.0 always-on copy-on-write broke three in-place mutation sites
  that relied on `.values` returning a writable view:
  - `create_modules` raised `ValueError: underlying array is read-only` on
    `np.fill_diagonal`; now forces a real copy via `to_numpy(copy=True)`
  - `run_cell_communication_analysis` hit the same `fill_diagonal` failure on the
    symmetric LC Z-score matrix; now mutates a copy and writes it back via `.loc[:, :]`
  - `extract_lr_pairs` raised `ValueError: Length of indexer and values mismatch`
    because pandas 3.0's default Arrow-backed string dtype no longer allows storing
    variable-length arrays into single-element slots; ligand/receptor columns now use
    `to_numpy(dtype=object, copy=True)` to restore plain, guaranteed-writable
    object-array semantics

## [0.1.5] - 2026-07-06

### Added

- **Tangram** model for mapping scRNA-seq to spatial transcriptomics
  (`scviva.external.Tangram`), a PyTorch reimplementation supporting "cells" and
  "constrained" cell-to-spot mapping modes
- **Harreman** downstream tool for cell-cell communication and metabolic exchange
  analysis (`scviva.tl.harreman`, `scviva.pl.harreman`), integrating outputs from
  DestVI, ResolVI, and SCVIVA
- **`SpatialPredictiveMixin`**: unified predictive mixin shared by ResolVI and SCVIVA,
  replacing the ResolVI-only `ResolVIPredictiveMixin`
- **`scviva.tl`/`scviva.pl`** top-level namespace aliases, mirroring scanpy's
  `sc.tl`/`sc.pl` convention
- Dedicated CI job for optional/slow integration tests (real model training)

### Changed

- **Package renamed** from `spatialvi-tools` to `scviva-tools` on PyPI (import name
  `scviva` unchanged); docs and install instructions updated accordingly

### Fixed

- **Tangram**: gene-mismatch validation in `setup_mudata`, and `get_mapper_matrix`
  filtering under `constrained=True`
- **Harreman**: import/namespace bugs from the initial port that made the package
  unimportable, plus a broken plotting accessor and a model-recognition constant typo

## [0.1.3] - 2026-04-13

### Changed

- **Cleanup**: dropped dead code (MLflow/JAX settings, a stale config re-export, a
  trivial method alias, stale in-source dev comments) and simplified the lazy model map
- **Refactored** `SCVIVA`'s predictive methods to share a common decoder helper, and
  tidied up several module-level imports; moved a few internal modules under `utils/`
  for consistency with scvi-tools conventions

### Fixed

- `scikit-learn>=1.4` moved from test-only to core dependencies (required by SCVIVA/ResolVI
  at runtime); removed redundant `anndata`/`scanpy` test-extra pins

### Documentation

- Added installation guide, FAQ, API reference stubs, developer/contributing guides, and
  user-guide background/use-case pages

## [0.1.2] - 2026-04-12

### Fixed

- `RNADeconv.__init__`: read `model_kwargs['ct_weight']` instead of the incorrect
  `model_kwargs['ct_prop']`; the mismatched key caused a `KeyError` whenever
  `ct_weight` was passed, making class-reweighted training unusable
- `JVAE.generative`: replace `y.type.squeeze(-1)` with `y.squeeze(-1).long()` for the
  gene-label dispersion branch; `y.type` is Python's built-in `type()` bound on the
  tensor object, so any run with `dispersion='gene-label'` crashed before reaching
  the `one_hot` encoding
- Added regression tests for both fixes (all 78 tests pass)

## [0.1.1] - 2026-04-12

### Added

- **GIMVI** model for joint imputation of missing genes across paired scRNA-seq and
  spatial transcriptomics data, based on :cite:p:`Lopez19`
- **Stereoscope** model for probabilistic cell-type deconvolution of spatial
  transcriptomics spots (`spatialvi.external.Stereoscope`)
- Tutorials: `gimvi_tutorial`, `stereoscope_heart_LV_tutorial`,
  `cell2location_lymph_node_spatial_tutorial`, and `tangram_scvi_tools`
- Regression test suites for GIMVI and Stereoscope (upstream parity tests)

## [0.1.0] - 2026-03-25

### Added

- Initial package with DestVI, ResolVI, and scVIVA models
- `SpatialBaseModel` shared base infrastructure
- `SpatialNeighborhoodMixin` for neighbor graph computation (squidpy + RAPIDS backends)
- `SpatialDeconvolutionMixin` for cell-type deconvolution
- SpatialData integration via `setup_spatialdata()` and `from_spatialdata()`
- squidpy neighbor computation backend
- RAPIDS acceleration backend (`backend="rapids"`)
- Custom AnnData fields: `SpatialCoordsField`, `NeighborhoodGraphField`

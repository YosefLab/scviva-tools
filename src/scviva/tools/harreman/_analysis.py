from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from scviva.tools._accessor import adata_delegate
from scviva.tools.harreman._constants import (
    HARREMAN_DENOISED_LAYER,
    HARREMAN_LATENT_OBSM,
    HARREMAN_PARAMS_KEY,
    HARREMAN_UNS_KEY,
    MODEL_DESTVI,
    MODEL_RESOLVI,
    MODEL_SCVIVA,
    STEP_CCC,
    STEP_FILTER,
    STEP_GENE_PAIRS,
    STEP_ICS,
    STEP_SETUP,
    STEP_SIG,
    SUPPORTED_MODELS,
)
from scviva.tools.harreman._results import HarremanResults
from scviva.tools.harreman.preprocessing.database import (
    extract_interaction_db as _extract_interaction_db,
)
from scviva.tools.harreman.tools.cell_communication import (
    apply_gene_filtering as _apply_gene_filtering,
)
from scviva.tools.harreman.tools.cell_communication import (
    compute_cell_communication as _compute_cell_communication,
)
from scviva.tools.harreman.tools.cell_communication import (
    compute_ct_cell_communication as _compute_ct_cell_communication,
)
from scviva.tools.harreman.tools.cell_communication import (
    compute_ct_interacting_cell_scores as _compute_ct_interacting_cell_scores,
)
from scviva.tools.harreman.tools.cell_communication import (
    compute_gene_pairs as _compute_gene_pairs,
)
from scviva.tools.harreman.tools.cell_communication import (
    compute_interacting_cell_scores as _compute_interacting_cell_scores,
)
from scviva.tools.harreman.tools.cell_communication import (
    select_significant_interactions as _select_significant_interactions,
)
from scviva.tools.harreman.tools.cell_communication._stats import (
    check_analytic_null_standardization as _check_analytic_null_standardization,
)
from scviva.tools.harreman.tools.knn import compute_knn_graph as _compute_knn_graph

if TYPE_CHECKING:
    import os
    from typing import Literal

    import pandas as pd
    from anndata import AnnData
    from scvi.model.base import BaseModelClass

logger = logging.getLogger(__name__)

_STEP_PREREQUISITES: dict[str, str | None] = {
    STEP_SETUP: None,
    STEP_FILTER: STEP_SETUP,
    STEP_GENE_PAIRS: STEP_SETUP,
    STEP_CCC: STEP_GENE_PAIRS,
    STEP_ICS: STEP_CCC,
    STEP_SIG: STEP_CCC,
}


class HarremanAnalysis:
    """Downstream spatial metabolic cell-cell communication analysis.

    Parameters
    ----------
    adata
        Spatial AnnData. Must have neighbor coordinates in ``obsm``.
    model
        Optional trained scvi spatial model (RESOLVI, SCVIVA, DestVI).

        - DestVI: calls ``model.get_proportions()`` and attaches each cell-type
          proportion-weighted count matrix as ``adata.layers[cell_type]``. These layers are
          for your own use: no step of this class reads them. Cell-type-aware communication
          (``mode="cell_type"``) uses the labels in ``cell_type_key``. For communication between
          the deconvolved cell types of every spot, build the deconvolved AnnData with
          :func:`~scviva.tools.harreman.preprocessing.setup_deconv_adata_from_destvi` and test it
          with :func:`~scviva.tools.harreman.tools.compute_ct_cell_communication_posterior`.
        - RESOLVI: calls ``model.get_normalized_expression()`` and attaches as
          ``adata.layers[HARREMAN_DENOISED_LAYER]`` (``"harreman_denoised"``), e.g. for
          plotting or VISION. Every step, :meth:`compute_cell_communication` included, keeps
          reading ``layer_key`` (the observed counts in ``adata.X`` by default): see the Notes.
        - SCVIVA: calls ``model.get_latent_representation()`` and attaches as
          ``adata.obsm[HARREMAN_LATENT_OBSM]``.

        Model reference is dropped after extraction.
    layer_key
        Layer to use for counts. ``None`` uses ``adata.X``. A layer given here is used by
        every step, also with a model.

    Notes
    -----
    With a RESOLVI model, communication is tested on the observed counts, not on the denoised
    layer. On simulated segmentation errors and background in MERFISH colon data (transcripts
    leaked to neighbouring cells), the observed counts recovered the communication of the
    uncorrupted cells best, with both tests and with and without cell types; the denoised
    layer called about three times as many false gene pairs between cell types. The denoised
    layer is the output of ``model.get_normalized_expression()``: normalized expression (with
    the default ``library_size=1``, each gene's fraction of the expression of a cell), not
    counts. It can still be passed to :meth:`compute_cell_communication` through
    ``layer_key_np_test`` (a warning is emitted), and then only the non-parametric test
    applies to it:

    - The parametric test assumes standardized values. On this layer its Z scores scale
      with the values and are close to zero, so it would select nothing. When the
      parametric test would run on the denoised layer, ``test="parametric"`` raises a
      ``ValueError`` in :meth:`compute_cell_communication`,
      :meth:`compute_interacting_cell_scores` and :meth:`select_significant_interactions`,
      and ``test="both"`` warns.
    - :meth:`filter_genes`, :meth:`compute_gene_pairs` and the Hotspot steps (``ha.hs``)
      fit count models (``"danb"``, ``"bernoulli"``) or count the cells that express a
      gene, so they need counts.

    Lower-level functions are grouped under accessors that default to this
    object's AnnData:

    - ``ha.hs`` -- hotspot analysis, see :class:`~scviva.tools.harreman.HarremanHotspotAccessor`.
    - ``ha.vs`` -- VISION signatures, see :class:`~scviva.tools.harreman.HarremanVisionAccessor`.
    - ``ha.tl`` -- graph and interaction tools, see
      :class:`~scviva.tools.harreman.HarremanToolsAccessor`.
    - ``ha.pl`` -- plotting, see :class:`~scviva.tools.harreman.HarremanPlottingAccessor`.

    Examples
    --------
    Without model:

    >>> ha = HarremanAnalysis(adata)
    >>> ha.setup(compute_neighbors_on_key="spatial", species="human")
    >>> ha.filter_genes()
    >>> ha.compute_gene_pairs()
    >>> ha.compute_cell_communication()
    >>> ha.select_significant_interactions()
    >>> results = ha.results

    With DestVI model (the proportion-weighted layers are attached; cell-type-aware
    communication itself uses ``cell_type_key``):

    >>> ha = HarremanAnalysis(adata, model=destvi_model)
    >>> ha.setup(compute_neighbors_on_key="spatial", cell_type_key="cell_type")
    >>> ha.compute_gene_pairs()
    >>> ha.compute_cell_communication(mode="cell_type")

    With RESOLVI model (the denoised layer is attached; communication uses the counts):

    >>> ha = HarremanAnalysis(adata, model=resolvi_model)
    >>> ha.setup(compute_neighbors_on_key="spatial", species="human")
    >>> ha.compute_gene_pairs()
    >>> ha.compute_cell_communication()
    >>> ha.select_significant_interactions()
    """

    def __init__(
        self,
        adata: AnnData,
        model: BaseModelClass | None = None,
        layer_key: str | None = None,
    ) -> None:
        from anndata import AnnData as _AnnData

        if not isinstance(adata, _AnnData):
            raise TypeError(f"Expected AnnData, got {type(adata).__name__}")

        self._adata = adata
        self._layer_key = layer_key
        # The parametric-test layer of the last CCC run.
        self._ccc_p_test_layer: str | None = None
        self._completed_steps: set[str] = set()
        self._is_deconvolved = False
        self._ccc_mode: str | None = None

        if model is not None:
            self._apply_model_integration(model, adata)

        self._adata.uns.setdefault(HARREMAN_UNS_KEY, {HARREMAN_PARAMS_KEY: {}})

        self.hs = HarremanHotspotAccessor(self)
        self.vs = HarremanVisionAccessor(self)
        self.tl = HarremanToolsAccessor(self)
        self.pl = HarremanPlottingAccessor(self)

    # ── Model integration ──────────────────────────────────────────────────────

    def _apply_model_integration(self, model: BaseModelClass, adata: AnnData) -> None:
        model_type = type(model).__name__
        if model_type not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model type '{model_type}'. Supported: {SUPPORTED_MODELS}"
            )
        if model_type == MODEL_DESTVI:
            self._extract_destvi_outputs(model, adata)
            self._is_deconvolved = True
        elif model_type == MODEL_RESOLVI:
            self._extract_resolvi_outputs(model, adata)
        elif model_type == MODEL_SCVIVA:
            self._extract_scviva_outputs(model, adata)

    @staticmethod
    def _extract_destvi_outputs(model: BaseModelClass, adata: AnnData) -> None:
        """Attach cell-type proportion-scaled count layers from DestVI."""
        import numpy as np
        from scipy.sparse import issparse

        proportions = model.get_proportions()  # DataFrame (n_obs, n_labels)
        X = adata.X.toarray() if issparse(adata.X) else np.asarray(adata.X)
        for ct in proportions.columns:
            weights = proportions[ct].values[:, None]  # (n_obs, 1)
            adata.layers[ct] = X * weights
        logger.info(
            "HarremanAnalysis: attached %d DestVI cell-type layers.", len(proportions.columns)
        )

    @staticmethod
    def _extract_resolvi_outputs(model: BaseModelClass, adata: AnnData) -> None:
        """Attach denoised normalized expression from RESOLVI as a layer."""
        import numpy as np
        import pandas as pd

        denoised = model.get_normalized_expression()  # DataFrame (n_obs, n_vars)
        if isinstance(denoised, pd.DataFrame):
            adata.layers[HARREMAN_DENOISED_LAYER] = denoised.values
        else:
            adata.layers[HARREMAN_DENOISED_LAYER] = np.asarray(denoised)
        logger.info(
            "HarremanAnalysis: attached RESOLVI denoised layer '%s'; communication is tested "
            "on the counts (layer_key).",
            HARREMAN_DENOISED_LAYER,
        )

    @staticmethod
    def _extract_scviva_outputs(model: BaseModelClass, adata: AnnData) -> None:
        """Attach latent representation from SCVIVA for KNN construction."""
        latent = model.get_latent_representation()  # ndarray (n_obs, n_latent)
        adata.obsm[HARREMAN_LATENT_OBSM] = latent
        logger.info("HarremanAnalysis: attached SCVIVA latent representation.")

    # ── Setup ──────────────────────────────────────────────────────────────────

    def setup(
        self,
        compute_neighbors_on_key: str,
        species: Literal["human", "mouse"] = "human",
        database: Literal["transporter", "LR", "both"] = "both",
        n_neighbors: int | None = 30,
        neighborhood_radius: float | None = None,
        cell_type_key: str | None = None,
        sample_key: str | None = None,
        spot_diameter: int | None = None,
        extracellular_only: bool = True,
        use_directionality: bool = False,
        use_gpu: bool | None = None,
        transporter_db: pd.DataFrame | str | os.PathLike | None = None,
        heterodimer_info: pd.DataFrame | str | os.PathLike | None = None,
    ) -> None:
        """Register adata with HarremanDB and build the spatial proximity graph.

        Parameters
        ----------
        compute_neighbors_on_key
            Key in ``adata.obsm`` to use for KNN computation (e.g. ``"spatial"``).
        species
            ``"human"`` or ``"mouse"``.
        database
            Which database to load: ``"transporter"``, ``"LR"``, or ``"both"``.
        n_neighbors
            Number of nearest neighbors. Either this or ``neighborhood_radius`` required.
        neighborhood_radius
            Radius for neighborhood graph. Alternative to ``n_neighbors``.
        cell_type_key
            Key in ``adata.obs`` for cell types. Required for ``mode="cell_type"``.
        sample_key
            Key in ``adata.obs`` for sample/batch. ``None`` removes the sample key of an
            earlier call.
        spot_diameter
            Deprecated and ignored: ``HarremanAnalysis`` does not build a deconvolved
            (intra-spot) graph, the only place a spot diameter is used. For deconvolved data
            use ``scviva.tools.harreman.preprocessing.setup_deconv_adata``.
        extracellular_only
            Restrict HarremanDB to extracellular metabolites only. Does not apply to a
            ``transporter_db`` supplied by the user, which is used as is.
        use_directionality
            Label transporter genes as importers/exporters using the transport direction
            derived from genome-scale metabolic models (``Import_genes`` /
            ``Export_genes`` columns of HarremanDB). Importer–importer and
            exporter–exporter gene pairs are then not tested. If ``False`` (default),
            all transporter genes are treated as bidirectional.
        use_gpu
            ``None`` (default) tries the GPU neighbor search (cuML) and falls back to CPU.
            ``False`` forces CPU. ``True`` raises if the GPU is unavailable.
        transporter_db
            Your own transporter database, used instead of the bundled HarremanDB (with
            ``database="transporter"`` or ``"both"``): a DataFrame or the path to a CSV file in
            the HarremanDB format. Required columns: ``Metabolite`` and ``Gene`` (gene names
            separated by ``" / "``; ``"-"`` or an empty cell for none). Optional columns:
            ``Import_genes`` and ``Export_genes`` in the same format, required with
            ``use_directionality=True``. See
            :func:`scviva.tools.harreman.preprocessing.database.extract_transporter_info`.
        heterodimer_info
            Heterodimeric transporters, whose subunits are tested as one complex: a DataFrame
            or the path to a CSV file with columns ``Metabolite`` and ``Genes`` (a list of gene
            names, or its string form such as ``"['Slc3a1', 'Slc7a9']"``). If ``None``, the
            bundled heterodimers are used with HarremanDB, and none with a ``transporter_db``.
        """
        if spot_diameter is not None:
            import warnings

            warnings.warn(
                "HarremanAnalysis.setup(spot_diameter=...) has no effect and will be removed; "
                "a spot diameter is only used by setup_deconv_adata.",
                FutureWarning,
                stacklevel=2,
            )
        _extract_interaction_db(
            self._adata,
            species=species,
            database=database,
            extracellular_only=extracellular_only,
            use_directionality=use_directionality,
            transporter_db=transporter_db,
            heterodimer_info=heterodimer_info,
        )
        _compute_knn_graph(
            self._adata,
            compute_neighbors_on_key=compute_neighbors_on_key,
            n_neighbors=n_neighbors,
            neighborhood_radius=neighborhood_radius,
            sample_key=sample_key,
            use_gpu=use_gpu,
        )
        # Invalidate any downstream steps so re-running setup with new params doesn't
        # leave stale gene-pair or CCC results silently accepted.
        downstream = {STEP_FILTER, STEP_GENE_PAIRS, STEP_CCC, STEP_ICS, STEP_SIG}
        self._completed_steps -= downstream
        self._ccc_mode = None
        self._ccc_p_test_layer = None

        # Store run-specific keys under the harreman namespace to avoid collisions
        # with other scvi tools that write to the same top-level uns keys.
        harreman_ns = self._adata.uns[HARREMAN_UNS_KEY]
        if cell_type_key is not None:
            harreman_ns["cell_type_key"] = cell_type_key
        if sample_key is not None:
            harreman_ns["sample_key"] = sample_key
        else:
            # A sample key from an earlier setup() no longer applies (the graph is not split).
            harreman_ns.pop("sample_key", None)

        harreman_ns[HARREMAN_PARAMS_KEY].update(
            {
                "species": species,
                "database": database,
                "layer_key": self._layer_key,
                "compute_neighbors_on_key": compute_neighbors_on_key,
                "cell_type_key": cell_type_key,
                "sample_key": sample_key,
            }
        )
        self._completed_steps.add(STEP_SETUP)
        logger.info(
            "HarremanAnalysis: setup complete (species=%s, database=%s).", species, database
        )

    # ── Prerequisite checking ──────────────────────────────────────────────────

    def _require(self, step: str) -> None:
        prereq = _STEP_PREREQUISITES.get(step)
        if prereq is not None and prereq not in self._completed_steps:
            raise RuntimeError(
                f"{step}() requires {prereq}() to be run first. "
                f"Call ha.{prereq}() before continuing."
            )

    @staticmethod
    def _warn_denoised_np_layer(test: str, layer: str | None) -> None:
        """Warn when the non-parametric test runs on the RESOLVI denoised layer."""
        if layer != HARREMAN_DENOISED_LAYER or test == "parametric":
            return
        import warnings

        warnings.warn(
            f"compute_cell_communication: the non-parametric test runs on layer "
            f"'{HARREMAN_DENOISED_LAYER}' (RESOLVI normalized expression). In a benchmark with "
            "simulated segmentation errors it called about three times as many false gene "
            "pairs between cell types as the observed counts; prefer the counts "
            "(layer_key_np_test=None).",
            UserWarning,
            stacklevel=3,
        )

    @staticmethod
    def _check_parametric_layer(test: str, layer: str | None, step: str) -> None:
        """Refuse the parametric test on the RESOLVI denoised layer (warn for ``"both"``)."""
        if layer != HARREMAN_DENOISED_LAYER or test == "non-parametric":
            return
        message = (
            f"{step}(test='{test}'): the parametric test does not apply to layer "
            f"'{HARREMAN_DENOISED_LAYER}', which holds RESOLVI normalized expression, not "
            "counts. Its Z scores scale with the values and are close to zero, so it selects "
            "nothing. Use test='non-parametric'."
        )
        if test == "parametric":
            raise ValueError(message)
        import warnings

        warnings.warn(
            message + " The parametric results are computed but should not be used.",
            UserWarning,
            stacklevel=3,
        )

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def adata(self) -> AnnData:
        """The working AnnData object."""
        return self._adata

    @property
    def results(self) -> HarremanResults:
        """Typed view over the analysis results stored in ``adata.uns``."""
        if STEP_SETUP not in self._completed_steps:
            raise RuntimeError("No results available. Run ha.setup() first, then analysis steps.")
        return HarremanResults.from_adata_uns(self._adata.uns, self._ccc_mode)

    @property
    def is_deconvolved(self) -> bool:
        """True if model-extracted cell-type proportion layers are present."""
        return self._is_deconvolved

    @property
    def is_set_up(self) -> bool:
        """True if setup() has been called."""
        return STEP_SETUP in self._completed_steps

    def __repr__(self) -> str:
        steps = sorted(self._completed_steps)
        return (
            f"HarremanAnalysis("
            f"is_set_up={self.is_set_up}, "
            f"is_deconvolved={self.is_deconvolved}, "
            f"completed_steps={steps})"
        )

    # ── Analysis steps ────────────────────────────────────────────────────────

    def filter_genes(
        self,
        model: Literal["danb", "bernoulli", "normal", "none"] = "danb",
        feature_elimination: bool = False,
        threshold: float = 0.2,
        autocorrelation_filt: bool = False,
        expression_filt: bool = False,
        de_filt: bool = False,
        device: str | None = None,
        umi_counts_obs_key: str | None = None,
        verbose: bool = False,
    ) -> None:
        """Filter genes before gene pair computation.

        No filter is enabled by default: at least one of ``feature_elimination``,
        ``autocorrelation_filt``, ``expression_filt`` or ``de_filt`` has to be set to
        ``True``. Otherwise the genes are left as they are and a warning is logged.

        Parameters
        ----------
        model
            Expression model for autocorrelation-based filtering.
        feature_elimination
            Filter genes expressed in fewer than ``threshold`` fraction of cells.
        threshold
            Minimum fraction of cells expressing a gene.
        autocorrelation_filt
            Keep only genes with significant local autocorrelation.
        expression_filt
            Keep only genes expressed in each cell type.
        de_filt
            Keep only genes differentially expressed between cell types.
        device
            PyTorch device string. ``None`` uses auto-selection.
        umi_counts_obs_key
            Column of ``adata.obs`` with the per-cell library size used by the
            expression model of the autocorrelation filter (e.g. ``"total_counts"``).
            ``None`` (default) uses the per-cell sum over the database genes only, as
            before; a warning is emitted.
        verbose
            Print progress.
        """
        self._require(STEP_FILTER)
        if not (feature_elimination or autocorrelation_filt or expression_filt or de_filt):
            logger.warning(
                "HarremanAnalysis: filter_genes() was called with no filter enabled, so no "
                "gene is filtered. Set at least one of feature_elimination, "
                "autocorrelation_filt, expression_filt or de_filt to True."
            )
        _apply_gene_filtering(
            adata=self._adata,
            layer_key=self._layer_key,
            cell_type_key=self._adata.uns[HARREMAN_UNS_KEY].get("cell_type_key"),
            model=model,
            feature_elimination=feature_elimination,
            threshold=threshold,
            autocorrelation_filt=autocorrelation_filt,
            expression_filt=expression_filt,
            de_filt=de_filt,
            umi_counts_obs_key=umi_counts_obs_key,
            device=device if device is not None else "auto",
            verbose=verbose,
        )
        self._completed_steps.add(STEP_FILTER)

    def compute_gene_pairs(
        self,
        cell_type_pairs: list | None = None,
        ct_specific: bool = True,
        fix_ct: str | None = None,
        verbose: bool = False,
    ) -> None:
        """Compute local correlations for gene pairs in the metabolite database.

        Requires ``setup()`` to have been called.

        Parameters
        ----------
        cell_type_pairs
            List of ``(ct_a, ct_b)`` tuples. If ``None``, uses all pairs.
        ct_specific
            Restrict gene pairs to cell-type-relevant combinations.
        fix_ct
            Fix one cell type across all pairs.
        verbose
            Print progress messages.
        """
        self._require(STEP_GENE_PAIRS)
        _compute_gene_pairs(
            adata=self._adata,
            layer_key=self._layer_key,
            cell_type_key=self._adata.uns[HARREMAN_UNS_KEY].get("cell_type_key"),
            cell_type_pairs=cell_type_pairs,
            ct_specific=ct_specific,
            fix_ct=fix_ct,
            verbose=verbose,
        )
        self._completed_steps.add(STEP_GENE_PAIRS)

    def compute_cell_communication(
        self,
        mode: Literal["standard", "cell_type"] = "standard",
        model: str | None = None,
        n_permutations: int = 1000,
        seed: int = 42,
        test: Literal["parametric", "non-parametric", "both"] = "both",
        mean: Literal["algebraic", "geometric"] = "algebraic",
        layer_key_p_test: str | None = None,
        layer_key_np_test: str | None = None,
        center_counts_for_np_test: bool = False,
        check_analytic_null: bool = False,
        subset_gene_pairs: list | None = None,
        subset_metabolites: list | None = None,
        fix_gp: bool = False,
        device: str | None = None,
        umi_counts_obs_key: str | None = None,
        verbose: bool = False,
    ) -> None:
        """Compute ligand-receptor / metabolite CCC scores.

        Requires ``compute_gene_pairs()`` to have been called. Forwards to
        :func:`~scviva.tools.harreman.tools.compute_cell_communication` (``mode="standard"``)
        or :func:`~scviva.tools.harreman.tools.compute_ct_cell_communication`
        (``mode="cell_type"``).

        Parameters
        ----------
        mode
            ``"standard"`` for cell-type-agnostic analysis or ``"cell_type"``
            for cell-type-stratified analysis.
        model
            Expression normalization model.
        n_permutations
            Number of permutations for the non-parametric test.
        seed
            Random seed for reproducibility.
        test
            Statistical test to run.
        mean
            Averaging method for multi-gene interactions.
        layer_key_p_test
            Layer to use for the parametric test. Defaults to the layer set at
            construction time (``layer_key``).
        layer_key_np_test
            Layer to use for the non-parametric test. Same default as
            ``layer_key_p_test``. Pass a different value from ``layer_key_p_test`` to use
            separate layers (e.g. raw counts vs log-norm).
        center_counts_for_np_test
            Standardize the values of the non-parametric test with ``model``. Also the
            default of :meth:`compute_interacting_cell_scores`.
        check_analytic_null
            Evaluate the permutation scores with the parametric moments. Requires
            ``test="both"``, ``center_counts_for_np_test=True`` and the same layer for both
            tests (``ValueError`` otherwise).
        subset_gene_pairs
            Restrict the analysis to these gene pairs.
        subset_metabolites
            Restrict the analysis to these metabolites. ``mode="cell_type"`` only.
        fix_gp
            Keep gene pairs fixed and shuffle cell-type labels in the permutation test.
            ``mode="cell_type"`` only, non-parametric test only.
        device
            PyTorch device string. ``None`` uses the underlying default.
        umi_counts_obs_key
            Column of ``adata.obs`` with the per-cell library size used by the
            expression model (e.g. ``"total_counts"``). ``None`` (default) uses the
            per-cell sum over the gene-pair genes only, as before; a warning is emitted
            when that sum enters the parametric test or centering. Also used by
            :meth:`compute_interacting_cell_scores`. Not meant for the RESOLVI denoised
            layer (per-cell fractions, not counts).
        verbose
            Print progress.

        Raises
        ------
        ValueError
            If ``test="parametric"`` would run on the RESOLVI denoised layer (``test="both"``
            warns instead). See the Notes of :class:`HarremanAnalysis`. Also if
            ``subset_metabolites`` or ``fix_gp`` is passed with ``mode="standard"``, or
            ``check_analytic_null`` is set without its requirements.
        KeyError
            If ``umi_counts_obs_key`` is not a column of ``adata.obs``.
        """
        self._require(STEP_CCC)
        if mode not in ("standard", "cell_type"):
            raise ValueError(f"mode must be 'standard' or 'cell_type', got '{mode}'")
        if mode == "standard" and (subset_metabolites is not None or fix_gp):
            raise ValueError(
                "subset_metabolites and fix_gp are only supported with mode='cell_type'."
            )
        if umi_counts_obs_key is not None and umi_counts_obs_key not in self._adata.obs:
            raise KeyError(f"umi_counts_obs_key {umi_counts_obs_key!r} not found in adata.obs.")

        resolved_model = model if model is not None else "none"
        p_test_layer = layer_key_p_test if layer_key_p_test is not None else self._layer_key
        np_test_layer = layer_key_np_test if layer_key_np_test is not None else self._layer_key
        self._check_parametric_layer(test, p_test_layer, "compute_cell_communication")
        self._warn_denoised_np_layer(test, np_test_layer)
        if check_analytic_null and test == "both":
            # Checked here for both modes, before anything runs.
            _check_analytic_null_standardization(
                center_counts_for_np_test, p_test_layer, np_test_layer
            )

        kwargs = {
            "adata": self._adata,
            "layer_key_p_test": p_test_layer,
            "layer_key_np_test": np_test_layer,
            "model": resolved_model,
            "center_counts_for_np_test": center_counts_for_np_test,
            "subset_gene_pairs": subset_gene_pairs,
            "M": n_permutations,
            "seed": seed,
            "test": test,
            "mean": mean,
            "check_analytic_null": check_analytic_null,
            "device": device,
            "verbose": verbose,
            "umi_counts_obs_key": umi_counts_obs_key,
        }
        if mode == "cell_type":
            _compute_ct_cell_communication(
                **kwargs,
                cell_type_key=self._adata.uns[HARREMAN_UNS_KEY].get("cell_type_key"),
                subset_metabolites=subset_metabolites,
                fix_gp=fix_gp,
            )
        else:
            _compute_cell_communication(**kwargs)

        self._ccc_mode = mode
        self._ccc_p_test_layer = p_test_layer
        self._completed_steps.add(STEP_CCC)

    def compute_interacting_cell_scores(
        self,
        mode: Literal["standard", "cell_type"] = "standard",
        test: Literal["parametric", "non-parametric", "both"] = "both",
        restrict_significance: Literal["gene pairs", "metabolites", "both"] = "both",
        compute_significance: Literal["parametric", "non-parametric", "both"] | None = "both",
        center_counts_for_np_test: bool | None = None,
        check_analytic_null: bool = False,
        n_permutations: int | None = None,
        seed: int | None = None,
        device: str | None = None,
        verbose: bool = False,
    ) -> None:
        """Compute per-cell interaction scores.

        Requires ``compute_cell_communication()`` to have been called. The expression
        model, mean, layers and ``umi_counts_obs_key`` are those of that call.

        Parameters
        ----------
        mode
            ``"standard"`` or ``"cell_type"`` matching the CCC mode used.
        test
            Which test scores to compute.
        restrict_significance
            Which significant interactions to use from CCC results.
        compute_significance
            Which tests get per-cell p-values and FDR (``None``: scores only).
            ``mode="standard"`` only: the cell-type-aware scores have no significance.
        center_counts_for_np_test
            Standardize the values of the non-parametric test with the expression model.
            ``None`` (default) uses the value of :meth:`compute_cell_communication`.
        check_analytic_null
            Evaluate the permutation scores with the per-cell parametric moments. Requires
            ``test="both"``, ``compute_significance="both"``, centering and the same layer
            for both tests. ``mode="standard"`` only.
        n_permutations
            Permutations for the non-parametric test (``mode="standard"`` only; default 1000).
            The cell-type-aware scores have no permutation step, so it is ignored there.
        seed
            Random seed for the permutations (``mode="standard"`` only; default 42).
        device
            PyTorch device string.
        verbose
            Print progress.

        Raises
        ------
        ValueError
            If ``check_analytic_null=True`` with ``mode="cell_type"``. Non-default
            ``compute_significance``, ``n_permutations`` or ``seed`` with ``mode="cell_type"``
            warn, as they are not used there.
        """
        self._require(STEP_ICS)
        if mode not in ("standard", "cell_type"):
            raise ValueError(f"mode must be 'standard' or 'cell_type', got '{mode}'")
        self._check_parametric_layer(
            test, self._ccc_p_test_layer, "compute_interacting_cell_scores"
        )
        if self._ccc_mode is not None and mode != self._ccc_mode:
            import warnings

            warnings.warn(
                f"compute_interacting_cell_scores(mode='{mode}') does not match "
                f"compute_cell_communication(mode='{self._ccc_mode}'). "
                "Results may be inconsistent.",
                UserWarning,
                stacklevel=2,
            )
        if center_counts_for_np_test is None:
            center_counts_for_np_test = self._adata.uns.get("center_counts_for_np_test", False)

        if mode == "cell_type":
            if check_analytic_null:
                raise ValueError(
                    "check_analytic_null is not supported with mode='cell_type': the "
                    "cell-type-aware interacting cell scores have no significance test."
                )
            ignored = {
                name: value
                for name, value, default in [
                    ("compute_significance", compute_significance, "both"),
                    ("n_permutations", n_permutations, None),
                    ("seed", seed, None),
                ]
                if value != default
            }
            if ignored:
                import warnings

                warnings.warn(
                    f"compute_interacting_cell_scores(mode='cell_type') ignores {ignored}: the "
                    "cell-type-aware interacting cell scores have no significance test.",
                    UserWarning,
                    stacklevel=2,
                )
            _compute_ct_interacting_cell_scores(
                adata=self._adata,
                center_counts_for_np_test=center_counts_for_np_test,
                test=test,
                restrict_significance=restrict_significance,
                device=device,
                verbose=verbose,
            )
        else:
            _compute_interacting_cell_scores(
                adata=self._adata,
                center_counts_for_np_test=center_counts_for_np_test,
                test=test,
                restrict_significance=restrict_significance,
                compute_significance=compute_significance,
                M=1000 if n_permutations is None else n_permutations,
                seed=42 if seed is None else seed,
                check_analytic_null=check_analytic_null,
                device=device,
                verbose=verbose,
            )
        self._completed_steps.add(STEP_ICS)

    def select_significant_interactions(
        self,
        fdr_threshold: float = 0.05,
        test: Literal["parametric", "non-parametric"] = "parametric",
        use_fdr: bool = True,
        ct_aware: bool | None = None,
    ) -> None:
        """Filter to statistically significant interactions.

        Requires ``compute_cell_communication()`` to have been called.

        Parameters
        ----------
        fdr_threshold
            Significance cutoff.
        test
            Which test results to filter on. For sparse genes or small regions (few
            neighbouring cells between two cell types), prefer ``"non-parametric"`` (needs
            ``compute_cell_communication(test="both")`` or ``"non-parametric"``): the
            parametric p-value is a normal approximation, and for sparse genes the score
            distribution is skewed, so the parametric tail is anti-conservative.
        use_fdr
            Use FDR or raw p-values.
        ct_aware
            Whether to filter the cell-type-aware results. ``None`` (default) follows the
            ``mode`` of the last :meth:`compute_cell_communication` call (``True`` for
            ``mode="cell_type"``).

        Raises
        ------
        ValueError
            If ``test="parametric"`` and the parametric test of
            :meth:`compute_cell_communication` ran on the RESOLVI denoised layer.
        """
        self._require(STEP_SIG)
        self._check_parametric_layer(
            test, self._ccc_p_test_layer, "select_significant_interactions"
        )
        if ct_aware is None:
            ct_aware = self._ccc_mode == "cell_type"
        _select_significant_interactions(
            adata=self._adata,
            ct_aware=ct_aware,
            test=test,
            use_FDR=use_fdr,
            threshold=fdr_threshold,
        )
        self._completed_steps.add(STEP_SIG)


# ── Accessor classes ───────────────────────────────────────────────────────────


class HarremanHotspotAccessor:
    """Hotspot analysis methods accessible as ``ha.hs.<method>``.

    Created automatically by :class:`~scviva.tools.harreman.HarremanAnalysis`;
    users do not instantiate it directly.

    Parameters
    ----------
    ha
        The analysis object whose AnnData is used when ``adata`` is not passed.
    """

    def __init__(self, ha: HarremanAnalysis) -> None:
        self._ha = ha

    def _resolve(self, adata: AnnData | None) -> AnnData:
        return adata if adata is not None else self._ha._adata

    _HS = "scviva.tools.harreman.hotspot"
    compute_local_autocorrelation = adata_delegate(_HS, "compute_local_autocorrelation")
    compute_local_correlation = adata_delegate(_HS, "compute_local_correlation")
    create_modules = adata_delegate(_HS, "create_modules")
    calculate_module_scores = adata_delegate(_HS, "calculate_module_scores")
    group_modules_by_correlation = adata_delegate(_HS, "group_modules_by_correlation")
    calculate_super_module_scores = adata_delegate(_HS, "calculate_super_module_scores")
    compute_top_scoring_modules = adata_delegate(_HS, "compute_top_scoring_modules")
    integrate_vision_hotspot_results = adata_delegate(
        "scviva.tools.harreman.vision",
        "integrate_vision_hotspot_results",
        note=(
            "Deprecated alias for ``ha.vs.integrate_vision_hotspot_results``, kept for "
            "backward compatibility with code written before it moved to ``ha.vs``."
        ),
        deprecated=(
            "ha.hs.integrate_vision_hotspot_results is deprecated and will be removed; use "
            "ha.vs.integrate_vision_hotspot_results."
        ),
    )
    del _HS


class HarremanVisionAccessor:
    """VISION signature analysis methods accessible as ``ha.vs.<method>``.

    Created automatically by :class:`~scviva.tools.harreman.HarremanAnalysis`;
    users do not instantiate it directly.

    Parameters
    ----------
    ha
        The analysis object whose AnnData is used when ``adata`` is not passed.
    """

    def __init__(self, ha: HarremanAnalysis) -> None:
        self._ha = ha

    def _resolve(self, adata: AnnData | None) -> AnnData:
        return adata if adata is not None else self._ha._adata

    def load_signatures(
        self,
        adata: AnnData | None = None,
        split_signed: bool = True,
        varm_key: str = "signatures",
        use_raw: bool = False,
        min_signature_genes: int = 5,
        **kwargs,
    ) -> None:
        """Load gene signatures into ``adata.varm``.

        Forwards to :func:`~scviva.tools.vision.load_signatures`, then optionally
        splits signed signatures with :func:`~scviva.tools.vision.split_signed_signatures`.

        Parameters
        ----------
        adata
            AnnData to use. Defaults to the AnnData held by the analysis object.
        split_signed
            Whether to split signed signatures into up/down parts after loading.
        varm_key
            Key in ``adata.varm`` where the gene x signature matrix is stored.
        use_raw
            Whether to use ``adata.raw`` for gene matching.
        min_signature_genes
            Minimum number of matching genes required to keep a signature. Also
            applied to the ``_UP``/``_DOWN`` parts when ``split_signed=True``.
        **kwargs
            Forwarded to :func:`~scviva.tools.vision.load_signatures`
            (e.g. ``gmt_files``, ``dicts``, ``sig_gene_threshold``).
        """
        from scviva.tools.vision.tools.signature import load_signatures, split_signed_signatures

        resolved = self._resolve(adata)
        load_signatures(
            resolved,
            varm_key=varm_key,
            use_raw=use_raw,
            min_signature_genes=min_signature_genes,
            **kwargs,
        )
        if split_signed:
            split_signed_signatures(
                resolved,
                varm_key=varm_key,
                use_raw=use_raw,
                min_signature_genes=min_signature_genes,
            )

    def signatures_from_file(self, adata: AnnData | None = None, **kwargs) -> None:
        """Alias for :meth:`load_signatures`.

        Parameters
        ----------
        adata
            AnnData to use. Defaults to the AnnData held by the analysis object.
        **kwargs
            Forwarded to :meth:`load_signatures` of this accessor (e.g.
            ``split_signed``, ``varm_key``, ``use_raw``, ``gmt_files``).
        """
        self.load_signatures(adata, **kwargs)

    def compute_vision_signatures(
        self,
        adata: AnnData | None = None,
        norm_data_key: str | None = None,
        signature_varm_key: str = "signatures",
        signature_names_uns_key: str | None = None,
        **kwargs,
    ) -> None:
        """Alias for :meth:`analyze_vision` with ``scores_only=True``.

        Computes per-cell signature scores only (no KNN graph or
        autocorrelation).

        Parameters
        ----------
        adata
            AnnData to use. Defaults to the AnnData held by the analysis object.
        norm_data_key
            Expression layer to use (``None`` uses ``adata.X``, ``"use_raw"``
            uses ``adata.raw.X``, any other string is looked up in
            ``adata.layers``).
        signature_varm_key
            Key in ``adata.varm`` for the gene x signature weight matrix.
        signature_names_uns_key
            Key in ``adata.uns`` for custom signature column names.
        **kwargs
            Forwarded through :meth:`analyze_vision` to
            :func:`~scviva.tools.vision.tools.signature.compute_signatures_anndata`
            (e.g. ``device``, ``batch_size``, ``sig_norm_method``).
        """
        self.analyze_vision(
            adata,
            norm_data_key=norm_data_key,
            signature_varm_key=signature_varm_key,
            signature_names_uns_key=signature_names_uns_key,
            scores_only=True,
            **kwargs,
        )

    integrate_vision_hotspot_results = adata_delegate(
        "scviva.tools.harreman.vision", "integrate_vision_hotspot_results"
    )

    def analyze_vision(
        self,
        adata: AnnData | None = None,
        norm_data_key: str | None = None,
        signature_varm_key: str = "signatures",
        signature_names_uns_key: str | None = None,
        scores_only: bool = False,
        with_differential_expression: bool = False,
        setup_kwargs: dict | None = None,
        **kwargs,
    ) -> None:
        """Run VISION analysis on the AnnData object.

        Delegates to :class:`~scviva.tools.vision.VisionAnalysis` so this
        accessor and the standalone ``vision`` package share one
        implementation of the neighbor-weight graph, signature scoring, and
        autocorrelation logic.

        Parameters
        ----------
        adata : AnnData, optional
            AnnData object to analyse. Defaults to ``ha._adata``.
        norm_data_key : str or None, default None
            Expression layer to use (``None`` uses ``adata.X``, ``"use_raw"``
            uses ``adata.raw.X``, any other string is looked up in
            ``adata.layers``).
        signature_varm_key : str, default "signatures"
            Key in ``adata.varm`` for the gene x signature weight matrix.
            Signatures must already be loaded, e.g. via
            :meth:`load_signatures`/:meth:`signatures_from_file`.
        signature_names_uns_key : str or None, default None
            Key in ``adata.uns`` for custom signature column names.
        scores_only : bool, default False
            When ``True``, only per-cell signature scores are computed (no
            KNN graph or graph autocorrelation) — equivalent to calling
            :meth:`compute_vision_signatures` directly. Use this when the
            dataset does not yet have a neighbor graph anywhere in
            ``adata.obsp``.
        with_differential_expression : bool, default False
            When ``True`` (and ``scores_only=False``), also runs one-vs-all
            differential expression of signatures/metadata across clusters,
            per-signature gene importance, and the signature dendrogram
            (:meth:`~scviva.tools.vision.VisionAnalysis.compute_differential_expression`).
            This is the most expensive step; leave it off if you only need
            signature scores and their autocorrelation.
        setup_kwargs : dict, optional
            Forwarded to
            :meth:`~scviva.tools.vision.VisionAnalysis.setup` (e.g.
            ``compute_neighbors_on_key``, ``num_neighbors``, ``exact_knn``,
            ``tree``, ``lca_knn``, ``lca_min_size``). If omitted and
            ``adata.obsp["weights"]`` already exists — e.g. because
            :meth:`~scviva.tools.harreman.HarremanAnalysis.setup` already
            built a neighbor graph on this same ``adata`` — that existing
            graph is reused as-is instead of being rebuilt (and instead of
            silently overwriting it, since both tools happen to use the same
            ``obsp`` key).
        **kwargs
            When ``scores_only=True``, forwarded to
            :func:`~scviva.tools.vision.tools.signature.compute_signatures_anndata`
            (e.g. ``device``, ``batch_size``, ``sig_norm_method``). Ignored
            when ``scores_only=False`` — pass ``setup_kwargs`` instead.
        """
        resolved = self._resolve(adata)

        if scores_only:
            from scviva.tools.vision.tools.signature import compute_signatures_anndata

            compute_signatures_anndata(
                resolved,
                norm_data_key,
                signature_varm_key,
                signature_names_uns_key,
                **kwargs,
            )
            return

        from scviva.tools.vision import VisionAnalysis

        va = VisionAnalysis(resolved, norm_data_key=norm_data_key)
        va.attach_signatures(signature_varm_key)
        va.setup(**(setup_kwargs or {}))
        va.compute_signatures(signature_names_uns_key=signature_names_uns_key)
        if with_differential_expression:
            va.compute_differential_expression()


class HarremanToolsAccessor:
    """Tool methods accessible as ``ha.tl.<method>``.

    Created automatically by :class:`~scviva.tools.harreman.HarremanAnalysis`;
    users do not instantiate it directly.

    Parameters
    ----------
    ha
        The analysis object whose AnnData is used when ``adata`` is not passed.
    """

    def __init__(self, ha: HarremanAnalysis) -> None:
        self._ha = ha

    def _resolve(self, adata: AnnData | None) -> AnnData:
        return adata if adata is not None else self._ha._adata

    _TL = "scviva.tools.harreman.tools"
    compute_knn_graph = adata_delegate(_TL, "compute_knn_graph")
    compute_interaction_module_correlation = adata_delegate(
        _TL, "compute_interaction_module_correlation"
    )
    select_significant_interactions = adata_delegate(_TL, "select_significant_interactions")
    del _TL


class HarremanPlottingAccessor:
    """Plotting methods accessible as ``ha.pl.<method>``.

    Created automatically by :class:`~scviva.tools.harreman.HarremanAnalysis`;
    users do not instantiate it directly.

    Parameters
    ----------
    ha
        The analysis object whose AnnData is used when ``adata`` is not passed.
    """

    def __init__(self, ha: HarremanAnalysis) -> None:
        self._ha = ha

    def _resolve(self, adata: AnnData | None) -> AnnData:
        return adata if adata is not None else self._ha._adata

    _PL = "scviva.plotting.harreman"
    local_correlation_plot = adata_delegate(_PL, "local_correlation_plot")
    average_local_correlation_plot = adata_delegate(_PL, "average_local_correlation_plot")
    module_score_correlation_plot = adata_delegate(_PL, "module_score_correlation_plot")
    plot_interacting_cell_scores = adata_delegate(_PL, "plot_interacting_cell_scores")
    plot_ct_interacting_cell_scores = adata_delegate(_PL, "plot_ct_interacting_cell_scores")
    plot_interaction_module_correlation = adata_delegate(
        _PL, "plot_interaction_module_correlation"
    )
    plot_sig_mod_correlation = adata_delegate(_PL, "plot_sig_mod_correlation")
    plot_sig_mod_enrichment = adata_delegate(_PL, "plot_sig_mod_enrichment")
    del _PL

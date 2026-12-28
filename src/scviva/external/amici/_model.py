from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import torch
from scipy.spatial import KDTree
from scipy.stats import mannwhitneyu, norm
from scvi import REGISTRY_KEYS
from scvi.data import AnnDataManager
from scvi.data.fields import CategoricalObsField, LayerField, ObsmField
from scvi.model.base import UnsupervisedTrainingMixin, VAEMixin
from scvi.utils import setup_anndata_dsp
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests

from scviva.model.base._spatial_base import SpatialBaseModel

from ._constants import AMICI_REGISTRY_KEYS
from ._dataloader import NeighborAnnDataLoader, NeighborDataSplitter
from ._module import AMICIModule

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData

logger = logging.getLogger(__name__)


class AMICI(UnsupervisedTrainingMixin, SpatialBaseModel, VAEMixin):
    """Attention Mechanism Interpretation of Cell-cell Interactions :cite:p:`Hong25`.

    Predicts the expression of each (receiver) cell from its cell type and from its nearest
    neighbors of other cell types (senders), with cross-attention whose scores decrease with
    distance. The trained model gives the genes that depend on each sender cell type and the
    length scale of the interactions. Original code: https://github.com/azizilab/amici.

    Parameters
    ----------
    adata
        AnnData object registered with :meth:`~scviva.external.AMICI.setup_anndata`.
    **model_kwargs
        Keyword arguments of :class:`~scviva.external.amici.AMICIModule`.

    Examples
    --------
    >>> AMICI.setup_anndata(adata, labels_key="cell_type", spatial_key="spatial")
    >>> model = AMICI(adata)
    >>> model.train(callbacks=[AttentionPenaltyMonitor()])
    >>> scores = model.get_neighbor_ablation_scores()
    >>> interactions = model.get_interaction_matrix(scores)
    >>> length_scales = model.get_length_scales("Astro")

    Notes
    -----
    AMICI is patent pending (U.S. provisional application Serial No. 63/884,704, The Trustees of
    Columbia University in the City of New York).
    """

    _module_cls = AMICIModule
    _data_loader_cls = NeighborAnnDataLoader
    _data_splitter_cls = NeighborDataSplitter

    def __init__(self, adata: AnnData, **model_kwargs):
        super().__init__(adata)
        x = self.adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY)
        labels = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.LABELS_KEY)).ravel()
        n_genes, n_labels = self.summary_stats.n_vars, self.summary_stats.n_labels
        ct_means = np.zeros((n_labels, n_genes), dtype=np.float32)
        for label in np.unique(labels):
            ct_means[label] = np.asarray(x[np.flatnonzero(labels == label)].mean(axis=0)).ravel()

        self.module = self._module_cls(
            n_genes=n_genes,
            n_labels=n_labels,
            empirical_ct_means=torch.from_numpy(ct_means),
            **model_kwargs,
        )
        self._model_summary_string = (
            f"AMICI model with n_genes: {n_genes}, n_labels: {n_labels}, "
            f"n_heads: {self.module.n_heads}, n_neighbors: {self.n_neighbors}."
        )
        self.init_params_ = self._get_init_params(locals())

    @property
    def n_neighbors(self) -> int:
        """Number of neighbors of each cell."""
        return self.adata_manager.get_from_registry(AMICI_REGISTRY_KEYS.NN_IDX_KEY).shape[1]

    @staticmethod
    def _compute_neighbors(
        coords: np.ndarray,
        labels: np.ndarray,
        n_neighbors: int,
        radius: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Nearest neighbors of each cell among the cells with a different label."""
        nn_idx = np.zeros((len(coords), n_neighbors), dtype=np.int64)
        nn_dist = np.zeros((len(coords), n_neighbors), dtype=np.float32)
        for label in np.unique(labels):
            is_label = labels == label
            candidates = np.flatnonzero(~is_label)
            if len(candidates) < n_neighbors:
                raise ValueError(
                    f"`n_neighbors={n_neighbors}` is larger than the number of cells "
                    f"({len(candidates)}) with a label other than {label!r}."
                )
            nn = NearestNeighbors(n_neighbors=n_neighbors).fit(coords[candidates])
            dist, idx = nn.kneighbors(coords[is_label])
            idx = candidates[idx]
            if radius is not None:
                dist = np.clip(dist - radius[is_label][:, None] - radius[idx], 0, None)
            nn_idx[is_label] = idx
            nn_dist[is_label] = dist
        return nn_idx, nn_dist

    @classmethod
    @setup_anndata_dsp.dedent
    def setup_anndata(
        cls,
        adata: AnnData,
        labels_key: str,
        layer: str | None = None,
        spatial_key: str = "spatial",
        n_neighbors: int = 30,
        cell_radius_key: str | None = None,
        **kwargs,
    ) -> None:
        """%(summary)s.

        Finds the nearest neighbors of each cell among the cells of the other cell types and
        stores their indices and distances in ``adata.obsm``. All cells are assumed to share one
        coordinate system: sections must not overlap in ``adata.obsm[spatial_key]``.

        Parameters
        ----------
        %(param_adata)s
        %(param_labels_key)s
        %(param_layer)s
            The model has a Gaussian likelihood: use normalized, log-transformed expression.
        spatial_key
            Key in ``adata.obsm`` for the spatial coordinates.
        n_neighbors
            Number of neighbors of each cell. They should cover a slightly larger distance than
            the interactions of interest.
        cell_radius_key
            Key in ``adata.obs`` for the radius of each cell. If given, distances are measured
            between cell borders instead of centers.
        """
        if spatial_key not in adata.obsm:
            raise KeyError(f"{spatial_key!r} not found in `adata.obsm`.")
        setup_method_args = cls._get_setup_method_args(**locals())
        nn_idx, nn_dist = cls._compute_neighbors(
            np.asarray(adata.obsm[spatial_key]),
            adata.obs[labels_key].to_numpy(),
            n_neighbors,
            None if cell_radius_key is None else adata.obs[cell_radius_key].to_numpy(),
        )
        adata.obsm[AMICI_REGISTRY_KEYS.NN_IDX_KEY] = nn_idx
        adata.obsm[AMICI_REGISTRY_KEYS.NN_DIST_KEY] = nn_dist
        anndata_fields = [
            LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=False),
            CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, labels_key),
            ObsmField(AMICI_REGISTRY_KEYS.COORD_KEY, spatial_key),
            ObsmField(AMICI_REGISTRY_KEYS.NN_IDX_KEY, AMICI_REGISTRY_KEYS.NN_IDX_KEY),
            ObsmField(AMICI_REGISTRY_KEYS.NN_DIST_KEY, AMICI_REGISTRY_KEYS.NN_DIST_KEY),
        ]
        adata_manager = AnnDataManager(fields=anndata_fields, setup_method_args=setup_method_args)
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)

    def get_latent_representation(self, *args, **kwargs):
        """Not available: AMICI has no latent representation of the cells."""
        raise NotImplementedError(
            "AMICI has no latent representation. See `get_attention_patterns`, `get_nn_embed` "
            "and `get_predictions`."
        )

    @property
    def _label_names(self) -> np.ndarray:
        registry = self.adata_manager.get_state_registry(REGISTRY_KEYS.LABELS_KEY)
        return np.asarray(registry.categorical_mapping)

    def _label_codes(self, names: str | Sequence[str] | None) -> list[int]:
        """Codes of cell types, or of all cell types if ``names`` is ``None``."""
        label_names = list(self._label_names)
        if names is None:
            return list(range(len(label_names)))
        names = [names] if isinstance(names, str) else list(names)
        if unknown := [name for name in names if name not in label_names]:
            raise ValueError(f"Unknown cell types {unknown}; expected some of {label_names}.")
        return [label_names.index(name) for name in names]

    def _cell_labels(self, adata: AnnData) -> np.ndarray:
        manager = self.get_anndata_manager(adata, required=True)
        return np.asarray(manager.get_from_registry(REGISTRY_KEYS.LABELS_KEY)).ravel()

    def _neighbors(self, adata: AnnData) -> tuple[np.ndarray, np.ndarray]:
        manager = self.get_anndata_manager(adata, required=True)
        return (
            np.asarray(manager.get_from_registry(AMICI_REGISTRY_KEYS.NN_IDX_KEY)),
            np.asarray(manager.get_from_registry(AMICI_REGISTRY_KEYS.NN_DIST_KEY)),
        )

    def _iter_outputs(self, adata, indices, batch_size):
        """Iterate over minibatches and the outputs of the generative model."""
        for tensors in self._make_data_loader(adata, indices=indices, batch_size=batch_size):
            _, outputs = self.module(tensors, compute_loss=False)
            yield tensors, outputs

    @torch.inference_mode()
    def get_predictions(
        self,
        adata: AnnData | None = None,
        indices: Sequence[int] | None = None,
        batch_size: int | None = None,
        get_residuals: bool = False,
    ) -> np.ndarray:
        """Predict the expression of cells from their cell type and neighbors.

        Parameters
        ----------
        adata
            AnnData object. If ``None``, uses the model's registered adata.
        indices
            Cell indices. If ``None``, all cells are used.
        batch_size
            Minibatch size.
        get_residuals
            Return the part explained by the neighbors only, without the cell-type mean.

        Returns
        -------
        Array of shape ``(n_cells, n_genes)``.
        """
        self._check_if_trained(warn=True)
        adata = self._validate_anndata(adata)
        key = "residual" if get_residuals else "prediction"
        outputs = self._iter_outputs(adata, indices, batch_size)
        return np.concatenate([out[key].cpu().numpy() for _, out in outputs])

    @torch.inference_mode()
    def get_attention_patterns(
        self,
        adata: AnnData | None = None,
        indices: Sequence[int] | None = None,
        batch_size: int | None = None,
        flavor: Literal["vanilla", "value-weighted", "info-weighted", "gene-weighted"] = "vanilla",
    ) -> np.ndarray:
        """Attention of cells to each of their neighbors.

        The neighbors are in the order of ``adata.obsm["_amici_nn_idx"]``.

        Parameters
        ----------
        adata
            AnnData object. If ``None``, uses the model's registered adata.
        indices
            Cell indices. If ``None``, all cells are used.
        batch_size
            Minibatch size.
        flavor
            ``"vanilla"`` returns the attention weights. They sum to less than 1 over the
            neighbors; the rest is the attention to the dummy neighbor. The other flavors multiply
            them by the norm of the neighbor's value (``"value-weighted"``), of its projection by
            the output matrix (``"info-weighted"``) or of its projection on the genes
            (``"gene-weighted"``).

        Returns
        -------
        Array of shape ``(n_cells, n_heads, n_neighbors)``.
        """
        flavors = ("vanilla", "value-weighted", "info-weighted", "gene-weighted")
        if flavor not in flavors:
            raise ValueError(f"`flavor` must be one of {flavors}, got {flavor!r}.")
        self._check_if_trained(warn=True)
        adata = self._validate_anndata(adata)
        patterns = []
        for _, outputs in self._iter_outputs(adata, indices, batch_size):
            pattern = outputs["attention_patterns"][..., :-1]  # without the dummy neighbor
            if flavor != "vanilla":
                v = outputs["attention_v"]
                if flavor == "value-weighted":
                    norms = v.norm(dim=-1)
                else:
                    # Norm of a linear map of the values, from its Gram matrix: the projections
                    # themselves have one entry per gene.
                    proj = self.module.attention_layer.W_O
                    if flavor == "gene-weighted":
                        proj = torch.einsum("go,ohs->ghs", self.module.linear_head.weight, proj)
                    gram = torch.einsum("ohs,oht->hst", proj, proj)
                    norms = torch.einsum("bnhs,hst,bnht->bnh", v, gram, v).clamp(min=0).sqrt()
                pattern = pattern * norms.transpose(1, 2)
            patterns.append(pattern.cpu().numpy())
        return np.concatenate(patterns)

    @torch.inference_mode()
    def get_nn_embed(
        self,
        adata: AnnData | None = None,
        indices: Sequence[int] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Embedding of cells as neighbors (senders).

        Parameters
        ----------
        adata
            AnnData object. If ``None``, uses the model's registered adata.
        indices
            Cell indices. If ``None``, all cells are used.
        batch_size
            Minibatch size.

        Returns
        -------
        Array of shape ``(n_cells, n_nn_embed)``.
        """
        self._check_if_trained(warn=True)
        adata = self._validate_anndata(adata)
        loader = self._make_data_loader(adata, indices=indices, batch_size=batch_size)
        embeds = [
            self.module.nn_embed(tensors[REGISTRY_KEYS.X_KEY].to(self.device)).cpu().numpy()
            for tensors in loader
        ]
        return np.concatenate(embeds)

    @torch.inference_mode()
    def get_neighbor_ablation_scores(
        self,
        receiver_types: str | Sequence[str] | None = None,
        sender_types: str | Sequence[str] | None = None,
        head_idx: int | None = None,
        adata: AnnData | None = None,
        batch_size: int | None = None,
    ) -> pd.DataFrame:
        """Effect of removing the neighbors of a cell type on the predicted expression.

        For each pair of cell types, the attention to the senders is set to zero and the
        predictions for the receivers are compared to those of the full model. The significance of
        a gene comes from the correlation, across receivers, between the size of the contribution
        of the senders and the measured expression (one-sided), with Benjamini-Hochberg
        correction over the genes.

        Parameters
        ----------
        receiver_types
            Cell types of the receivers. If ``None``, all cell types are used.
        sender_types
            Cell types of the senders. If ``None``, all cell types are used.
        head_idx
            Use only this attention head. If ``None``, all heads are used.
        adata
            AnnData object. If ``None``, uses the model's registered adata.
        batch_size
            Minibatch size.

        Returns
        -------
        One row per receiver type, sender type and gene, with columns

        - ``contribution``: mean change of the predicted expression due to the senders,
        - ``error_increase``: increase of the mean squared error without the senders,
        - ``z_value``, ``pval`` and ``pval_adj``: significance of the gene,
        - ``gene_variance``: variance of the expression in the receivers.
        """
        self._check_if_trained(warn=True)
        adata = self._validate_anndata(adata)
        receivers, senders = self._label_codes(receiver_types), self._label_codes(sender_types)
        n_heads = self.module.n_heads
        if head_idx is not None and not 0 <= head_idx < n_heads:
            raise ValueError(f"`head_idx` must be between 0 and {n_heads - 1}, got {head_idx}.")
        heads = torch.ones(n_heads, device=self.device)
        if head_idx is not None:
            heads = torch.zeros_like(heads)
            heads[head_idx] = 1
        heads = heads[None, :, None]

        names = self._label_names
        cell_labels = self._cell_labels(adata)
        results = []
        for receiver in receivers:
            indices = np.flatnonzero(cell_labels == receiver)
            if len(indices) == 0:
                continue
            # Sums over the receivers, so that memory does not grow with the number of cells.
            sum_x = np.zeros((2, adata.n_vars))
            sums = {sender: np.zeros((5, adata.n_vars)) for sender in senders}
            for tensors in self._make_data_loader(adata, indices=indices, batch_size=batch_size):
                tensors = {key: value.to(self.device) for key, value in tensors.items()}
                x = tensors[REGISTRY_KEYS.X_KEY]
                inference_outputs = self.module.inference(
                    **self.module._get_inference_input(tensors)
                )
                generative_input = self.module._get_generative_input(tensors, inference_outputs)

                def predict(mask, generative_input=generative_input):
                    outputs = self.module.generative(**generative_input, pattern_mask=mask)
                    return outputs["prediction"].cpu().double().numpy()

                full = predict(heads)
                x = x.cpu().double().numpy()
                sum_x += np.stack([x.sum(0), np.square(x).sum(0)])
                nn_labels = tensors[AMICI_REGISTRY_KEYS.NN_LABELS_KEY]
                for sender in senders:
                    ablated = predict(heads * (nn_labels != sender).unsqueeze(1))
                    diff = full - ablated
                    size = np.abs(diff)
                    error = np.square(ablated - x) - np.square(full - x)
                    sums[sender] += np.stack(
                        [a.sum(0) for a in (diff, error, size, size**2, size * x)]
                    )

            n = len(indices)
            mean_x = sum_x[0] / n
            var_x = np.clip(sum_x[1] / n - mean_x**2, 0, None)
            for sender in senders:
                diff, error, size, size_sq, size_x = sums[sender] / n
                var_size = np.clip(size_sq - size**2, 0, None)
                z_value = _correlation_z_value(size_x - size * mean_x, var_size, var_x, n)
                pval = norm.sf(z_value)
                results.append(
                    pd.DataFrame(
                        {
                            "receiver": names[receiver],
                            "sender": names[sender],
                            "gene": np.asarray(adata.var_names),
                            "contribution": diff,
                            "error_increase": error,
                            "z_value": z_value,
                            "pval": pval,
                            "pval_adj": multipletests(pval, method="fdr_bh")[1],
                            "gene_variance": var_x,
                        }
                    )
                )
        if not results:
            raise ValueError("`adata` has no cells of the requested `receiver_types`.")
        return pd.concat(results, ignore_index=True)

    @staticmethod
    def get_interaction_matrix(
        ablation_scores: pd.DataFrame, significance_threshold: float = 0.05
    ) -> pd.DataFrame:
        """Number of genes that each sender cell type increases in each receiver cell type.

        Parameters
        ----------
        ablation_scores
            Result of :meth:`~scviva.external.AMICI.get_neighbor_ablation_scores`.
        significance_threshold
            Threshold on the adjusted p-values.

        Returns
        -------
        Number of genes with a significant and positive contribution, with senders as rows and
        receivers as columns.
        """
        df = ablation_scores
        significant = _is_interaction(df, significance_threshold)
        return (
            significant.groupby([df["sender"], df["receiver"]]).sum().unstack("receiver").fillna(0)
        ).astype(int)

    def get_segmentation_test(
        self,
        ablation_scores: pd.DataFrame,
        near_threshold: float = 20.0,
        far_threshold: float = 100.0,
        compare_near_senders: bool = False,
        significance_threshold: float = 0.05,
        adata: AnnData | None = None,
    ) -> pd.DataFrame:
        """Test whether genes attributed to an interaction could be segmentation artifacts.

        Transcripts of a sender that are assigned to a bordering receiver look like a response of
        the receiver. A gene passes the test if the receivers near a sender express it more than
        both distant senders and distant receivers (one-sided Mann-Whitney U tests).

        Parameters
        ----------
        ablation_scores
            Result of :meth:`~scviva.external.AMICI.get_neighbor_ablation_scores`. The genes with
            a significant and positive contribution are tested.
        near_threshold
            Largest distance between a receiver and a sender that interact, in the unit of the
            coordinates. The default is meant for micrometers.
        far_threshold
            Smallest distance of distant receivers and senders to the other cell type.
        compare_near_senders
            Also require a higher expression than in the senders near a receiver. This is
            stricter: it detects genes that only the senders near the receivers express, but also
            rejects true responses of genes that these senders express more.
        significance_threshold
            Threshold on the adjusted p-values of the ablation scores, to select the genes.
        adata
            AnnData object. If ``None``, uses the model's registered adata.

        Returns
        -------
        One row per tested receiver type, sender type and gene, with the p-value of each
        comparison and their maximum ``p_max``. A gene passes if ``p_max`` is low (the original
        study uses 0.05). It is NaN if one of the groups has fewer than 2 cells.
        """
        adata = self._validate_anndata(adata)
        manager = self.get_anndata_manager(adata, required=True)
        x = manager.get_from_registry(REGISTRY_KEYS.X_KEY)
        coords = np.asarray(manager.get_from_registry(AMICI_REGISTRY_KEYS.COORD_KEY))
        cell_labels = self._cell_labels(adata)

        def expression(cells, genes):
            values = x[cells][:, genes]
            return np.asarray(values.toarray() if hasattr(values, "toarray") else values)

        selected = ablation_scores[_is_interaction(ablation_scores, significance_threshold)]
        results = []
        for (receiver, sender), group in selected.groupby(["receiver", "sender"], observed=True):
            receivers, senders = (
                np.flatnonzero(cell_labels == code)
                for code in self._label_codes([receiver, sender])
            )
            df = group[["receiver", "sender", "gene"]].reset_index(drop=True)
            groups = {"p_distant_senders": [], "p_distant_receivers": []}
            near_receivers = []
            if len(receivers) and len(senders):
                to_sender = KDTree(coords[senders]).query(coords[receivers])[0]
                to_receiver = KDTree(coords[receivers]).query(coords[senders])[0]
                near_receivers = receivers[to_sender <= near_threshold]
                groups["p_distant_senders"] = senders[to_receiver >= far_threshold]
                groups["p_distant_receivers"] = receivers[to_sender >= far_threshold]
                if compare_near_senders:
                    groups["p_near_senders"] = senders[to_receiver <= near_threshold]
            testable = min(len(near_receivers), *map(len, groups.values())) > 1
            if testable:
                genes = adata.var_names.get_indexer(df["gene"])
                near = expression(near_receivers, genes)
            for name, cells in groups.items():
                df[name] = (
                    mannwhitneyu(near, expression(cells, genes), alternative="greater").pvalue
                    if testable
                    else np.nan
                )
            df["p_max"] = df[list(groups)].max(axis=1)
            results.append(df)
        if not results:
            return pd.DataFrame(columns=["receiver", "sender", "gene", "p_max"])
        return pd.concat(results, ignore_index=True)

    @torch.inference_mode()
    def get_counterfactual_attention(
        self,
        receiver_type: str,
        adata: AnnData | None = None,
        indices: Sequence[int] | None = None,
        batch_size: int | None = None,
    ) -> pd.DataFrame:
        r"""Attention of a receiver cell type to single neighbors, as a function of distance.

        At distance :math:`d`, a receiver with no other neighbor would attend to the sender with
        weight :math:`\sigma(\text{base_score} - \text{distance_coef} \cdot d - s_0)`, where
        :math:`\sigma` is the logistic function and :math:`s_0` the score of the dummy neighbor.

        Parameters
        ----------
        receiver_type
            Cell type of the receiver.
        adata
            AnnData object. If ``None``, uses the model's registered adata.
        indices
            Cell indices of the senders. If ``None``, all cells are used. Only cells that are a
            neighbor of at least one receiver are returned.
        batch_size
            Minibatch size.

        Returns
        -------
        One row per attention head and sender cell, with columns ``head``, ``sender_idx``,
        ``sender``, ``base_score`` and ``distance_coef``.
        """
        self._check_if_trained(warn=True)
        adata = self._validate_anndata(adata)
        (receiver,) = self._label_codes(receiver_type)
        cell_labels = self._cell_labels(adata)
        nn_idx, _ = self._neighbors(adata)
        senders = np.unique(nn_idx[cell_labels == receiver]).astype(int)
        if indices is not None:
            senders = np.intersect1d(senders, indices)
        senders = senders[cell_labels[senders] != receiver]
        if len(senders) == 0:
            raise ValueError(f"No neighbors of {receiver_type!r} cells in `adata`.")

        label = torch.tensor([[receiver]], device=self.device)
        base_scores, distance_coefs = [], []
        for tensors in self._make_data_loader(adata, indices=senders, batch_size=batch_size):
            # The cells of the minibatch are the neighbors of a single receiver.
            nn_x = tensors[REGISTRY_KEYS.X_KEY].to(self.device).unsqueeze(0)
            outputs = self.module.generative(
                label,
                **self.module.inference(label, nn_x),
                nn_dist=nn_x.new_zeros(nn_x.shape[:2]),
            )
            base_scores.append(outputs["attention_scores"][0].cpu().numpy())
            distance_coefs.append(outputs["pos_coefs"][0].T.cpu().numpy())
        n_heads = self.module.n_heads
        return pd.DataFrame(
            {
                "head": np.repeat(np.arange(n_heads), len(senders)),
                "sender_idx": np.tile(senders, n_heads),
                "sender": np.tile(self._label_names[cell_labels[senders]], n_heads),
                "base_score": np.concatenate(base_scores, axis=1).ravel(),
                "distance_coef": np.concatenate(distance_coefs, axis=1).ravel(),
            }
        )

    def get_length_scales(
        self,
        receiver_type: str,
        sender_types: str | Sequence[str] | None = None,
        attention_threshold: float = 0.5,
        min_receiver_fraction: float = 0.02,
        adata: AnnData | None = None,
        batch_size: int | None = None,
    ) -> pd.DataFrame:
        """Distance up to which a receiver cell type attends to each sender cell.

        The length scale is the distance at which the counterfactual attention (see
        :meth:`~scviva.external.AMICI.get_counterfactual_attention`) falls to
        ``attention_threshold``, or 0 if it is lower at any distance.

        Parameters
        ----------
        receiver_type
            Cell type of the receiver.
        sender_types
            Cell types of the senders. If ``None``, all other cell types are used.
        attention_threshold
            Attention at the length scale, between 0 and 1.
        min_receiver_fraction
            Set the length scales of a head and sender cell type to 0 if fewer receivers than this
            fraction have such a sender within the median length scale: the data then do not
            support the interaction.
        adata
            AnnData object. If ``None``, uses the model's registered adata.
        batch_size
            Minibatch size.

        Returns
        -------
        One row per attention head and sender cell, with columns ``head``, ``sender``,
        ``sender_idx`` and ``length_scale``, in the unit of the coordinates.
        """
        if not 0 < attention_threshold < 1:
            raise ValueError("`attention_threshold` must be between 0 and 1.")
        adata = self._validate_anndata(adata)
        (receiver,) = self._label_codes(receiver_type)
        if sender_types is not None and receiver in self._label_codes(sender_types):
            raise ValueError("`sender_types` cannot contain the `receiver_type`.")
        df = self.get_counterfactual_attention(receiver_type, adata=adata, batch_size=batch_size)
        if sender_types is not None:
            names = [sender_types] if isinstance(sender_types, str) else list(sender_types)
            df = df[df["sender"].isin(names)].reset_index(drop=True)

        logit = np.log((1 - attention_threshold) / attention_threshold)
        score = df["base_score"] - self.module.attention_dummy_score + logit
        unit = self.module.distance_kernel_unit_scale
        df["length_scale"] = (unit * score / df["distance_coef"]).clip(lower=0)

        cell_labels = self._cell_labels(adata)
        nn_idx, nn_dist = self._neighbors(adata)
        is_receiver = cell_labels == receiver
        nn_names = self._label_names[cell_labels[nn_idx[is_receiver].astype(int)]]
        nn_dist = nn_dist[is_receiver]
        for (_, sender), group in df.groupby(["head", "sender"]):
            within = (nn_names == sender) & (nn_dist < group["length_scale"].median())
            if within.any(axis=1).mean() < min_receiver_fraction:
                df.loc[group.index, "length_scale"] = 0.0
        return df[["head", "sender", "sender_idx", "length_scale"]]

    @torch.inference_mode()
    def get_gene_residual_contributions(
        self,
        adata: AnnData | None = None,
        indices: Sequence[int] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Contribution of cells, as neighbors, to the expression of a receiver at full attention.

        Parameters
        ----------
        adata
            AnnData object. If ``None``, uses the model's registered adata.
        indices
            Cell indices. If ``None``, all cells are used.
        batch_size
            Minibatch size.

        Returns
        -------
        Array of shape ``(n_cells, n_heads, n_genes)``.
        """
        self._check_if_trained(warn=True)
        adata = self._validate_anndata(adata)
        layer = self.module.attention_layer
        contributions = []
        for tensors in self._make_data_loader(adata, indices=indices, batch_size=batch_size):
            nn_embed = self.module.nn_embed(tensors[REGISTRY_KEYS.X_KEY].to(self.device))
            kv = self.module.kv_embed(nn_embed).unflatten(-1, (self.module.n_heads, -1))
            v = torch.einsum("nhd,shd->nhs", kv, layer.W_V) + layer.b_V
            out = layer.norm_o(torch.einsum("nhs,ohs->nho", v, layer.W_O))
            contributions.append(self.module.linear_head(out).cpu().numpy())
        return np.concatenate(contributions)


def _is_interaction(df: pd.DataFrame, significance_threshold: float) -> pd.Series:
    """Genes that the senders increase significantly in the receivers."""
    return (
        (df["pval_adj"] < significance_threshold)
        & (df["contribution"] > 0)
        & (df["sender"] != df["receiver"])
    )


def _correlation_z_value(
    cov: np.ndarray, var_a: np.ndarray, var_b: np.ndarray, n: int
) -> np.ndarray:
    """Test statistic of a correlation over ``n`` observations, 0 where it is not defined."""
    if n <= 2:
        return np.zeros_like(cov)
    scale = np.sqrt(var_a * var_b)
    corr = np.divide(cov, scale, out=np.zeros_like(cov), where=scale > 0)
    valid = np.abs(corr) < 1
    z_value = np.zeros_like(corr)
    z_value[valid] = corr[valid] * np.sqrt(n - 2) / np.sqrt(1 - corr[valid] ** 2)
    return z_value

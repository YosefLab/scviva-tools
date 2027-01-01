from __future__ import annotations

import torch
import torch.nn.functional as F
from scvi import REGISTRY_KEYS
from scvi.module.base import BaseModuleClass, LossOutput, auto_move_data
from torch import nn

from ._components import AttentionBlock, ResNetMLP
from ._constants import AMICI_REGISTRY_KEYS


class AMICIModule(BaseModuleClass):
    """Cross-attention between a receiver cell and its spatial neighbors :cite:p:`Hong25`.

    The expression of a cell is predicted as the mean expression of its cell type plus a residual
    explained by its neighbors. The attention score of a neighbor decreases linearly with its
    distance, with a slope that depends on the neighbor's expression, the receiver's cell type and
    the attention head.

    Parameters
    ----------
    n_genes
        Number of genes.
    n_labels
        Number of cell types.
    empirical_ct_means
        Mean expression of each cell type, shape ``(n_labels, n_genes)``.
    n_label_embed
        Dimension of the cell-type embedding.
    n_kv_dim
        Dimension of the key and value embedding, per head.
    n_query_embed_hidden
        Number of hidden units of the query network.
    n_query_dim
        Dimension of the query embedding, per head.
    n_nn_embed
        Dimension of the embedding of the neighbors' expression.
    n_nn_embed_hidden
        Number of hidden units of the neighbor expression network.
    n_pos_coef_mlp_hidden
        Number of hidden units of the distance coefficient network.
    n_head_size
        Dimension of the queries, keys and values.
    n_heads
        Number of attention heads.
    neighbor_dropout
        Probability to ignore a neighbor in training.
    attention_dummy_score
        Attention score of the dummy neighbor. Higher values make attention sparser.
    attention_penalty_coef
        Weight of the entropy penalty on the attention. See
        :class:`~scviva.external.amici.AttentionPenaltyMonitor` to change it during training.
    value_l1_penalty_coef
        Weight of the L1 penalty on the values.
    pos_coef_offset
        Offset of the distance coefficient, before the softplus.
    distance_kernel_unit_scale
        Unit of the distances: they are divided by this value.
    """

    def __init__(
        self,
        n_genes: int,
        n_labels: int,
        empirical_ct_means: torch.Tensor,
        n_label_embed: int = 32,
        n_kv_dim: int = 256,
        n_query_embed_hidden: int = 512,
        n_query_dim: int = 64,
        n_nn_embed: int = 256,
        n_nn_embed_hidden: int = 1024,
        n_pos_coef_mlp_hidden: int = 512,
        n_head_size: int = 16,
        n_heads: int = 4,
        neighbor_dropout: float = 0.1,
        attention_dummy_score: float = 3.0,
        attention_penalty_coef: float = 0.0,
        value_l1_penalty_coef: float = 0.0,
        pos_coef_offset: float = -2.0,
        distance_kernel_unit_scale: float = 1.0,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.n_labels = n_labels
        self.n_heads = n_heads
        self.neighbor_dropout = neighbor_dropout
        self.attention_dummy_score = attention_dummy_score
        self.attention_penalty_coef = attention_penalty_coef
        self.value_l1_penalty_coef = value_l1_penalty_coef
        self.pos_coef_offset = pos_coef_offset
        self.distance_kernel_unit_scale = distance_kernel_unit_scale

        self.register_buffer("ct_profiles", empirical_ct_means.float())

        self.ct_embed = nn.Embedding(n_labels, n_label_embed)
        self.query_embed = ResNetMLP(n_label_embed, n_heads * n_query_dim, n_query_embed_hidden)
        self.nn_embed = ResNetMLP(n_genes, n_nn_embed, n_nn_embed_hidden)
        self.pos_coef_mlp = ResNetMLP(
            n_nn_embed + n_label_embed, n_heads, n_pos_coef_mlp_hidden, use_final_layer_norm=False
        )
        self.kv_embed = ResNetMLP(n_nn_embed, n_heads * n_kv_dim, n_kv_dim)
        self.attention_layer = AttentionBlock(
            n_query_dim, n_kv_dim, n_head_size, n_heads, dummy_attn_score=attention_dummy_score
        )
        self.linear_head = nn.Linear(n_heads * n_head_size, n_genes, bias=False)

    def _get_inference_input(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "labels": tensors[REGISTRY_KEYS.LABELS_KEY],
            "nn_x": tensors[AMICI_REGISTRY_KEYS.NN_X_KEY],
        }

    @auto_move_data
    def inference(self, labels: torch.Tensor, nn_x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Embed the cell type of the receivers and the expression of their neighbors."""
        return {
            "label_embed": self.ct_embed(labels.long().flatten()),
            "nn_embed": self.nn_embed(nn_x),
        }

    def _get_generative_input(
        self, tensors: dict[str, torch.Tensor], inference_outputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return {
            "labels": tensors[REGISTRY_KEYS.LABELS_KEY],
            "label_embed": inference_outputs["label_embed"],
            "nn_embed": inference_outputs["nn_embed"],
            "nn_dist": tensors[AMICI_REGISTRY_KEYS.NN_DIST_KEY],
        }

    @auto_move_data
    def generative(
        self,
        labels: torch.Tensor,
        label_embed: torch.Tensor,
        nn_embed: torch.Tensor,
        nn_dist: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pattern_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict the expression of the receivers.

        See :class:`~scviva.external.amici._components.AttentionBlock` for the two masks.
        """
        n_neighbors = nn_embed.shape[1]
        query = self.query_embed(label_embed).unflatten(-1, (self.n_heads, -1))
        label_embed = label_embed.unsqueeze(1).expand(-1, n_neighbors, -1)
        pos_coefs = F.softplus(
            self.pos_coef_mlp(torch.cat([nn_embed, label_embed], dim=-1)) + self.pos_coef_offset
        )
        pos_attn_score = -pos_coefs * (nn_dist.unsqueeze(-1) / self.distance_kernel_unit_scale)
        kv = self.kv_embed(nn_embed).unflatten(-1, (self.n_heads, -1))

        if self.training and self.neighbor_dropout > 0.0:
            kept = torch.rand(kv.shape[:2], device=kv.device) > self.neighbor_dropout
            attention_mask = kept if attention_mask is None else kept & attention_mask.bool()

        attention = self.attention_layer(
            query,
            kv,
            pos_attn_score,
            attention_mask=attention_mask,
            pattern_mask=pattern_mask,
        )
        residual = self.linear_head(attention["x"])
        return {
            "residual": residual,
            "prediction": self.ct_profiles[labels.long().flatten()] + residual,
            "attention_scores": attention["base_attn_scores"],
            "attention_patterns": attention["attn_patterns"],
            "attention_v": attention["v"],
            "pos_coefs": pos_coefs,
        }

    def loss(
        self,
        tensors: dict[str, torch.Tensor],
        inference_outputs: dict[str, torch.Tensor],
        generative_outputs: dict[str, torch.Tensor],
        kl_weight: float = 1.0,
    ) -> LossOutput:
        """Gaussian reconstruction loss with unit variance, plus the attention penalties.

        ``kl_weight`` is unused; :class:`~scvi.model.base.VAEMixin` passes it.
        """
        x = tensors[REGISTRY_KEYS.X_KEY]
        prediction = generative_outputs["prediction"]
        reconstruction_loss = 0.5 * (prediction - x).square().sum(-1)

        attention_penalty = x.new_zeros(x.shape[0])
        if self.attention_penalty_coef > 0.0:
            patterns = generative_outputs["attention_patterns"]
            eps = torch.finfo(patterns.dtype).eps
            entropy = -(patterns * patterns.clamp(min=eps, max=1 - eps).log()).sum(-1)
            attention_penalty = self.attention_penalty_coef * entropy.mean(-1)

        value_l1_penalty = x.new_zeros(x.shape[0])
        if self.value_l1_penalty_coef > 0.0:
            value_l1 = generative_outputs["attention_v"].abs().sum((-1, -2)).mean(-1)
            value_l1_penalty = self.value_l1_penalty_coef * value_l1

        return LossOutput(
            loss=(reconstruction_loss + attention_penalty + value_l1_penalty).mean(),
            reconstruction_loss=reconstruction_loss,
            kl_local={
                "attention_penalty": attention_penalty,
                "value_l1_penalty": value_l1_penalty,
            },
            extra_metrics={"attention_penalty_coef": torch.tensor(self.attention_penalty_coef)},
        )

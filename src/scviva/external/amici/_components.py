from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ResNetMLP(nn.Module):
    """Two-layer residual block, followed by a projection if the output size differs.

    Parameters
    ----------
    n_input
        Number of input features.
    n_output
        Number of output features.
    n_hidden
        Number of hidden units.
    use_final_layer_norm
        Whether to normalize the output.
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
        n_hidden: int = 128,
        use_final_layer_norm: bool = True,
    ):
        super().__init__()
        # Submodule names and order follow the original code: its weights can be loaded, and the
        # same seed gives the same initialization.
        self.nn = nn.Sequential(
            nn.Linear(n_input, n_hidden),
            nn.LayerNorm(n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_input),
            nn.Identity()
            if n_output == n_input and not use_final_layer_norm
            else nn.LayerNorm(n_input),
        )
        self.project_nn = None
        if n_output != n_input:
            self.project_nn = nn.Sequential(
                nn.Linear(n_input, n_output),
                nn.LayerNorm(n_output) if use_final_layer_norm else nn.Identity(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        h = F.relu(x + self.nn(x))
        return h if self.project_nn is None else self.project_nn(h)


class AttentionBlock(nn.Module):
    """Multi-head cross-attention from a receiver cell to its neighbors.

    A dummy neighbor with a constant score and a value of zero competes with the real neighbors in
    the softmax, so that a receiver can attend to none of them. The queries are added to the
    output of the attention (residual connection).

    Parameters
    ----------
    query_dim
        Dimension of the query embedding, per head.
    kv_dim
        Dimension of the key and value embedding, per head.
    head_size
        Dimension of the queries, keys and values.
    num_heads
        Number of attention heads.
    dummy_attn_score
        Attention score of the dummy neighbor.
    """

    def __init__(
        self,
        query_dim: int,
        kv_dim: int,
        head_size: int,
        num_heads: int,
        dummy_attn_score: float = 0.0,
    ):
        super().__init__()
        self.head_size = head_size
        self.dummy_attn_score = dummy_attn_score
        embed_dim = num_heads * head_size

        self.W_Q = nn.Parameter(torch.empty(head_size, num_heads, query_dim))
        self.b_Q = nn.Parameter(torch.zeros(num_heads, head_size))
        self.W_K = nn.Parameter(torch.empty(head_size, num_heads, kv_dim))
        self.b_K = nn.Parameter(torch.zeros(num_heads, head_size))
        self.W_V = nn.Parameter(torch.empty(head_size, num_heads, kv_dim))
        self.b_V = nn.Parameter(torch.zeros(num_heads, head_size))
        self.W_O = nn.Parameter(torch.empty(embed_dim, num_heads, head_size))
        self.reset_parameters()
        self.norm_o = nn.LayerNorm(embed_dim)

    def reset_parameters(self) -> None:
        """Initialize as the linear layers of PyTorch."""
        for weight, bias in (
            (self.W_Q, self.b_Q),
            (self.W_K, self.b_K),
            (self.W_V, self.b_V),
            (self.W_O, None),
        ):
            bound = 1 / math.sqrt(weight.shape[1] * weight.shape[2])
            nn.init.uniform_(weight, -bound, bound)
            if bias is not None:
                nn.init.uniform_(bias, -bound, bound)

    def forward(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        pos_attn_score: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pattern_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        query
            Query embedding, shape ``(batch, heads, query_dim)``.
        kv
            Embedding of the neighbors, shape ``(batch, neighbors, heads, kv_dim)``.
        pos_attn_score
            Distance-dependent term of the scores, shape ``(batch, neighbors, heads)``.
        attention_mask
            Neighbors to attend to, shape ``(batch, neighbors)``. The attention is renormalized
            over the remaining neighbors.
        pattern_mask
            Factor applied to the attention after the softmax, broadcastable to
            ``(batch, heads, neighbors)``. Removes a contribution without changing the others.
        """
        q = torch.einsum("bhd,shd->bhs", query, self.W_Q) + self.b_Q
        k = torch.einsum("bnhd,shd->bnhs", kv, self.W_K) + self.b_K
        v = torch.einsum("bnhd,shd->bnhs", kv, self.W_V) + self.b_V

        base_scores = torch.einsum("bhs,bnhs->bhn", q, k) / math.sqrt(self.head_size)
        scores = base_scores + pos_attn_score.transpose(1, 2)
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask.bool().unsqueeze(1), -torch.inf)
        dummy = scores.new_full((*scores.shape[:2], 1), self.dummy_attn_score)
        # The value of the dummy neighbor is zero: it only takes part in the normalization.
        patterns = F.softmax(torch.cat([scores, dummy], dim=-1), dim=-1)

        weights = patterns[..., :-1]
        if pattern_mask is not None:
            weights = weights * pattern_mask
        z = torch.einsum("bnhs,bhn->bhs", v, weights)
        out = torch.einsum("bhs,ohs->bo", z, self.W_O)
        return {
            "x": self.norm_o(out + q.flatten(1)),
            "base_attn_scores": base_scores,
            "attn_patterns": patterns,
            "v": v,
        }

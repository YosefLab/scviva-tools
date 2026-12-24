"""Pretrained models on the Hugging Face Hub (scvi-hub) for scviva-tools models.

Like :mod:`scvi.hub`, this module is not imported with ``import scviva``; use
``import scviva.hub``. It needs the ``hub`` extra (``pip install "scviva-tools[hub]"``).
"""

from __future__ import annotations

from ._model import HubMetadata, HubModel, HubModelCardHelper, resolve_model_parent_module

__all__ = [
    "HubMetadata",
    "HubModel",
    "HubModelCardHelper",
    "resolve_model_parent_module",
]

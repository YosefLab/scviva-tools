"""AMICI: Attention Mechanism Interpretation of Cell-cell Interactions.

Reimplementation of the model of Hong, Desai et al. (2025), bioRxiv 2025.09.22.677860
(https://github.com/azizilab/amici), included with the agreement of its authors.

Patent notice: AMICI is patent pending. Justin Hong, Khushi Desai, and Elham Azizi are inventors on
a provisional patent application having U.S. Serial No. 63/884,704, filed on September 19, 2025, by
The Trustees of Columbia University in the City of New York.
"""

from __future__ import annotations

from ._callbacks import AttentionPenaltyMonitor
from ._constants import AMICI_REGISTRY_KEYS
from ._model import AMICI
from ._module import AMICIModule

__all__ = ["AMICI", "AMICIModule", "AMICI_REGISTRY_KEYS", "AttentionPenaltyMonitor"]

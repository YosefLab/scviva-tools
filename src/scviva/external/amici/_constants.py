from __future__ import annotations

from typing import NamedTuple


class _AMICIRegistryKeys(NamedTuple):
    COORD_KEY: str = "amici_coordinates"
    NN_IDX_KEY: str = "_amici_nn_idx"
    NN_DIST_KEY: str = "_amici_nn_dist"
    # Added to each minibatch by the data loader, not registered in the AnnData object.
    NN_X_KEY: str = "_amici_nn_x"
    NN_LABELS_KEY: str = "_amici_nn_labels"


AMICI_REGISTRY_KEYS = _AMICIRegistryKeys()

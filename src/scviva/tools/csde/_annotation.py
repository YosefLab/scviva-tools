from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ACCEPT = "accept"
CORRECT = "correct"
REJECT = "reject"
ANNOTATION_ACTIONS = (ACCEPT, CORRECT, REJECT)


def read_annotations(annotation_dir: str | Path) -> dict[str, dict]:
    """Read and validate `annotations.json` of an upstream CSDE annotation directory.

    Each cell has an action and, for `"correct"` only, the cell type chosen by the annotator:
    `{cell_id: {"action": "accept" | "correct" | "reject", "label": str | None}}`. Files of
    earlier upstream versions, `{cell_id: bool}`, are read as accept (true) or reject (false).
    """
    ann_path = Path(annotation_dir) / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(
            f"No annotations found at {ann_path}. Run upstream CSDE's scripts/annotate.py first "
            "(see https://github.com/YosefLab/CSDE)."
        )
    with open(ann_path) as f:
        raw = json.load(f)

    records = {}
    for cell_id, record in raw.items():
        if isinstance(record, bool):
            record = {"action": ACCEPT if record else REJECT}
        if not isinstance(record, dict) or record.get("action") not in ANNOTATION_ACTIONS:
            raise ValueError(
                f"Malformed annotation for cell '{cell_id}': {record!r}. Expected an 'action' "
                f"that is one of {ANNOTATION_ACTIONS}."
            )
        action, label = record["action"], record.get("label")
        if (action == CORRECT) != (label is not None):
            raise ValueError(
                f"Annotation for cell '{cell_id}' has action '{action}' and label {label!r}. "
                f"'{CORRECT}' needs a label; the other actions must not have one."
            )
        records[str(cell_id)] = {"action": action, "label": label}
    return records


def _manual_cell_types(cell_ids, predicted, annotations: dict[str, dict]) -> list:
    """Cell type after validation: the automated one, the annotator's, or `None` if rejected."""
    return [
        {ACCEPT: automated, CORRECT: annotations[cell_id]["label"], REJECT: None}[
            annotations[cell_id]["action"]
        ]
        for cell_id, automated in zip(cell_ids, predicted, strict=True)
    ]


def load_annotations(annotation_dir: str | Path) -> pd.DataFrame:
    """Merge `metadata.csv` and `annotations.json` into one DataFrame of annotated cells.

    Input is upstream CSDE's `export.py`/`annotate.py` output; adds the columns `action`
    (`"accept"`, `"correct"` or `"reject"`) and `manual_cell_type` (`None` for rejected cells).
    """
    annotations = read_annotations(annotation_dir)
    metadata = pd.read_csv(Path(annotation_dir) / "metadata.csv")
    metadata["cell_id"] = metadata["cell_id"].astype(str)
    metadata = metadata[metadata["cell_id"].isin(list(annotations))].copy()
    metadata["action"] = [annotations[cell_id]["action"] for cell_id in metadata["cell_id"]]
    metadata["manual_cell_type"] = pd.Series(
        _manual_cell_types(metadata["cell_id"], metadata["cell_type"], annotations),
        index=metadata.index,
        dtype=object,
    )
    return metadata


def prepare_csde_inputs(
    annotation_dir: str | Path,
    sdata=None,
    spatial_group_key: str = "spatial_group",
    spatial_group_target: int = 1,
    spatial_group_reference: int = 0,
    layer: str | None = None,
    n_cells_expressed_threshold: int = 10,
) -> dict:
    """Build `adata_gt`/`adata_other` for `CSDEAnalysis`/`run_csde`.

    Reads a completed upstream CSDE annotation directory (produced by `scripts/export.py`
    + `scripts/annotate.py`).

    Label encoding in `.obs["prediction"]` / `.obs["annotation"]`: 1=target, 0=reference,
    2=other. Reads `config.json` (`cell_type_key`, `cell_type_of_interest`), `metadata.csv`
    (`sampling_weight` per annotated cell), and `annotations.json` (accept / correct / reject per
    cell, see `read_annotations`) from `annotation_dir`.

    `prediction` uses the automated cell type and `annotation` the manual one, so correcting a
    cell into the cell type of interest moves it into one of the compared groups. A rejected cell
    is in neither. The spatial group is always the automated one.

    Parameters
    ----------
    annotation_dir
        Directory produced by upstream CSDE's `export.py`/`annotate.py`.
    sdata
        Already-loaded SpatialData object. If `None`, loaded from the path in `config.json`.
    layer
        AnnData layer to use for expression counts; `.X` is used if `None`.

    Returns
    -------
    dict with keys `adata_gt` (annotated cells; obs: `prediction`, `annotation`, `manual_action`,
    `manual_cell_type`, `sampling_weight`) and `adata_other` (all unannotated cells; obs:
    `prediction`). Both share the same gene set, filtered to genes expressed in at least
    `n_cells_expressed_threshold` annotated cells that are target or reference after validation.

    `sampling_weight` is proportional to the probability of sampling a cell for annotation. Pass
    its inverse as `importance_weights`, as `CSDEAnalysis.from_spatialdata` does.
    """
    annotation_dir = Path(annotation_dir)

    with open(annotation_dir / "config.json") as f:
        config = json.load(f)
    cell_type_key = config["cell_type_key"]
    cell_type_of_interest = config["cell_type_of_interest"]

    annotations = read_annotations(annotation_dir)

    metadata = pd.read_csv(annotation_dir / "metadata.csv")
    metadata["cell_id"] = metadata["cell_id"].astype(str)
    sampling_weights = metadata.set_index("cell_id")["sampling_weight"]

    if sdata is None:
        import spatialdata as sd

        sdata_path = config.get("sdata")
        if not sdata_path:
            raise ValueError(
                "No sdata path found in config.json. "
                "Pass sdata directly: prepare_csde_inputs(..., sdata=your_sdata_object)."
            )
        if not Path(sdata_path).exists():
            raise FileNotFoundError(
                f"SpatialData zarr not found at '{sdata_path}' (path stored in config.json). "
                "Either restore the zarr to that path, or pass sdata directly: "
                "prepare_csde_inputs(..., sdata=your_sdata_object)."
            )
        sdata = sd.read_zarr(sdata_path)

    adata = sdata["table"].copy()
    adata.obs_names = adata.obs_names.astype(str)
    adata = adata[adata.obs[cell_type_key].notna()].copy()

    is_coi = (adata.obs[cell_type_key] == cell_type_of_interest).values
    spatial_group = adata.obs[spatial_group_key].values

    prediction = np.full(len(adata), 2, dtype=int)
    prediction[is_coi & (spatial_group == spatial_group_target)] = 1
    prediction[is_coi & (spatial_group == spatial_group_reference)] = 0
    adata.obs["prediction"] = prediction

    annotated_ids = set(annotations.keys())
    annotated_mask = adata.obs_names.isin(annotated_ids)
    adata_gt = adata[annotated_mask].copy()

    manual_cell_type = _manual_cell_types(
        adata_gt.obs_names, adata_gt.obs[cell_type_key], annotations
    )
    # A label that is not in the data would otherwise silently count as "other".
    unknown = {label for label in manual_cell_type if label is not None} - set(
        adata.obs[cell_type_key].unique()
    )
    if unknown:
        raise ValueError(
            f"Corrected labels {sorted(unknown)} are not cell types of '{cell_type_key}'."
        )
    adata_gt.obs["manual_action"] = [annotations[cid]["action"] for cid in adata_gt.obs_names]
    adata_gt.obs["manual_cell_type"] = pd.Series(
        manual_cell_type, index=adata_gt.obs_names, dtype=object
    )

    is_coi_gt = np.array([label == cell_type_of_interest for label in manual_cell_type])
    spatial_group_gt = adata_gt.obs[spatial_group_key].values
    annotation = np.full(len(adata_gt), 2, dtype=int)
    annotation[is_coi_gt & (spatial_group_gt == spatial_group_target)] = 1
    annotation[is_coi_gt & (spatial_group_gt == spatial_group_reference)] = 0
    adata_gt.obs["annotation"] = annotation

    adata_gt.obs["sampling_weight"] = adata_gt.obs_names.map(sampling_weights).values

    pred_mask = adata_gt.obs["annotation"].isin([0, 1])
    _sub = adata_gt[pred_mask]
    x = _sub.layers[layer] if layer is not None else _sub.X
    if hasattr(x, "toarray"):
        x = x.toarray()
    x = x.astype(float)
    n_expressing = np.array((x >= 1).sum(0)).flatten()
    gene_mask = n_expressing >= n_cells_expressed_threshold

    adata_gt = adata_gt[:, gene_mask].copy()
    adata_other = adata[~annotated_mask][:, gene_mask].copy()

    return {"adata_gt": adata_gt, "adata_other": adata_other}

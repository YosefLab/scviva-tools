import json

import anndata
import numpy as np
import pandas as pd
import pytest
import spatialdata as sd
from spatialdata.models import TableModel

from scviva.tools.csde._annotation import (
    load_annotations,
    prepare_csde_inputs,
    read_annotations,
)


@pytest.fixture
def annotation_dir_and_sdata(tmp_path):
    n = 40
    n_genes = 8
    rng = np.random.default_rng(0)

    obs = pd.DataFrame(
        {
            "cell_type": rng.choice(["macrophage", "tcell", "other"], size=n),
            "spatial_group": rng.choice([0, 1], size=n),
            "region": "cells",
            "instance_id": np.arange(n),
        }
    )
    X = rng.poisson(3.0, size=(n, n_genes)).astype(float)
    adata = anndata.AnnData(X=X, obs=obs)
    adata.obs_names = [f"cell_{i}" for i in range(n)]
    adata.var_names = [f"gene_{i}" for i in range(n_genes)]
    adata = TableModel.parse(
        adata, region="cells", region_key="region", instance_key="instance_id"
    )
    # No shapes/images/points elements registered: prepare_csde_inputs only ever reads
    # sdata["table"], so they're unnecessary here. SpatialData emits a benign UserWarning
    # ("table is annotating 'cells', which is not present...") for the missing region --
    # verified harmless during planning, safe to ignore in this fixture.
    sdata = sd.SpatialData(tables={"table": adata})

    # 10 cells are "annotated" (manually validated)
    annotated_ids = list(adata.obs_names[:10])
    metadata = pd.DataFrame(
        {
            "cell_id": annotated_ids,
            "cell_type": adata.obs["cell_type"].to_numpy()[:10],
            "sampling_weight": rng.uniform(0.5, 2.0, size=10),
        }
    )
    annotations = {cid: {"action": "accept", "label": None} for cid in annotated_ids}
    annotations["cell_1"] = {"action": "reject", "label": None}
    # corrected into and out of the cell type of interest
    not_coi = next(c for c in annotated_ids[2:] if adata.obs.loc[c, "cell_type"] != "macrophage")
    coi = next(c for c in annotated_ids[2:] if adata.obs.loc[c, "cell_type"] == "macrophage")
    annotations[not_coi] = {"action": "correct", "label": "macrophage"}
    annotations[coi] = {"action": "correct", "label": "tcell"}

    config = {"cell_type_key": "cell_type", "cell_type_of_interest": "macrophage"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "annotations.json").write_text(json.dumps(annotations))
    metadata.to_csv(tmp_path / "metadata.csv", index=False)

    return tmp_path, sdata


def test_load_annotations_merges_metadata_and_annotations(annotation_dir_and_sdata):
    annotation_dir, _sdata = annotation_dir_and_sdata
    df = load_annotations(annotation_dir)
    assert len(df) == 10
    assert df["action"].value_counts().to_dict() == {"accept": 7, "correct": 2, "reject": 1}
    accepted = df["action"] == "accept"
    assert (df["manual_cell_type"] == df["cell_type"])[accepted].all()
    assert df.loc[df["action"] == "reject", "manual_cell_type"].isna().all()
    assert set(df.loc[df["action"] == "correct", "manual_cell_type"]) == {"macrophage", "tcell"}


def test_load_annotations_missing_file_raises(tmp_path):
    (tmp_path / "metadata.csv").write_text("cell_id,sampling_weight\ncell_0,1.0\n")
    with pytest.raises(FileNotFoundError):
        load_annotations(tmp_path)


def test_prepare_csde_inputs_splits_gt_and_other(annotation_dir_and_sdata):
    annotation_dir, sdata = annotation_dir_and_sdata
    result = prepare_csde_inputs(annotation_dir, sdata=sdata, n_cells_expressed_threshold=0)
    adata_gt, adata_other = result["adata_gt"], result["adata_other"]

    assert len(adata_gt) == 10
    assert len(adata_other) == 30
    for col in ["prediction", "annotation", "manual_action", "sampling_weight"]:
        assert col in adata_gt.obs.columns
    assert "prediction" in adata_other.obs.columns
    assert set(adata_gt.var_names) == set(adata_other.var_names)


def test_prepare_csde_inputs_gene_filter(annotation_dir_and_sdata):
    annotation_dir, sdata = annotation_dir_and_sdata
    result_strict = prepare_csde_inputs(
        annotation_dir, sdata=sdata, n_cells_expressed_threshold=1000
    )
    assert result_strict["adata_gt"].shape[1] == 0


def test_prepare_csde_inputs_applies_annotation_actions(annotation_dir_and_sdata):
    annotation_dir, sdata = annotation_dir_and_sdata
    result = prepare_csde_inputs(annotation_dir, sdata=sdata, n_cells_expressed_threshold=0)
    obs = result["adata_gt"].obs
    accepted = obs["manual_action"] == "accept"
    assert (obs["annotation"] == obs["prediction"])[accepted].all()
    assert (obs.loc[obs["manual_action"] == "reject", "annotation"] == 2).all()

    corrected = obs[obs["manual_action"] == "correct"]
    into = corrected[corrected["manual_cell_type"] == "macrophage"]
    out_of = corrected[corrected["manual_cell_type"] == "tcell"]
    # the corrected cell joins the group of the region that it is in
    assert (into["prediction"] == 2).all()
    assert (into["annotation"] == into["spatial_group"]).all()
    assert (out_of["prediction"] != 2).all()
    assert (out_of["annotation"] == 2).all()


def test_read_annotations_accepts_boolean_files(tmp_path):
    (tmp_path / "annotations.json").write_text(json.dumps({"a": True, "b": False}))
    assert read_annotations(tmp_path) == {
        "a": {"action": "accept", "label": None},
        "b": {"action": "reject", "label": None},
    }


@pytest.mark.parametrize(
    "record",
    [
        "accept",
        {"label": "tcell"},
        {"action": "maybe"},
        {"action": "correct"},
        {"action": "accept", "label": "tcell"},
    ],
)
def test_read_annotations_malformed_raises(tmp_path, record):
    (tmp_path / "annotations.json").write_text(json.dumps({"a": record}))
    with pytest.raises(ValueError, match="'a'"):
        read_annotations(tmp_path)


def test_prepare_csde_inputs_unknown_corrected_label_raises(annotation_dir_and_sdata):
    annotation_dir, sdata = annotation_dir_and_sdata
    path = annotation_dir / "annotations.json"
    annotations = json.loads(path.read_text())
    annotations["cell_0"] = {"action": "correct", "label": "macrophages"}  # typo
    path.write_text(json.dumps(annotations))
    with pytest.raises(ValueError, match="macrophages"):
        prepare_csde_inputs(annotation_dir, sdata=sdata)

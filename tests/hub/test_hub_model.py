"""Tests for scviva.hub: scvi-hub models of the scviva-tools model classes."""

import os
import shutil
from pathlib import Path
from unittest import mock

import anndata
import numpy as np
import pytest
import scvi
from scvi.data import synthetic_iid
from scvi.model import CondSCVI

from scviva.external import RNAStereoscope, SpatialStereoscope
from scviva.model import DestVI

pytest.importorskip("huggingface_hub")

import scvi.hub
from huggingface_hub import ModelCard

from scviva.hub import (
    HubMetadata,
    HubModel,
    HubModelCardHelper,
    resolve_model_parent_module,
)

SCVI_TOOLS_CHECKPOINT = Path(__file__).parent / "rna_stereoscope_scvi_tools_1.5.2"
TEST_REPO = "scvi-tools/test-scviva-stereoscope"


def _sc_adata():
    adata = synthetic_iid(n_labels=4, n_genes=50, sparse_format=None)
    adata.layers["counts"] = adata.X.copy()
    return adata


def _trained_rna_stereoscope(save_dir: str) -> anndata.AnnData:
    adata = _sc_adata()
    RNAStereoscope.setup_anndata(adata, layer="counts", labels_key="labels")
    model = RNAStereoscope(adata)
    model.train(max_epochs=1)
    model.save(save_dir, overwrite=True, save_anndata=True)
    return adata


def _prep_hub_model(save_dir: str) -> HubModel:
    _trained_rna_stereoscope(save_dir)
    metadata = HubMetadata.from_dir(save_dir, anndata_version=anndata.__version__)
    card = HubModelCardHelper.from_dir(
        save_dir,
        license_info="cc-by-4.0",
        anndata_version=anndata.__version__,
        data_modalities=["rna"],
        data_is_annotated=True,
        description="RNAStereoscope model of scviva-tools trained on synthetic IID data.",
    )
    return HubModel(save_dir, metadata=metadata, model_card=card)


def _pseudo_spots(sc_adata: anndata.AnnData, n_spots: int = 64, n_cells: int = 8):
    """Spots that sum the counts of random reference cells, with a reordered gene subset."""
    rng = np.random.default_rng(0)
    counts = sc_adata.layers["counts"] if "counts" in sc_adata.layers else sc_adata.X
    cells = rng.integers(sc_adata.n_obs, size=(n_spots, n_cells))
    x = np.stack([np.asarray(counts[idx].sum(0)).ravel() for idx in cells]).astype(np.float32)
    st_adata = anndata.AnnData(x, var=sc_adata.var[[]].copy())
    # DestVI.from_rna_model registers the spatial data with the setup arguments of the reference
    for layer in sc_adata.layers:
        st_adata.layers[layer] = x.copy()
    genes = rng.permutation(sc_adata.var_names)[: int(0.8 * sc_adata.n_vars)]
    return st_adata[:, genes].copy()


def test_resolve_model_parent_module():
    # models that moved from scvi-tools to scviva-tools
    assert resolve_model_parent_module("RNAStereoscope") == "scviva.external"
    assert resolve_model_parent_module("RNAStereoscope", "scvi.external") == "scviva.external"
    assert resolve_model_parent_module("SpatialStereoscope", "scvi.external") == "scviva.external"
    assert resolve_model_parent_module("DestVI") == "scviva.model"
    assert resolve_model_parent_module("SCVIVA", "scvi.external") == "scviva.model"
    # models of scvi-tools are left to scvi-tools
    assert resolve_model_parent_module("CondSCVI") == "scvi.model"
    assert resolve_model_parent_module("SCVI") == "scvi.model"
    assert resolve_model_parent_module("POISSONVI", "scvi.external") == "scvi.external"
    assert resolve_model_parent_module("NotAModel") == "scvi.model"
    # a custom parent module is never replaced by a same-named scviva-tools class
    assert resolve_model_parent_module("RNAStereoscope", "my_package.models") == (
        "my_package.models"
    )


def test_hub_model_not_imported_with_scviva():
    """Like scvi.hub, scviva.hub is opt-in: `import scviva` must not need huggingface_hub."""
    import subprocess
    import sys

    code = "import sys, scviva; assert 'scviva.hub' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_hub_model_load_scvi_tools_checkpoint(tmp_path):
    """A hub reference saved by scvi-tools' RNAStereoscope loads as the scviva-tools class."""
    local_dir = str(tmp_path / "model")
    shutil.copytree(SCVI_TOOLS_CHECKPOINT, local_dir)
    adata = _sc_adata()

    hub_model = HubModel(local_dir)
    assert hub_model.metadata.model_parent_module == "scvi.model"
    hub_model.load_model(adata=adata)
    sc_model = hub_model.model
    assert type(sc_model) is RNAStereoscope
    assert sc_model.is_trained
    # the metadata stays as recorded in the repository
    assert hub_model.metadata.model_parent_module == "scvi.model"
    w, _ = sc_model.module.get_params()
    assert w.shape == (adata.n_vars, 4)

    # scvi-tools >= 1.6 no longer has the class and cannot load the repository
    if not hasattr(scvi.external, "RNAStereoscope"):
        with pytest.raises(ValueError, match="RNAStereoscope not found"):
            scvi.hub.HubModel(local_dir).load_model(adata=adata)

    # the reference feeds SpatialStereoscope on a reordered subset of its genes
    st_adata = _pseudo_spots(adata)
    SpatialStereoscope.setup_anndata(st_adata)
    st_model = SpatialStereoscope.from_rna_model(st_adata, sc_model)
    st_model.train(max_epochs=1)
    assert st_model.get_proportions_df().shape == (st_adata.n_obs, 4)


def test_hub_model_upload_metadata(tmp_path):
    """Uploads of scviva-tools models record the scviva-tools parent module."""
    local_dir = str(tmp_path / "model")
    hub_model = _prep_hub_model(local_dir)
    assert hub_model.metadata.model_parent_module == "scviva.external"
    assert hub_model.metadata.model_cls_name == "RNAStereoscope"
    assert isinstance(hub_model.model_card, ModelCard)
    assert type(hub_model.model) is RNAStereoscope
    hub_model.save(overwrite=True)

    # with this metadata, scvi-tools also loads the model where scviva-tools is installed
    assert type(scvi.hub.HubModel(local_dir).model) is RNAStereoscope
    assert type(HubModel(local_dir).model) is RNAStereoscope

    # an explicit parent module is kept
    metadata = HubMetadata.from_dir(
        local_dir, anndata_version=anndata.__version__, model_parent_module="my_package.models"
    )
    assert metadata.model_parent_module == "my_package.models"


def test_hub_model_scvi_tools_models_unchanged(tmp_path):
    """CondSCVI stays a scvi-tools model, and feeds DestVI on a subset of its genes."""
    local_dir = str(tmp_path / "model")
    sc_adata = _sc_adata()
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    model = CondSCVI(sc_adata, weight_obs=False)
    model.train(max_epochs=1)
    model.save(local_dir, overwrite=True, save_anndata=True)

    metadata = HubMetadata.from_dir(local_dir, anndata_version=anndata.__version__)
    assert metadata.model_parent_module == "scvi.model"
    hub_model = HubModel(local_dir, metadata=metadata, model_card=ModelCard("test model card"))
    sc_model = hub_model.model
    assert type(sc_model) is CondSCVI

    st_adata = _pseudo_spots(sc_adata)
    DestVI.setup_anndata(st_adata)
    st_model = DestVI.from_rna_model(st_adata, sc_model)
    st_model.train(max_epochs=1)
    assert st_model.get_proportions().shape == (st_adata.n_obs, 4)


@pytest.mark.parametrize(
    ("model_cls_name", "in_collection"),
    [("RNAStereoscope", True), ("SCVIVA", False), ("ResolVI", False), ("CondSCVI", True)],
)
def test_hub_model_push_collection(tmp_path, model_cls_name, in_collection):
    """scviva-tools models without a collection are not filed under a scvi-tools one."""
    local_dir = str(tmp_path)
    metadata = HubMetadata(
        scvi.__version__,
        anndata.__version__,
        model_cls_name,
        model_parent_module=resolve_model_parent_module(model_cls_name),
    )
    hub_model = HubModel(local_dir, metadata=metadata, model_card=ModelCard("test model card"))
    with (
        mock.patch("huggingface_hub.HfApi"),
        mock.patch.object(ModelCard, "push_to_hub"),
        mock.patch("huggingface_hub.add_collection_item") as add_collection_item,
    ):
        if in_collection:
            hub_model.push_to_huggingface_hub("scvi-tools/not-a-repo", repo_token="token")
            add_collection_item.assert_called_once()
        else:
            with pytest.warns(UserWarning, match="no collection"):
                hub_model.push_to_huggingface_hub("scvi-tools/not-a-repo", repo_token="token")
    if not in_collection:
        add_collection_item.assert_not_called()


@pytest.mark.optional
def test_hub_model_pull_stereoscope_reference():
    """Internet: a Tabula Sapiens Stereoscope reference of scvi-hub feeds SpatialStereoscope."""
    hub_model = HubModel.pull_from_huggingface_hub("scvi-tools/tabula-sapiens-trachea-stereoscope")
    sc_model = hub_model.model
    assert type(sc_model) is RNAStereoscope

    st_adata = _pseudo_spots(sc_model.adata)
    SpatialStereoscope.setup_anndata(st_adata)
    st_model = SpatialStereoscope.from_rna_model(st_adata, sc_model)
    st_model.train(max_epochs=2)
    proportions = st_model.get_proportions_df()
    assert proportions.shape == (st_adata.n_obs, sc_model.module.n_labels)
    assert np.allclose(proportions.sum(1), 1, atol=1e-4)


@pytest.mark.optional
def test_hub_model_pull_condscvi_reference():
    """Internet: a Tabula Sapiens CondSCVI reference of scvi-hub feeds DestVI."""
    hub_model = HubModel.pull_from_huggingface_hub("scvi-tools/tabula-sapiens-trachea-condscvi")
    sc_model = hub_model.model
    assert type(sc_model) is CondSCVI

    st_adata = _pseudo_spots(sc_model.adata)
    DestVI.setup_anndata(st_adata)
    st_model = DestVI.from_rna_model(st_adata, sc_model)
    st_model.train(max_epochs=2)
    proportions = st_model.get_proportions()
    assert proportions.shape == (st_adata.n_obs, sc_model.summary_stats.n_labels)
    assert np.allclose(proportions.sum(1), 1, atol=1e-4)


@pytest.mark.private
def test_hub_model_push_pull_hf(tmp_path):
    """Private: upload a scviva-tools model to the scvi-tools organization and load it back."""
    from huggingface_hub import delete_repo, repo_exists

    token = os.environ.get("HF_API_TOKEN", None)
    if repo_exists(TEST_REPO, token=token):
        delete_repo(TEST_REPO, token=token)

    hub_model = _prep_hub_model(str(tmp_path / "model"))
    try:
        hub_model.push_to_huggingface_hub(
            TEST_REPO, token, repo_create=True, collection_name="test"
        )

        pulled = HubModel.pull_from_huggingface_hub(TEST_REPO, cache_dir=str(tmp_path / "cache"))
        assert pulled.metadata.model_parent_module == "scviva.external"
        assert pulled.metadata.scvi_version == scvi.__version__
        sc_model = pulled.model
        assert type(sc_model) is RNAStereoscope
        assert pulled.adata is not None
        # scvi-tools loads it too, from the recorded scviva-tools module
        # (the snapshot holds no README.md: the model card is downloaded separately)
        scvi_hub_model = scvi.hub.HubModel(pulled.local_dir, model_card=pulled.model_card)
        assert type(scvi_hub_model.model) is RNAStereoscope

        st_adata = _pseudo_spots(sc_model.adata)
        SpatialStereoscope.setup_anndata(st_adata)
        st_model = SpatialStereoscope.from_rna_model(st_adata, sc_model)
        st_model.train(max_epochs=1)
        assert st_model.get_proportions_df().shape == (st_adata.n_obs, 4)
    finally:
        if repo_exists(TEST_REPO, token=token):
            delete_repo(TEST_REPO, token=token)

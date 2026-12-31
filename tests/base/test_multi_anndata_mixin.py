"""Tests of the save files of MultiAnnDataMixin (GIMVI, DIAGVI)."""

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData

from scviva.external import DIAGVI
from scviva.model import GIMVI


def _make_adatas():
    rng = np.random.default_rng(0)
    adatas = []
    for n_obs, n_vars in ((40, 12), (30, 8)):
        adata = AnnData(rng.poisson(1.0, (n_obs, n_vars)).astype("float32"))
        adata.obs_names = [f"cell{i}" for i in range(n_obs)]
        adata.var_names = [f"gene{i}" for i in range(n_vars)]
        adata.obs["batch"] = np.resize(["b0", "b1"], n_obs)
        adatas.append(adata)
    return adatas


def _make_gimvi():
    adatas = _make_adatas()
    for adata in adatas:
        GIMVI.setup_anndata(adata, batch_key="batch")
    return GIMVI(*adatas, generative_distributions=["nb", "nb"], n_latent=3)


def _make_diagvi():
    adatas = dict(zip(("rna", "spatial"), _make_adatas(), strict=True))
    for adata in adatas.values():
        DIAGVI.setup_anndata(adata, batch_key="batch", likelihood="nb")
    return DIAGVI(adatas, n_latent=3, n_hidden=8, n_layers=1)


def _assert_same_weights(model, loaded):
    expected, weights = model.module.state_dict(), loaded.module.state_dict()
    assert expected.keys() == weights.keys()
    for key, value in expected.items():
        torch.testing.assert_close(weights[key], value, rtol=0, atol=0, check_device=False)


def test_gimvi_file_format(tmp_path):
    """The layout of the file must not change: other versions read it, too."""
    model = _make_gimvi()
    model.save(tmp_path / "m")
    saved = torch.load(tmp_path / "m" / "model.pt", weights_only=False)
    assert list(saved) == ["model_state_dict", "seq_var_names", "spatial_var_names", "attr_dict"]
    adata_seq, adata_spatial = _make_adatas()
    _assert_same_weights(model, GIMVI.load(tmp_path / "m", adata_seq, adata_spatial))


def test_diagvi_file_format(tmp_path):
    model = _make_diagvi()
    model.save(tmp_path / "m")
    saved = torch.load(tmp_path / "m" / "model.pt", weights_only=False)
    assert list(saved) == [
        "model_state_dict",
        "names",
        "var_names_rna",
        "var_names_spatial",
        "attr_dict",
    ]
    # `save_anndata=False` must not save the data
    assert "adatas" not in saved["attr_dict"]["init_params_"]["non_kwargs"]


def test_diagvi_load_older_file(tmp_path):
    """Older files have the var_names as pandas Index, and the data in the init params."""
    model = _make_diagvi()
    model.save(tmp_path / "m")
    path = tmp_path / "m" / "model.pt"
    saved = torch.load(path, weights_only=False)
    for name in saved["names"]:
        saved[f"var_names_{name}"] = pd.Index(saved[f"var_names_{name}"])
    saved["attr_dict"]["init_params_"]["non_kwargs"]["adatas"] = model.adatas
    torch.save(saved, path)

    adatas = dict(zip(("rna", "spatial"), _make_adatas(), strict=True))
    loaded = DIAGVI.load(tmp_path / "m", adatas=adatas)
    assert loaded.adatas["rna"] is adatas["rna"]
    _assert_same_weights(model, loaded)


def test_diagvi_load_unknown_name(tmp_path):
    model = _make_diagvi()
    model.save(tmp_path / "m", save_anndata=True, compression="gzip")
    with pytest.raises(ValueError, match="not trained on \\['protein'\\]"):
        DIAGVI.load(tmp_path / "m", adatas={"protein": _make_adatas()[0]})

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from anndata import read_h5ad
from scvi import settings
from scvi.data._constants import _MODEL_NAME_KEY, _SETUP_ARGS_KEY
from scvi.data._download import _download
from scvi.model._utils import parse_device_args

if TYPE_CHECKING:
    from anndata import AnnData


class MultiAnnDataMixin:
    """Mixin to save and load models that are trained on several AnnData objects.

    Applied to: GIMVI, DIAGVI.

    :meth:`~scvi.model.base.BaseModelClass.save` and ``load`` of scvi-tools handle one AnnData.
    This mixin provides :meth:`save`, and ``_load_multi_anndata`` for the ``load`` of the model.

    Requires the model to implement:

    - ``self.registries_``: the registries, in the order of ``_get_named_adatas``
    - ``_get_named_adatas()``: the AnnData objects by name
    - ``_init_from_saved(adatas, init_params)``: build the model from the loaded AnnData objects
    - ``_handle_missing_adatas(names)``: warn or raise if AnnData objects are neither saved
      nor passed
    """

    # Names of the AnnData objects if they are the same for every model. Otherwise they are saved.
    _adata_names: tuple[str, ...] | None = None
    # Key of the var_names of one AnnData in the saved file
    _var_names_key: str = "var_names_{}"

    def _get_named_adatas(self) -> dict[str, AnnData]:
        raise NotImplementedError

    @classmethod
    def _init_from_saved(cls, adatas: dict[str, AnnData], init_params: dict[str, Any]):
        raise NotImplementedError

    @classmethod
    def _handle_missing_adatas(cls, names: list[str]) -> None:
        raise NotImplementedError

    def save(
        self,
        dir_path: str,
        prefix: str | None = None,
        overwrite: bool = False,
        save_anndata: bool = False,
        save_kwargs: dict | None = None,
        **anndata_write_kwargs,
    ):
        """Save the state of the model.

        Parameters
        ----------
        dir_path
            Path to a directory.
        prefix
            Prefix to prepend to saved file names.
        overwrite
            Overwrite existing data or not. If ``False`` and the directory already exists,
            an error is raised.
        save_anndata
            If True, also saves the AnnData objects.
        save_kwargs
            Keyword arguments passed into :func:`~torch.save`.
        **anndata_write_kwargs
            Keyword arguments passed into :meth:`~anndata.AnnData.write` when
            ``save_anndata=True``.
        """
        if not os.path.exists(dir_path) or overwrite:
            os.makedirs(dir_path, exist_ok=overwrite)
        else:
            raise ValueError(
                f"{dir_path} already exists. Provide a non-existing directory for saving."
            )

        file_name_prefix = prefix or ""
        adatas = self._get_named_adatas()
        if save_anndata:
            for name, adata in adatas.items():
                adata.write(
                    os.path.join(dir_path, f"{file_name_prefix}adata_{name}.h5ad"),
                    **anndata_write_kwargs,
                )

        saved = {"model_state_dict": self.module.state_dict()}
        if self._adata_names is None:
            saved["names"] = list(adatas)
        for name, adata in adatas.items():
            saved[self._var_names_key.format(name)] = adata.var_names.astype(str).to_numpy()
        # Only the public attributes with _ at the very end
        saved["attr_dict"] = {k: v for k, v in self._get_user_attributes() if k[-1] == "_"}
        torch.save(
            saved, os.path.join(dir_path, f"{file_name_prefix}model.pt"), **(save_kwargs or {})
        )

    @classmethod
    def _load_multi_anndata(
        cls,
        dir_path: str,
        adatas: dict[str, AnnData | None] | None = None,
        accelerator: str = "auto",
        device: int | str = "auto",
        prefix: str | None = None,
        backup_url: str | None = None,
    ):
        """Load a model saved with :meth:`save`; ``adatas`` replace the saved AnnData objects."""
        _, _, device = parse_device_args(
            accelerator=accelerator, devices=device, return_device="torch"
        )
        file_name_prefix = prefix or ""
        model_file_name = f"{file_name_prefix}model.pt"
        model_path = os.path.join(dir_path, model_file_name)
        try:
            _download(backup_url, dir_path, model_file_name)
            saved = torch.load(model_path, map_location=device, weights_only=False)
        except FileNotFoundError as exc:
            raise ValueError(f"Failed to load model file at {model_path}.") from exc

        passed = {name: adata for name, adata in (adatas or {}).items() if adata is not None}
        adatas, var_names = {}, {}
        for name in cls._adata_names or saved["names"]:
            adatas[name] = passed.pop(name, None)
            var_names[name] = saved.get(cls._var_names_key.format(name))
            adata_path = os.path.join(dir_path, f"{file_name_prefix}adata_{name}.h5ad")
            if (adatas[name] is None or var_names[name] is None) and os.path.exists(adata_path):
                saved_adata = read_h5ad(adata_path)
                if adatas[name] is None:
                    adatas[name] = saved_adata
                if var_names[name] is None:
                    var_names[name] = saved_adata.var_names
        if passed:
            raise ValueError(
                f"The model was not trained on {list(passed)}, but on {list(adatas)}."
            )
        missing = [name for name, adata in adatas.items() if adata is None]
        if missing:
            cls._handle_missing_adatas(missing)

        for name, adata in adatas.items():
            if var_names[name] is not None and not np.array_equal(
                var_names[name], adata.var_names.astype(str)
            ):
                warnings.warn(
                    "var_names for adata passed in does not match var_names of adata "
                    "used to train the model. For valid results, the vars need to be the "
                    "same and in the same order as the adata used to train the model.",
                    UserWarning,
                    stacklevel=settings.warnings_stacklevel,
                )

        attr_dict = saved["attr_dict"]
        registries = attr_dict.pop("registries_")
        for adata, registry in zip(adatas.values(), registries, strict=True):
            if _MODEL_NAME_KEY in registry and registry[_MODEL_NAME_KEY] != cls.__name__:
                raise ValueError("It appears you are loading a model from a different class.")
            if _SETUP_ARGS_KEY not in registry:
                raise ValueError(
                    "Saved model does not contain original setup inputs. "
                    "Cannot load the original setup."
                )
            cls.setup_anndata(adata, source_registry=registry, **registry[_SETUP_ARGS_KEY])

        init_params = attr_dict.pop("init_params_")
        if "non_kwargs" in init_params:
            non_kwargs, kwargs = init_params["non_kwargs"], init_params["kwargs"]
        else:  # older format: the variable keyword arguments are the dictionaries
            non_kwargs = {k: v for k, v in init_params.items() if not isinstance(v, dict)}
            kwargs = {k: v for k, v in init_params.items() if isinstance(v, dict)}
        kwargs = {k: v for group in kwargs.values() for k, v in group.items()}
        model = cls._init_from_saved(adatas, {**non_kwargs, **kwargs})

        for attr, val in attr_dict.items():
            setattr(model, attr, val)

        model.module.load_state_dict(saved["model_state_dict"])
        model.module.eval()
        model.to_device(device)
        return model

from __future__ import annotations

import copy
import importlib
import logging
import warnings
from typing import TYPE_CHECKING
from unittest import mock

from scvi.hub import HubMetadata as _HubMetadata
from scvi.hub import HubModel as _HubModel
from scvi.hub import HubModelCardHelper as _HubModelCardHelper

if TYPE_CHECKING:
    import torch
    from anndata import AnnData

logger = logging.getLogger(__name__)

# modules of scvi-tools that hub metadata records for the models scvi-tools used to ship
_SCVI_PARENT_MODULES: tuple[str, ...] = ("scvi.model", "scvi.external")
# modules of scviva-tools searched, in order, for a model class
_SCVIVA_PARENT_MODULES: tuple[str, ...] = ("scviva.model", "scviva.external")


def _scviva_parent_module(model_cls_name: str) -> str | None:
    """Return the scviva-tools module that defines ``model_cls_name``, or ``None``."""
    for module_name in _SCVIVA_PARENT_MODULES:
        model_cls = getattr(importlib.import_module(module_name), model_cls_name, None)
        # a class that scviva-tools only re-exports is not one of its models
        if isinstance(model_cls, type) and model_cls.__module__.split(".")[0] == "scviva":
            return module_name
    return None


def resolve_model_parent_module(
    model_cls_name: str, model_parent_module: str = "scvi.model"
) -> str:
    """Return the module to load the hub model class ``model_cls_name`` from.

    The spatial models moved from scvi-tools to scviva-tools in scvi-tools 1.6, but the hub
    repositories uploaded before still record ``scvi.model`` or ``scvi.external`` as the parent
    module of their model class.

    Parameters
    ----------
    model_cls_name
        Name of the model class, for example ``"RNAStereoscope"``.
    model_parent_module
        Parent module recorded in the hub metadata.

    Returns
    -------
    ``"scviva.model"`` or ``"scviva.external"`` if ``model_parent_module`` is a scvi-tools
    module and scviva-tools defines the class. Otherwise ``model_parent_module`` unchanged, so
    that models of scvi-tools (for example :class:`~scvi.model.CondSCVI`) and of custom modules
    are loaded as recorded.
    """
    if model_parent_module in _SCVI_PARENT_MODULES:
        return _scviva_parent_module(model_cls_name) or model_parent_module
    return model_parent_module


def _saved_model_cls_name(local_dir: str, map_location) -> str:
    from scvi.model.base._save_load import _load_saved_files

    attr_dict, _, _, _ = _load_saved_files(local_dir, load_adata=False, map_location=map_location)
    return attr_dict["registry_"]["model_name"]


class HubMetadata(_HubMetadata):
    """:class:`scvi.hub.HubMetadata` that knows the scviva-tools models.

    Use it to upload a scviva-tools model: :meth:`from_dir` records ``scviva.model`` or
    ``scviva.external`` as the parent module, so that the model also loads with
    :class:`scvi.hub.HubModel` wherever scviva-tools is installed.
    """

    @classmethod
    def from_dir(
        cls,
        local_dir: str,
        anndata_version: str,
        map_location: torch.device | str | dict | None = "cpu",
        **kwargs,
    ):
        """Create a `HubMetadata` object from a local directory.

        Parameters
        ----------
        local_dir
            The local directory containing the model files.
        anndata_version
            The version of anndata used during model training.
        map_location
            The device to map model tensors to, passed into :func:`~torch.load`.
        kwargs
            Additional keyword arguments to pass to the HubMetadata initializer. If
            ``model_parent_module`` is not given, it is ``scviva.model`` or ``scviva.external``
            for a scviva-tools model and inferred by scvi-tools otherwise.
        """
        if "model_parent_module" not in kwargs:
            parent_module = _scviva_parent_module(_saved_model_cls_name(local_dir, map_location))
            if parent_module is not None:
                kwargs["model_parent_module"] = parent_module
        return super().from_dir(local_dir, anndata_version, map_location=map_location, **kwargs)


class HubModelCardHelper(_HubModelCardHelper):
    """:class:`scvi.hub.HubModelCardHelper` that knows the scviva-tools models.

    Notes
    -----
    scvi-tools writes model cards only for the model classes it has a description for; among
    the scviva-tools models that is :class:`~scviva.external.RNAStereoscope`. For the others,
    pass your own :class:`~huggingface_hub.ModelCard` to :class:`~scviva.hub.HubModel`.
    """

    @classmethod
    def from_dir(
        cls,
        local_dir: str,
        license_info: str,
        anndata_version: str,
        data_is_minified: bool | None = None,
        map_location: torch.device | str | dict | None = "cpu",
        **kwargs,
    ):
        """Create a `HubModelCardHelper` object from a local directory.

        Parameters
        ----------
        local_dir
            The local directory containing the model files.
        license_info
            The license information for the model.
        anndata_version
            The version of anndata used during model training.
        data_is_minified
            Whether the training data uploaded with the model has been minified.
        map_location
            The device to map model tensors to, passed into :func:`~torch.load`.
        kwargs
            Additional keyword arguments to pass to the HubModelCardHelper initializer. If
            ``model_parent_module`` is not given, it is ``scviva.model`` or ``scviva.external``
            for a scviva-tools model and inferred by scvi-tools otherwise.
        """
        if "model_parent_module" not in kwargs:
            parent_module = _scviva_parent_module(_saved_model_cls_name(local_dir, map_location))
            if parent_module is not None:
                kwargs["model_parent_module"] = parent_module
        return super().from_dir(
            local_dir,
            license_info,
            anndata_version,
            data_is_minified=data_is_minified,
            map_location=map_location,
            **kwargs,
        )


class HubModel(_HubModel):
    """:class:`scvi.hub.HubModel` that loads the spatial models from scviva-tools.

    The spatial models (for example :class:`~scviva.external.RNAStereoscope`) were removed from
    scvi-tools in version 1.6, so :class:`scvi.hub.HubModel` cannot load the hub repositories
    that record them under ``scvi.model`` or ``scvi.external``. This class loads those with the
    scviva-tools class of the same name (see
    :func:`~scviva.hub.resolve_model_parent_module`). Every other model, for example the
    :class:`~scvi.model.CondSCVI` references of :class:`~scviva.model.DestVI`, is loaded as by
    scvi-tools. All other methods and attributes are those of :class:`scvi.hub.HubModel`.

    Parameters
    ----------
    local_dir
        Local directory where the data and pre-trained model reside.
    repo_name
        ID of the Hugging Face repo where this model is uploaded.
    metadata
        Either an instance of :class:`~scvi.hub.HubMetadata` or a path to a file on disk where
        this metadata can be read from. By default, read from ``local_dir``.
    model_card
        The model card: a :class:`~huggingface_hub.ModelCard`, a
        :class:`~scvi.hub.HubModelCardHelper` or a path to a file. By default, read from
        ``local_dir``.

    Examples
    --------
    >>> import scviva.hub
    >>> from scviva.external import SpatialStereoscope
    >>> hub_model = scviva.hub.HubModel.pull_from_huggingface_hub(
    ...     "scvi-tools/tabula-sapiens-trachea-stereoscope"
    ... )
    >>> sc_model = hub_model.model  # a scviva.external.RNAStereoscope
    >>> # the hub references are indexed by Ensembl gene IDs
    >>> st_adata.var_names = st_adata.var["gene_ids"]
    >>> st_adata = st_adata[:, st_adata.var_names.isin(sc_model.adata.var_names)].copy()
    >>> SpatialStereoscope.setup_anndata(st_adata)
    >>> st_model = SpatialStereoscope.from_rna_model(st_adata, sc_model)
    """

    def load_model(
        self,
        adata: AnnData | None = None,
        accelerator: str = "auto",
        device: str | int | None = "auto",
    ):
        """Loads the model.

        Parameters
        ----------
        adata
            The data to load the model with, if not None. If None, the data in the local
            directory is used and, if there is none, the training data linked in the model
            card.
        accelerator
            Accelerator passed to the ``load`` method of the model class.
        device
            Device passed to the ``load`` method of the model class.
        """
        recorded = self._metadata
        parent_module = resolve_model_parent_module(
            recorded.model_cls_name, recorded.model_parent_module
        )
        if parent_module == recorded.model_parent_module:
            return super().load_model(adata=adata, accelerator=accelerator, device=device)

        logger.info(
            f"Loading {recorded.model_cls_name} from {parent_module} "
            f"(recorded parent module: {recorded.model_parent_module})."
        )
        # scvi-tools reads the parent module from the metadata, which must stay as recorded
        resolved = copy.copy(recorded)
        resolved.model_parent_module = parent_module
        self._metadata = resolved
        try:
            return super().load_model(adata=adata, accelerator=accelerator, device=device)
        finally:
            self._metadata = recorded

    def push_to_huggingface_hub(
        self, repo_name: str, *args, collection_name: str | None = None, **kwargs
    ):
        """Push this model to Hugging Face.

        As :meth:`scvi.hub.HubModel.push_to_huggingface_hub`, except that a scviva-tools model
        other than Stereoscope is added to no collection of the ``scvi-tools`` organization:
        scvi-tools picks the collection from the class name and has none for these models
        (``SCVIVA`` would be filed under scVI).
        """
        cls_name = self.metadata.model_cls_name
        skip_collection = (
            collection_name != "test"
            and "Stereoscope" not in cls_name
            and (
                self.metadata.model_parent_module in _SCVIVA_PARENT_MODULES
                or _scviva_parent_module(cls_name) is not None
            )
        )
        if not skip_collection:
            return super().push_to_huggingface_hub(
                repo_name, *args, collection_name=collection_name, **kwargs
            )
        warnings.warn(
            f"{cls_name} has no collection in the scvi-tools organization; the model is "
            "uploaded without adding it to a collection.",
            UserWarning,
            stacklevel=2,
        )
        with mock.patch("huggingface_hub.add_collection_item"):
            return super().push_to_huggingface_hub(
                repo_name, *args, collection_name=collection_name, **kwargs
            )

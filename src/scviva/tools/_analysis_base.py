from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from collections.abc import Mapping

    from anndata import AnnData


class AnalysisBase:
    """Base of the analysis objects of the tools: ``HarremanAnalysis`` and ``VisionAnalysis``.

    Holds the AnnData, and tracks which steps were run on it.

    Parameters
    ----------
    adata
        The AnnData to analyze. Results are written into it.
    """

    # Step that has to be run before each step
    _step_prerequisites: ClassVar[Mapping[str, str | None]] = {}
    # Name of the object in messages, e.g. "ha" for "Call ha.setup()"
    _short_name: ClassVar[str]

    def __init__(self, adata: AnnData) -> None:
        from anndata import AnnData as _AnnData

        if not isinstance(adata, _AnnData):
            raise TypeError(f"Expected AnnData, got {type(adata).__name__}")
        self._adata = adata
        self._completed_steps: set[str] = set()

    def _require(self, step: str) -> None:
        prereq = self._step_prerequisites.get(step)
        if prereq is not None and prereq not in self._completed_steps:
            raise RuntimeError(
                f"{step}() requires {prereq}() to be run first. "
                f"Call {self._short_name}.{prereq}() before continuing."
            )

    @property
    def adata(self) -> AnnData:
        """The working AnnData object."""
        return self._adata

    @property
    def is_set_up(self) -> bool:
        """True if :meth:`setup` has been called."""
        return "setup" in self._completed_steps


class AccessorBase:
    """Base of the accessors of an analysis object, e.g. ``ha.tl``.

    Created automatically by the analysis object; users do not instantiate it directly.

    Parameters
    ----------
    analysis
        The analysis object whose AnnData is used when ``adata`` is not passed.
    """

    def __init__(self, analysis: AnalysisBase) -> None:
        self._analysis = analysis

    def _resolve(self, adata: AnnData | None) -> AnnData:
        return adata if adata is not None else self._analysis._adata

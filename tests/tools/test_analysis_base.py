import numpy as np
import pytest
from anndata import AnnData

from scviva.tools import HarremanAnalysis, VisionAnalysis


@pytest.mark.parametrize(
    ("analysis_cls", "step", "name"),
    [
        (HarremanAnalysis, "compute_gene_pairs", "ha"),
        (VisionAnalysis, "compute_signatures", "va"),
    ],
)
def test_analysis_base(analysis_cls, step, name):
    with pytest.raises(TypeError, match="Expected AnnData, got ndarray"):
        analysis_cls(np.ones((3, 2)))

    adata = AnnData(np.ones((3, 2)))
    analysis = analysis_cls(adata)
    assert analysis.adata is adata
    assert not analysis.is_set_up
    with pytest.raises(RuntimeError, match=rf"{step}\(\) requires setup\(\).*Call {name}.setup"):
        analysis._require(step)
    analysis._completed_steps.add("setup")
    assert analysis.is_set_up
    analysis._require(step)

    # Accessors use the AnnData of the analysis unless another one is passed
    other = adata.copy()
    assert analysis.tl._resolve(None) is adata
    assert analysis.tl._resolve(other) is other

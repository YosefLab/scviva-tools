import pytest


@pytest.fixture
def real_gpu_neighbors():
    """Request this to keep the real ``knn._gpu_neighbors`` (see ``_cpu_neighbor_search``)."""


@pytest.fixture(autouse=True)
def _cpu_neighbor_search(request, monkeypatch):
    """Neighbor graphs are searched on the CPU unless a test replaces ``_gpu_neighbors``.

    With the default ``use_gpu=None`` the graph comes from cuML where it is installed (float32)
    and from scikit-learn elsewhere, so the same test would compare different graphs on
    different runners.
    """
    if "real_gpu_neighbors" in request.fixturenames:
        return
    from scviva.tools.harreman.tools import knn

    monkeypatch.setattr(knn, "_gpu_neighbors", lambda *args, **kwargs: None)

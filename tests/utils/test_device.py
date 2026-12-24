import pytest
import torch

import scviva.utils._device as device_utils
from scviva.utils import resolve_device, stats_dtype
from scviva.utils._device import to_compressed, to_torch_sparse


def test_resolve_device_auto_falls_back_when_cuda_unusable(monkeypatch):
    """`cuda.is_available()` can be True while torch has no working CUDA build;
    `resolve_device` must fall back gracefully rather than raise. The allocation
    probe is forced to fail here rather than relying on the host genuinely lacking
    CUDA: on the real test_cuda.yaml GPU runner the probe would otherwise succeed
    (CUDA truly is usable there), making `resolve_device` correctly return "cuda"
    and this assertion fail."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    def broken_probe(*args, **kwargs):
        raise RuntimeError("simulated: CUDA reports available but is not usable")

    monkeypatch.setattr(torch, "tensor", broken_probe)
    assert resolve_device("auto").type == "cpu"


def test_resolve_device_auto_prefers_mps_over_cpu(monkeypatch):
    """Only the availability *preference* is under test here, not real hardware:
    `resolve_device` also probes the device with a real allocation
    (`torch.tensor(..., device=...)`) before committing to it, which would fail on
    any host without actual MPS (e.g. the ubuntu-latest CI matrix) and silently fall
    back to cpu, defeating the assertion below. So the probe is mocked out too; its
    return value is discarded by `resolve_device`, so a no-op stand-in is enough."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch, "tensor", lambda *args, **kwargs: None)
    assert resolve_device("auto").type == "mps"


def test_resolve_device_auto_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"


def test_resolve_device_explicit_string():
    assert resolve_device("cpu") == torch.device("cpu")


def test_stats_dtype_mps_is_float32():
    assert stats_dtype(torch.device("mps")) == torch.float32


def test_stats_dtype_cpu_is_float64():
    assert stats_dtype(torch.device("cpu")) == torch.float64


def test_stats_dtype_accepts_device_string():
    assert stats_dtype("mps") == torch.float32
    assert stats_dtype("cpu") == torch.float64


# Sparse tensors on devices without sparse CSR support (MPS): COO instead.
def _sparse_case():
    import numpy as np
    from scipy import sparse

    rng = np.random.default_rng(0)
    return sparse.random(30, 20, density=0.2, format="csr", random_state=0), rng.random((20, 4))


@pytest.mark.parametrize("csr_supported", [True, False])
def test_to_torch_sparse_layout_and_product(monkeypatch, csr_supported):
    import numpy as np

    monkeypatch.setattr(device_utils, "_supports_sparse_csr", lambda device_type: csr_supported)
    W, X = _sparse_case()
    W_t = to_torch_sparse(W, torch.float64, torch.device("cpu"))
    assert W_t.layout == (torch.sparse_csr if csr_supported else torch.sparse_coo)
    np.testing.assert_allclose(torch.sparse.mm(W_t, torch.from_numpy(X)).numpy(), W @ X)
    # csc input and transposes are converted too
    W_T = to_torch_sparse(W.T, torch.float64, "cpu")  # device strings are accepted too
    np.testing.assert_allclose(W_T.to_dense().numpy(), W.T.toarray())


@pytest.mark.parametrize("csr_supported", [True, False])
def test_to_compressed(monkeypatch, csr_supported):
    monkeypatch.setattr(device_utils, "_supports_sparse_csr", lambda device_type: csr_supported)
    coo = torch.tensor([[0.0, 2.0], [3.0, 0.0]]).to_sparse()
    out = to_compressed(coo)
    assert out.layout == (torch.sparse_csr if csr_supported else torch.sparse_coo)
    torch.testing.assert_close(out.to_dense(), coo.to_dense())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_to_torch_sparse_on_mps():
    import numpy as np

    W, X = _sparse_case()
    W_t = to_torch_sparse(W, torch.float32, torch.device("mps"))
    assert W_t.device.type == "mps"
    out = torch.sparse.mm(W_t, torch.tensor(X, dtype=torch.float32, device="mps"))
    np.testing.assert_allclose(out.cpu().numpy(), W @ X, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mm_works", [True, False])
def test_supports_sparse_csr_requires_sparse_mm(monkeypatch, mm_works):
    """A device that can store a CSR tensor but cannot multiply it must keep COO."""
    # Pretend any device accepts the probe tensors (they stay on CPU).
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *args, **kwargs: self)
    if not mm_works:

        def no_kernel(*args, **kwargs):
            raise NotImplementedError("no sparse CSR mm kernel")

        monkeypatch.setattr(torch.sparse, "mm", no_kernel)
    assert device_utils._supports_sparse_csr.__wrapped__("fakegpu") is mm_works

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from scipy import sparse


def resolve_device(device: torch.device | str) -> torch.device:
    """Resolve device string, preferring CUDA, then MPS, then CPU in "auto" mode.

    Parameters
    ----------
    device
        Requested device. ``None`` or ``"auto"`` selects CUDA if available, else MPS if
        available, else CPU. Any other string is passed to :class:`torch.device`. If the
        resolved device is CUDA or MPS but a test tensor cannot be allocated on it, CPU is
        used instead.

    Returns
    -------
    The resolved :class:`torch.device`.
    """
    if device is None or (isinstance(device, str) and device == "auto"):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    if isinstance(device, str):
        device = torch.device(device)
    if device.type in ("cuda", "mps"):
        try:
            torch.tensor([0.0], device=device)
        except (RuntimeError, AssertionError):
            device = torch.device("cpu")
    return device


def stats_dtype(device: torch.device | str) -> torch.dtype:
    """Preferred floating dtype for statistical computations on ``device``.

    MPS has no float64 kernel support (a Metal hardware limitation, not a
    version gap), so double-precision statistics fall back to float32 there;
    CPU and CUDA keep float64 for numerical stability.

    Parameters
    ----------
    device
        Device (or device string, e.g. ``"cpu"``, ``"cuda"``, ``"mps"``) on which the
        statistics will be computed.

    Returns
    -------
    ``torch.float32`` if ``device`` is an MPS device, otherwise ``torch.float64``.
    """
    device_type = device.type if isinstance(device, torch.device) else torch.device(device).type
    return torch.float32 if device_type == "mps" else torch.float64


@cache
def _supports_sparse_csr(device_type: str) -> bool:
    """Whether a device of this type can hold a sparse CSR tensor and multiply it.

    MPS has no sparse CSR/CSC support (torch 2.16), while sparse COO works there. Probed once
    rather than compared against a torch version, so the CSR path is used as soon as a torch
    build supports it. The probe also runs a tiny ``torch.sparse.mm``: a torch build could let
    a device store CSR before its product kernels exist, and switching to CSR then would only
    fail later, in the statistics.
    """
    if device_type == "cpu":
        return True
    try:
        csr = torch.sparse_csr_tensor(
            torch.zeros(2, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            torch.ones(1),
            size=(1, 1),
        ).to(device_type)
        torch.sparse.mm(csr, torch.ones(1, 1).to(device_type))
    except (NotImplementedError, RuntimeError):
        return False
    return True


def to_torch_sparse(
    matrix: sparse.spmatrix | sparse.sparray, dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    """Move a scipy sparse matrix to ``device`` as a torch sparse tensor.

    Sparse CSR where the device supports it (CPU, CUDA), otherwise coalesced sparse COO (MPS).
    Both support the products, transposes and sums the statistics use.
    """
    device = torch.device(device)
    if _supports_sparse_csr(device.type):
        csr = matrix.tocsr()
        return torch.sparse_csr_tensor(
            torch.tensor(csr.indptr, dtype=torch.long, device=device),
            torch.tensor(csr.indices, dtype=torch.long, device=device),
            torch.tensor(csr.data, dtype=dtype, device=device),
            size=csr.shape,
            device=device,
        )
    coo = matrix.tocoo()
    return torch.sparse_coo_tensor(
        torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.long, device=device),
        torch.tensor(coo.data, dtype=dtype, device=device),
        size=coo.shape,
        device=device,
    ).coalesce()


def to_compressed(tensor: torch.Tensor) -> torch.Tensor:
    """Convert a sparse COO tensor to CSR where its device supports CSR, else coalesce it."""
    if _supports_sparse_csr(tensor.device.type):
        return tensor.to_sparse_csr()
    return tensor.coalesce()

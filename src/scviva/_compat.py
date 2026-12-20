"""Compatibility shims that must run before anything imports pyro.

Imported first by :mod:`scviva` (and by the test suite's ``conftest.py``, which imports scvi-tools
before scviva).
"""

from __future__ import annotations

import torch

# torch 2.16 removed `torch.jit.script`, but every released pyro reads it at import time
# (`pyro.distributions.util` uses it as a lazy decorator default), so `import pyro`, and with
# it scvi-tools and scviva, fails with an AttributeError. Restore it as a no-op: neither
# scvi-tools nor scviva uses pyro's JIT. This patches a torch attribute globally, so user code
# that calls `torch.jit.script` gets the function back uncompiled instead of an AttributeError.
# TODO: remove once a pyro release supports torch 2.16.
if not hasattr(torch.jit, "script"):

    def _script_noop(obj=None, *args, **kwargs):
        return obj

    torch.jit.script = _script_noop

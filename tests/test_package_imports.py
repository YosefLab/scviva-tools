"""Subpackages must be reachable as attributes after a plain ``import scviva``.

Run in a fresh interpreter so that submodules already imported by other tests
(or by pytest collection) can't mask a missing eager import.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

ATTRIBUTE_PATHS = [
    "scviva.model.SCVIVA",
    "scviva.model.ResolVI",
    "scviva.model.DestVI",
    "scviva.model.GIMVI",
    "scviva.data.SpatialCoordsField",
    "scviva.external.Tangram",
    "scviva.module.JVAE",
    "scviva.train.GIMVITrainingPlan",
    "scviva.utils.resolve_device",
    "scviva.ResolVI",
    "scviva.tl",
    "scviva.pl",
]

# Importing scviva takes several seconds, so every path is checked in one interpreter instead
# of one interpreter per path. The top-level names are looked up in the module's namespace
# first, before any attribute access: walking a path could import a subpackage as a side
# effect (`scviva.ResolVI` is resolved lazily) and hide that another one is not eagerly
# imported.
_SCRIPT = """
import json, sys
import scviva

paths = json.loads(sys.argv[1])
lazy = set(scviva._MODEL_NAMES)
errors = {}
for path in paths:
    top = path.split(".")[1]
    if top not in vars(scviva) and top not in lazy:
        errors[path] = f"scviva.{top} is not set by a plain `import scviva`"
for path in paths:
    if path in errors:
        continue
    try:
        eval(path)
    except Exception as err:
        errors[path] = repr(err)
print("RESULT " + json.dumps(errors))
"""


@pytest.fixture(scope="module")
def attribute_errors() -> dict[str, str]:
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, json.dumps(ATTRIBUTE_PATHS)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    line = next(ln for ln in reversed(result.stdout.splitlines()) if ln.startswith("RESULT "))
    return json.loads(line.removeprefix("RESULT "))


@pytest.mark.parametrize("path", ATTRIBUTE_PATHS)
def test_attribute_access_after_plain_import(path: str, attribute_errors):
    assert path not in attribute_errors, attribute_errors[path]

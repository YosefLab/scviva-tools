"""Correctness + performance comparison of the blocked / CSR hotspot implementation.

Compares the current ``compute_local_autocorrelation`` / ``compute_local_correlation``
against the original (pre-fix) implementation, which is loaded straight from git so both
versions run side by side in the same process on the same data.

The baseline git ref defaults to ``74aaf99`` (``main`` before the batching + CSR fix) and
can be overridden with ``HOTSPOT_BASELINE_REF``.

Run (prints a timing / peak-memory table)::

    pytest tests/tools/harreman/test_hotspot_performance.py --optional -s

Benchmark size can be tuned with ``HOTSPOT_BENCH_CELLS``, ``HOTSPOT_BENCH_GENES``,
``HOTSPOT_BENCH_CORR_GENES``, ``HOTSPOT_BENCH_NEIGHBORS`` and ``HOTSPOT_BENCH_REPEATS``.
"""

from __future__ import annotations

import gc
import os
import statistics
import subprocess
import sys
import time
import tracemalloc
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from anndata import AnnData

import scviva.tools.harreman.hotspot.local_autocorrelation as new_auto
import scviva.tools.harreman.hotspot.local_correlation as new_corr
from scviva.tools.harreman.tools.knn import compute_knn_graph

BASELINE_REF = os.environ.get("HOTSPOT_BASELINE_REF", "74aaf99")
REPO_ROOT = Path(__file__).resolve().parents[3]
HOTSPOT_PKG = "scviva.tools.harreman.hotspot"
HOTSPOT_SRC = "src/scviva/tools/harreman/hotspot"

N_CELLS = int(os.environ.get("HOTSPOT_BENCH_CELLS", 20_000))
N_GENES = int(os.environ.get("HOTSPOT_BENCH_GENES", 2_000))
N_CORR_GENES = int(os.environ.get("HOTSPOT_BENCH_CORR_GENES", 500))
N_NEIGHBORS = int(os.environ.get("HOTSPOT_BENCH_NEIGHBORS", 10))
N_REPEATS = int(os.environ.get("HOTSPOT_BENCH_REPEATS", 3))

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.cuda,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
        ],
    ),
]


# ── Baseline loading ──────────────────────────────────────────────────────────


def _load_baseline_module(name: str) -> types.ModuleType:
    """Exec ``<BASELINE_REF>:hotspot/<name>.py`` as a sibling module of the hotspot package.

    Registering it inside the package keeps its relative imports (``from . import models``)
    working against the installed code, so only the file under test differs.
    """
    mod_name = f"{HOTSPOT_PKG}._baseline_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    try:
        src = subprocess.check_output(
            ["git", "show", f"{BASELINE_REF}:{HOTSPOT_SRC}/{name}.py"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"cannot load baseline {name} from git ref {BASELINE_REF!r}: {e}")
    module = types.ModuleType(mod_name)
    module.__package__ = HOTSPOT_PKG
    module.__file__ = f"<{BASELINE_REF}:{HOTSPOT_SRC}/{name}.py>"
    sys.modules[mod_name] = module
    exec(compile(src, module.__file__, "exec"), module.__dict__)
    return module


@pytest.fixture(scope="module")
def baseline():
    return types.SimpleNamespace(
        auto=_load_baseline_module("local_autocorrelation"),
        corr=_load_baseline_module("local_correlation"),
    )


# ── Data ──────────────────────────────────────────────────────────────────────


def _make_adata(n_cells: int, n_genes: int, n_neighbors: int, seed: int = 0) -> AnnData:
    """Sparse synthetic spatial data with a mix of spatially patterned and noise genes."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 1000, size=(n_cells, 2))
    # Half the genes follow a smooth spatial field, half are pure noise
    freqs = rng.uniform(0.002, 0.01, size=(n_genes, 2))
    phases = rng.uniform(0, 2 * np.pi, size=n_genes)
    field = np.sin(coords @ freqs.T + phases)  # (cells, genes)
    spatial_genes = np.arange(n_genes) < n_genes // 2
    rate = 0.3 * np.exp(np.where(spatial_genes, 1.0, 0.0) * field)
    X = rng.poisson(rate).astype(np.float32)
    X[:, -3:] = 0  # some all-zero genes to exercise the gene filter
    adata = AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame(index=[f"cell{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"gene{i}" for i in range(n_genes)]),
        obsm={"spatial": coords},
    )
    compute_knn_graph(adata, compute_neighbors_on_key="spatial", n_neighbors=n_neighbors)
    return adata


@pytest.fixture(scope="module")
def adata_small():
    return _make_adata(n_cells=1_500, n_genes=120, n_neighbors=8)


@pytest.fixture(scope="module")
def adata_bench():
    return _make_adata(n_cells=N_CELLS, n_genes=N_GENES, n_neighbors=N_NEIGHBORS)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _run_auto(fn, adata, device, **kw):
    ad = adata.copy()
    fn(ad, model="danb", device=device, **kw)
    return ad


def _run_corr(auto_fn, corr_fn, adata, device, genes):
    ad = adata.copy()
    auto_fn(ad, model="danb", device=device)
    corr_fn(ad, genes=genes, device=device)
    return ad


def _assert_frames_close(a: pd.DataFrame, b: pd.DataFrame, rtol, atol):
    pd.testing.assert_index_equal(a.index, b.index)
    pd.testing.assert_index_equal(a.columns, b.columns)
    for col in a.columns:
        np.testing.assert_allclose(
            a[col].to_numpy(dtype=float),
            b[col].to_numpy(dtype=float),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=f"column {col!r}",
        )


def _tolerances(device):
    # float64 on CPU, float32 (stats_dtype) on GPU; summation order differs between versions
    return (1e-6, 1e-8) if device == "cpu" else (1e-3, 1e-4)


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _bench(call, device, repeats):
    """Return (median seconds, peak memory MiB) of ``call()``.

    Peak memory is CUDA peak allocated on GPU and tracemalloc peak (numpy / python heap;
    torch CPU tensors are not tracked) on CPU, measured on a separate untimed run.
    """
    call()  # warmup (numba JIT, CUDA context / kernels)
    _sync(device)
    times = []
    for _ in range(repeats):
        gc.collect()
        _sync(device)
        t0 = time.perf_counter()
        call()
        _sync(device)
        times.append(time.perf_counter() - t0)

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        call()
        _sync(device)
        peak = torch.cuda.max_memory_allocated() / 2**20
    else:
        tracemalloc.start()
        call()
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    return statistics.median(times), peak


def _bench_or_oom(call, device, repeats):
    """Like :func:`_bench` but returns ``None`` when the device runs out of memory."""
    try:
        return _bench(call, device, repeats)
    except torch.OutOfMemoryError:
        return None
    finally:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


def _report(title, base, new):
    def row(label, r, note=""):
        if r is None:
            return f"  {label:<10}{'OOM':>12}{'OOM':>14}{note}\n"
        return f"  {label:<10}{r[0]:>12.3f}{r[1]:>14.1f}{note}\n"

    summary = "  speedup / memory ratio: n/a (OOM)"
    if base is not None and new is not None:
        summary = (
            f"  speedup x{base[0] / new[0]:.2f}, memory ratio x{base[1] / max(new[1], 1e-9):.2f}"
        )
    print(
        f"\n{title}\n"
        f"  {'':<10}{'time [s]':>12}{'peak [MiB]':>14}\n"
        + row("baseline", base, f"   ({BASELINE_REF})")
        + row("new", new)
        + summary
    )


# ── Correctness: new == baseline ──────────────────────────────────────────────


@pytest.mark.parametrize("device", DEVICES)
def test_autocorrelation_matches_baseline(baseline, adata_small, device):
    base = _run_auto(baseline.auto.compute_local_autocorrelation, adata_small, device)
    new = _run_auto(new_auto.compute_local_autocorrelation, adata_small, device)

    rtol, atol = _tolerances(device)
    _assert_frames_close(
        base.uns["gene_autocorrelation_results"],
        new.uns["gene_autocorrelation_results"],
        rtol,
        atol,
    )
    np.testing.assert_allclose(base.uns["umi_counts"], new.uns["umi_counts"])
    pd.testing.assert_series_equal(
        base.var["local_autocorrelation"], new.var["local_autocorrelation"]
    )


@pytest.mark.parametrize("device", DEVICES)
def test_autocorrelation_blocking_matches_baseline(baseline, adata_small, device, monkeypatch):
    """Force many tiny gene blocks so the block boundaries / thread pool path is exercised."""
    monkeypatch.setattr(new_auto, "_BLOCK_ELEMS", adata_small.n_obs * 7)
    monkeypatch.setattr(new_auto, "_GPU_BLOCK_ELEMS", adata_small.n_obs * 7)
    base = _run_auto(baseline.auto.compute_local_autocorrelation, adata_small, device)
    new = _run_auto(new_auto.compute_local_autocorrelation, adata_small, device)
    rtol, atol = _tolerances(device)
    _assert_frames_close(
        base.uns["gene_autocorrelation_results"],
        new.uns["gene_autocorrelation_results"],
        rtol,
        atol,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_autocorrelation_sample_specific_matches_baseline(baseline, device):
    adata = _make_adata(n_cells=1_200, n_genes=60, n_neighbors=8, seed=1)
    adata.obs["sample"] = pd.Categorical(np.repeat(["s1", "s2"], adata.n_obs // 2))
    compute_knn_graph(
        adata, compute_neighbors_on_key="spatial", n_neighbors=8, sample_key="sample"
    )
    base = _run_auto(baseline.auto.compute_local_autocorrelation, adata, device)
    new = _run_auto(new_auto.compute_local_autocorrelation, adata, device)
    rtol, atol = _tolerances(device)
    _assert_frames_close(
        base.uns["gene_autocorrelation_results"],
        new.uns["gene_autocorrelation_results"],
        rtol,
        atol,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_local_correlation_matches_baseline(baseline, adata_small, device):
    genes = adata_small.var_names[:40].tolist()
    base = _run_corr(
        baseline.auto.compute_local_autocorrelation,
        baseline.corr.compute_local_correlation,
        adata_small,
        device,
        genes,
    )
    new = _run_corr(
        new_auto.compute_local_autocorrelation,
        new_corr.compute_local_correlation,
        adata_small,
        device,
        genes,
    )
    keys = [k for k in base.uns if k.startswith("lc")]
    assert keys, "no local-correlation results found in adata.uns"
    assert set(keys) == {k for k in new.uns if k.startswith("lc")}
    rtol, atol = _tolerances(device)
    for k in keys:
        a, b = base.uns[k], new.uns[k]
        if isinstance(a, pd.DataFrame):
            _assert_frames_close(a, b, rtol, atol)
        else:
            np.testing.assert_allclose(
                np.asarray(a, dtype=float),
                np.asarray(b, dtype=float),
                rtol=rtol,
                atol=atol,
                err_msg=k,
            )


# ── Performance ───────────────────────────────────────────────────────────────


@pytest.mark.optional
@pytest.mark.parametrize("device", DEVICES)
def test_autocorrelation_performance(baseline, adata_bench, device):
    results = {}
    for label, fn in [
        ("baseline", baseline.auto.compute_local_autocorrelation),
        ("new", new_auto.compute_local_autocorrelation),
    ]:
        results[label] = _bench_or_oom(
            lambda fn=fn: _run_auto(fn, adata_bench, device), device, N_REPEATS
        )

    _report(
        f"compute_local_autocorrelation [{device}] "
        f"{adata_bench.n_obs} cells x {adata_bench.n_vars} genes, k={N_NEIGHBORS}",
        results["baseline"],
        results["new"],
    )
    assert results["new"] is not None, "new implementation ran out of memory"
    if results["baseline"] is None:
        return  # baseline OOM: nothing to compare against

    # Sanity: same answer at benchmark scale
    base = _run_auto(baseline.auto.compute_local_autocorrelation, adata_bench, device)
    new = _run_auto(new_auto.compute_local_autocorrelation, adata_bench, device)
    rtol, atol = _tolerances(device)
    _assert_frames_close(
        base.uns["gene_autocorrelation_results"],
        new.uns["gene_autocorrelation_results"],
        rtol,
        atol,
    )


@pytest.mark.optional
@pytest.mark.parametrize("device", DEVICES)
def test_local_correlation_performance(baseline, adata_bench, device):
    # Autocorrelation is a prerequisite; run it once with the new code and only time
    # compute_local_correlation itself.
    prepared = _run_auto(new_auto.compute_local_autocorrelation, adata_bench, device)
    genes = prepared.var_names[: min(N_CORR_GENES, prepared.n_vars - 3)].tolist()

    results = {}
    for label, fn in [
        ("baseline", baseline.corr.compute_local_correlation),
        ("new", new_corr.compute_local_correlation),
    ]:
        results[label] = _bench_or_oom(
            lambda fn=fn: fn(prepared, genes=genes, device=device), device, N_REPEATS
        )

    _report(
        f"compute_local_correlation [{device}] {prepared.n_obs} cells x {len(genes)} genes",
        results["baseline"],
        results["new"],
    )
    assert results["new"] is not None, "new implementation ran out of memory"

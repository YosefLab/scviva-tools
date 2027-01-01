"""Signature autocorrelation within groups of observations (e.g. per cell type)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

_SIGNATURE_KIND = "signature"


def _layer_values(adata: AnnData, layer: str | None, mask: np.ndarray):
    x = adata.X if layer is None else adata.layers[layer]
    return x[mask]


def _rank_corr(scores: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Spearman correlation of each column of ``scores`` with each column of ``other``."""

    def ranked(m):
        r = np.apply_along_axis(rankdata, 0, m)
        r = r - r.mean(axis=0)
        norm = np.linalg.norm(r, axis=0)
        return r / np.where(norm > 0, norm, np.inf)

    return ranked(scores).T @ ranked(other)  # (n_scores, n_other)


def _knn_weights_by_sample(coords, samples, k: int, exact: bool):
    """VISION kNN weights built within each sample (block-diagonal); ``samples`` may be None."""
    from scipy.sparse import coo_matrix

    from scviva.tools.vision.tools.knn import compute_knn_weights

    if samples is None:
        return compute_knn_weights(coords, K=min(k, len(coords) - 1), exact=exact)
    rows, cols, vals = [], [], []
    for sample in pd.unique(samples):
        idx = np.flatnonzero(samples == sample)
        w = compute_knn_weights(coords[idx], K=min(k, len(idx) - 1), exact=exact).tocoo()
        rows.append(idx[w.row])
        cols.append(idx[w.col])
        vals.append(w.data)
    n = len(coords)
    return coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()


def compute_signatures_per_group(
    adata: AnnData,
    groupby: str,
    compute_neighbors_on_key: str = "spatial",
    sample_key: str | None = None,
    norm_data_key: str | Sequence[str | None] | None = None,
    signature_varm_key: str = "signatures",
    groups: Sequence[str] | None = None,
    num_neighbors: int | None = None,
    min_obs: int = 20,
    leakage_obsm_key: str | None = None,
    regress_out_obsm_key: str | None = None,
    numeric_obsm_key: str | None = None,
    sig_norm_method: str = "znorm_columns",
    exact_knn: bool = True,
    device: str = "auto",
    random_state: int = 0,
) -> pd.DataFrame:
    """Signature autocorrelation (Geary's C) computed separately within each group.

    For each group (e.g. each cell type), the observations of the group get their own VISION
    neighbour graph, built on ``adata.obsm[compute_neighbors_on_key]`` among them only, and every
    signature is scored and tested on that graph against matched random background signatures,
    as in :meth:`~scviva.tools.vision.VisionAnalysis.compute_signatures`. With spot coordinates
    and one observation per (spot, cell type)
    (:func:`~scviva.tools.vision.setup_adata_from_destvi`), this asks which signatures of a cell
    type are spatially organised among the spots that contain it.

    The graph should not be built on a space the scored values are derived from (e.g. a model
    latent the expression is decoded from): every signature then varies smoothly over the graph,
    and the test measures variation along that latent rather than structure in the tissue.

    Parameters
    ----------
    adata
        AnnData with the signatures in ``adata.varm[signature_varm_key]`` (see
        :func:`~scviva.tools.vision.load_signatures`).
    groupby
        Column of ``adata.obs`` with the groups.
    compute_neighbors_on_key
        Key in ``adata.obsm`` with the coordinates of the neighbour graph.
    sample_key
        Column of ``adata.obs`` with the sample (e.g. tissue section) of each observation: the
        neighbours are searched within each sample, so that sections sharing a coordinate frame
        are not connected. Observations alone in their sample within a group are left out.
    norm_data_key
        Layer with normalized, non-log values (``None``: ``adata.X``). A list of layers (e.g.
        posterior draws) runs every layer on the same graphs; summarise with
        :func:`summarize_layers`.
    signature_varm_key
        Key in ``adata.varm`` with the gene x signature matrix.
    groups
        Groups to test (default: all categories of ``groupby``).
    num_neighbors
        Neighbours per observation (default: VISION's ``round(sqrt(n))`` within each group).
    min_obs
        Groups with fewer observations are skipped.
    leakage_obsm_key
        Key in ``adata.obsm`` with per-observation covariates (e.g. the cell-type proportions of
        the spot, a DataFrame with one column per group). For each signature, the largest absolute
        Spearman correlation of its score with any covariate, other than the column named after
        the group itself, is reported (``leakage_r``, ``leakage_with``). A signature of a cell type
        that tracks the proportion of another cell type may reflect composition, not state.
        With ``regress_out_obsm_key``, computed on the adjusted scores.
    regress_out_obsm_key
        Key in ``adata.obsm`` with per-observation covariates regressed out of every signature
        score, real and random background alike, before Geary's C (see
        :func:`~scviva.tools.vision.compute_signature_scores`, ``covariates``). As for
        ``leakage_obsm_key``, the column named after the group is left out, and so are columns
        constant within the group. With the cell-type proportions of the spot (e.g.
        ``"proportions"`` from :func:`~scviva.tools.vision.setup_adata_from_destvi`), a signature
        is called only for the part of its score that the composition of the spots does not
        explain.
    numeric_obsm_key
        Key in ``adata.obsm`` with numeric values to test as well (e.g. the DestVI latent
        ``"gamma"``); their columns are tested like VISION's numeric metadata (rank Geary's C,
        permutation p-value), with ``kind`` set to this key.
    sig_norm_method
        Normalisation of the signature scores (see
        :func:`~scviva.tools.vision.compute_signatures_anndata`).
    exact_knn
        Use the exact neighbour search.
    device
        Compute device for signature scoring.
    random_state
        Seed of the random background signatures.

    Returns
    -------
    Long table with one row per group, layer and tested variable: ``group``, ``layer``,
    ``kind`` (``"signature"`` or ``numeric_obsm_key``), ``variable``, ``c_prime``, ``pvals``,
    ``fdr`` (Benjamini-Hochberg over all groups, per layer and kind), ``fdr_group`` (within the
    group), ``n_obs``, ``n_neighbors``, and with ``leakage_obsm_key`` ``leakage_r`` and
    ``leakage_with``.
    """
    from scviva.tools.vision.tools.signature import (
        _gearysc_for_dataframe,
        _residualize,
        compute_signature_scores,
        compute_signatures_anndata,
    )

    if groupby not in adata.obs:
        raise KeyError(f"'{groupby}' not found in adata.obs.")
    if compute_neighbors_on_key not in adata.obsm:
        raise KeyError(f"'{compute_neighbors_on_key}' not found in adata.obsm.")
    if sample_key is not None and sample_key not in adata.obs:
        raise KeyError(f"'{sample_key}' not found in adata.obs.")
    if signature_varm_key not in adata.varm:
        raise KeyError(
            f"adata.varm['{signature_varm_key}'] not found; load signatures first "
            "(scviva.tools.vision.load_signatures)."
        )
    layers = (
        [norm_data_key]
        if norm_data_key is None or isinstance(norm_data_key, str)
        else list(norm_data_key)
    )
    for layer in layers:
        if layer is not None and layer not in adata.layers:
            raise KeyError(f"'{layer}' not found in adata.layers.")

    labels = adata.obs[groupby].astype(str).to_numpy()
    if groups is None:
        col = adata.obs[groupby]
        groups = (
            [str(c) for c in col.cat.categories]
            if isinstance(col.dtype, pd.CategoricalDtype)
            else list(pd.unique(labels))
        )
    sig = adata.varm[signature_varm_key]
    if isinstance(sig, pd.DataFrame):
        sig = sig.copy()
    else:
        names = adata.uns.get("signature_names")
        sig = pd.DataFrame(
            sig.toarray() if hasattr(sig, "toarray") else np.asarray(sig),
            index=adata.var_names,
            columns=names if names is not None else None,
        )
    sig.columns = [str(c) for c in sig.columns]

    def covariate_frame(key):
        if key is None:
            return None
        if key not in adata.obsm:
            raise KeyError(f"'{key}' not found in adata.obsm.")
        df = adata.obsm[key]
        df = (
            df.copy()
            if isinstance(df, pd.DataFrame)
            else pd.DataFrame(np.asarray(df), index=adata.obs_names)
        )
        df.columns = [str(c) for c in df.columns]
        return df

    leak = covariate_frame(leakage_obsm_key)
    regress = covariate_frame(regress_out_obsm_key)
    numeric = None
    if numeric_obsm_key is not None:
        numeric = adata.obsm[numeric_obsm_key]
        if not isinstance(numeric, pd.DataFrame):
            numeric = pd.DataFrame(
                np.asarray(numeric),
                index=adata.obs_names,
                columns=[f"{numeric_obsm_key}_{i}" for i in range(np.shape(numeric)[1])],
            )

    samples_all = None if sample_key is None else adata.obs[sample_key].astype(str).to_numpy()
    tables = []
    for group in groups:
        mask = labels == str(group)
        if samples_all is not None:
            counts = pd.Series(samples_all[mask]).value_counts()
            alone = counts.index[counts < 2]
            if len(alone):
                mask &= ~np.isin(samples_all, alone)
        n_obs = int(mask.sum())
        if n_obs < min_obs:
            logger.info(
                "Skipping group %r: %d observations (< min_obs=%d).", group, n_obs, min_obs
            )
            continue
        coords = np.asarray(adata.obsm[compute_neighbors_on_key], dtype=float)[mask]
        k = num_neighbors if num_neighbors is not None else max(1, round(np.sqrt(n_obs)))
        k = min(k, n_obs - 1)
        weights = _knn_weights_by_sample(
            coords, None if samples_all is None else samples_all[mask], k, exact_knn
        )

        leak_cols = None
        if leak is not None:
            leak_cols = [c for c in leak.columns if c != str(group)]
            leak_vals = leak.loc[mask, leak_cols].to_numpy(dtype=float)
        covariates = None
        if regress is not None:
            cov = regress.loc[mask, [c for c in regress.columns if c != str(group)]]
            cov = cov.loc[:, cov.nunique() > 1]
            covariates = cov.to_numpy(dtype=float) if cov.shape[1] else None

        for layer in layers:
            sub = AnnData(
                X=_layer_values(adata, layer, mask),
                obs=pd.DataFrame(index=adata.obs_names[mask]),
                var=pd.DataFrame(index=adata.var_names),
            )
            sub.varm[signature_varm_key] = sig
            sub.obsp["weights"] = weights
            compute_signatures_anndata(
                sub, None, signature_varm_key, sig_norm_method=sig_norm_method, device=device
            )
            res = compute_signature_scores(
                sub,
                None,
                signature_varm_key,
                sig_norm_method=sig_norm_method,
                random_state=random_state,
                covariates=covariates,
                device=device,
            )
            res = res.rename_axis("variable").reset_index()
            res.insert(0, "kind", _SIGNATURE_KIND)
            if leak_cols:
                scores = sub.obsm["vision_signatures"][res["variable"]].to_numpy(dtype=float)
                scores = _residualize(scores, covariates)
                r = _rank_corr(scores, leak_vals)
                best = np.nanargmax(np.abs(np.nan_to_num(r)), axis=1)
                res["leakage_r"] = r[np.arange(len(best)), best]
                res["leakage_with"] = np.asarray(leak_cols)[best]
            parts = [res]
            if numeric is not None and layer == layers[0]:
                num = _gearysc_for_dataframe(weights, numeric.loc[mask])
                num = num.rename_axis("variable").reset_index()
                num.insert(0, "kind", numeric_obsm_key)
                parts.append(num)
            for part in parts:
                part = part.rename(columns={"fdr": "fdr_group"})
                part.insert(0, "layer", "X" if layer is None else layer)
                part.insert(0, "group", str(group))
                part["n_obs"] = n_obs
                part["n_neighbors"] = k
                tables.append(part)

    if not tables:
        raise ValueError(f"No group has at least min_obs={min_obs} observations.")
    out = pd.concat(tables, ignore_index=True)
    out["fdr"] = np.nan
    for _, idx in out.groupby(["layer", "kind"]).groups.items():
        out.loc[idx, "fdr"] = multipletests(out.loc[idx, "pvals"], method="fdr_bh")[1]
    front = ["group", "layer", "kind", "variable", "c_prime", "pvals", "fdr", "fdr_group"]
    return out[front + [c for c in out.columns if c not in front]]


def summarize_layers(results: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Summarise :func:`compute_signatures_per_group` results over layers (posterior draws).

    Parameters
    ----------
    results
        Output of :func:`compute_signatures_per_group` run on several layers.
    alpha
        FDR level for calling a variable significant in a layer.

    Returns
    -------
    One row per ``group``, ``kind`` and ``variable``: ``n_layers``, the median and standard
    deviation of ``c_prime``, the median ``pvals`` and ``fdr``, and ``frac_significant`` (fraction
    of layers with ``fdr < alpha``).
    """
    g = results.assign(significant=results["fdr"] < alpha).groupby(
        ["group", "kind", "variable"], sort=False
    )
    return g.agg(
        n_layers=("layer", "nunique"),
        c_prime_median=("c_prime", "median"),
        c_prime_sd=("c_prime", "std"),
        pvals_median=("pvals", "median"),
        fdr_median=("fdr", "median"),
        frac_significant=("significant", "mean"),
    ).reset_index()


__all__ = ["compute_signatures_per_group", "summarize_layers"]

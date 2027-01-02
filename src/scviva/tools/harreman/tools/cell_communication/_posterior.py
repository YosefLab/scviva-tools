"""Communication analyses over posterior draws (DestVI deconvolution, gimVI imputation)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from scviva.utils import resolve_device

from ._ccc_scoring import compute_cell_communication, get_cell_communication_results
from ._ct_ccc_scoring import compute_ct_cell_communication, get_ct_cell_communication_results
from ._stats import _ct_tested_masks, _masked_fdr

if TYPE_CHECKING:
    from anndata import AnnData

_RESERVED = {"layer_key_p_test", "layer_key_np_test"}
# ``adata.uns`` keys describing the posterior draws, written by the setup functions
# (``setup_deconv_adata_from_destvi``, ``setup_adata_from_gimvi``).
POSTERIOR_UNS_KEYS = ("deconv_posterior", "gimvi_posterior")


def _posterior_info(adata: AnnData) -> dict:
    for key in POSTERIOR_UNS_KEYS:
        if key in adata.uns:
            return adata.uns[key]
    return {}


def _default_layers(adata: AnnData, layers: list[str] | None) -> list[str]:
    if layers is None:
        layers = list(_posterior_info(adata).get("layers", []))
    if not layers:
        raise ValueError(
            "No posterior layers: pass `layers` or build adata with "
            "setup_deconv_adata_from_destvi(n_samples > 0) or "
            "setup_adata_from_gimvi(n_samples > 0)."
        )
    return list(layers)


def _table_layer(adata: AnnData, layers: list[str]) -> str:
    mean_layer = _posterior_info(adata).get("mean_layer")
    return mean_layer if mean_layer in adata.layers else layers[0]


def rubin_z(estimates: np.ndarray, within_var: np.ndarray) -> np.ndarray:
    """Combine one score per draw (axis 0) with Rubin's rules into a z-score.

    ``estimates`` are the draws' scores minus their null mean and ``within_var`` the null
    variance of each draw. The total variance adds the between-draw variance of the estimates,
    inflated by ``1 + 1/D``: a score that changes from draw to draw is less certain than any
    single draw suggests. Entries with no variance at all get ``z = 0``.
    """
    n_draws = estimates.shape[0]
    t_bar = estimates.mean(0)
    u_bar = within_var.mean(0)
    b = estimates.var(0, ddof=1) if n_draws > 1 else np.zeros_like(t_bar)
    total = u_bar + (1.0 + 1.0 / n_draws) * b
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(total > 0, t_bar / np.sqrt(total), 0.0)
    return z


def compute_ct_cell_communication_posterior(
    adata: AnnData,
    layers: list[str] | None = None,
    combine: Literal["rubin", "mean_statistic"] = "rubin",
    test: Literal["parametric", "non-parametric", "both"] = "non-parametric",
    sig_threshold: float = 0.05,
    **kwargs,
) -> None:
    """Cell type-aware communication on every posterior draw, combined.

    For deconvolved data (DestVI) or imputed genes (gimVI).

    Runs :func:`compute_ct_cell_communication` on each layer in ``layers`` (default: the draws
    stored by :func:`~scviva.tools.harreman.preprocessing.setup_deconv_adata_from_destvi` or
    :func:`~scviva.tools.harreman.preprocessing.setup_adata_from_gimvi`) with the same arguments
    and seed, so every draw is tested against the same permutations, and combines the draws.

    Non-parametric test, per (cell-type pair, gene pair or metabolite), with ``D`` draws of
    score ``C_d``, permutation null mean ``mu_d`` and variance ``s2_d``:

    - ``"rubin"``: ``z = mean_d(C_d - mu_d) / sqrt(mean_d(s2_d) + (1 + 1/D) var_d(C_d - mu_d))``
      (Rubin's rules for multiple imputation), one-sided p-value ``norm.sf(z)``. The
      uncertainty of the deconvolution (between draws) widens the null.
    - ``"mean_statistic"``: exact permutation p-value of the draw-averaged score
      ``mean_d(C_d)`` against the draw-averaged permutation scores (same permutations in every
      draw). It tests the posterior mean of the score and ignores the between-draw spread.

    Both are stored; ``combine`` selects the one in ``pval``/``FDR`` (and in the result tables'
    ``pval_np``/``FDR_np``). Parametric test: the draws' Z scores are combined with Rubin's rules
    (null variance 1).

    Parameters
    ----------
    adata
        Deconvolved AnnData with the gene pairs computed (``compute_gene_pairs``) and a
        neighbourhood graph.
    layers
        Layers with the posterior draws. Default: ``adata.uns["deconv_posterior"]["layers"]``
        (or ``adata.uns["gimvi_posterior"]["layers"]``).
    combine
        Combination of the non-parametric test that goes into ``pval``/``FDR``.
    test
        Tests to run on every draw (``"non-parametric"`` by default: the draws are counts, so
        the parametric test is valid too, but it keeps the cell-type permutation null).
    sig_threshold
        Threshold of the per-draw p-values counted in ``frac_draws_sig``.
    **kwargs
        Passed to :func:`compute_ct_cell_communication` (e.g. ``model``, ``M``,
        ``seed``, ``subset_gene_pairs``, ``device``). Not ``layer_key_p_test`` or
        ``layer_key_np_test``.

    Returns
    -------
    None. ``adata.uns["ct_ccc_results"]`` holds the combined results in the format of
    :func:`compute_ct_cell_communication` (result tables in ``cell_com_df_gp`` and
    ``cell_com_df_m``, scores ``cs`` averaged over draws), plus, for the non-parametric test,
    ``pval_rubin``, ``pval_mean_statistic``, ``z_rubin``, ``pval_draws`` (draws x pairs x tests)
    and ``frac_draws_sig``; the tables get the columns ``pval_np_rubin``,
    ``pval_np_mean_statistic``, ``Z_np_rubin`` and ``frac_draws_sig``.
    """
    start = time.time()
    if combine not in ("rubin", "mean_statistic"):
        raise ValueError("combine must be 'rubin' or 'mean_statistic'.")
    bad = _RESERVED & set(kwargs)
    if bad:
        raise ValueError(f"{sorted(bad)} are set to each layer; do not pass them.")
    layers = _default_layers(adata, layers)
    run_np = test in ("non-parametric", "both")
    run_p = test in ("parametric", "both")
    verbose = kwargs.get("verbose", False)

    acc: dict = {"np": {}, "p": {}}
    for d, layer in enumerate(layers):
        if verbose:
            print(f"Posterior draw {d + 1}/{len(layers)} (layer '{layer}')...")
        compute_ct_cell_communication(
            adata, layer_key_p_test=layer, layer_key_np_test=layer, test=test, **kwargs
        )
        res = adata.uns["ct_ccc_results"]
        for level in ("gp", "m"):
            if run_np:
                r = res["np"][level]
                perm = np.asarray(r["perm_cs"], dtype=np.float64)
                a = acc["np"].setdefault(
                    level, {"cs": [], "est": [], "var": [], "pval": [], "perm_sum": 0.0}
                )
                cs = np.asarray(r["cs"], dtype=np.float64)
                a["cs"].append(cs)
                a["est"].append(cs - perm.mean(-1))
                a["var"].append(perm.var(-1, ddof=1) if perm.shape[-1] > 1 else np.zeros_like(cs))
                a["pval"].append(np.asarray(r["pval"]))
                a["perm_sum"] = a["perm_sum"] + perm
            if run_p:
                r = res["p"][level]
                a = acc["p"].setdefault(level, {"cs": [], "Z": []})
                a["cs"].append(np.asarray(r["cs"], dtype=np.float64))
                a["Z"].append(np.asarray(r["Z"], dtype=np.float64))

    n_draws = len(layers)
    cell_type_pairs = adata.uns["cell_type_pairs"]
    tested_gp, tested_m = _ct_tested_masks(
        cell_type_pairs,
        adata.uns["gene_pairs_per_ct_pair_ind"],
        len(adata.uns["gene_pairs_ind"]),
        adata.uns["gene_pair_dict"],
    )
    tested = {"gp": tested_gp, "m": tested_m}
    combined: dict = {}
    if run_np:
        combined["np"] = {}
        for level, a in acc["np"].items():
            est, var = np.stack(a["est"]), np.stack(a["var"])
            z = rubin_z(est, var)
            p_rubin = norm.sf(z)
            cs_mean = np.mean(a["cs"], axis=0)
            perm_mean = a["perm_sum"] / n_draws
            m = perm_mean.shape[-1]
            p_mean = ((perm_mean > cs_mean[..., None]).sum(-1) + 1) / (m + 1)
            pvals = np.stack(a["pval"])
            chosen = p_rubin if combine == "rubin" else p_mean
            combined["np"][level] = {
                "cs": cs_mean,
                "pval": chosen,
                "FDR": _masked_fdr(chosen, tested[level]),
                "pval_rubin": p_rubin,
                "z_rubin": z,
                "pval_mean_statistic": p_mean,
                "pval_draws": pvals,
                "frac_draws_sig": (pvals < sig_threshold).mean(0),
            }
    if run_p:
        combined["p"] = {}
        for level, a in acc["p"].items():
            zs = np.stack(a["Z"])
            z = rubin_z(zs, np.ones_like(zs))
            p = norm.sf(z)
            combined["p"][level] = {
                "cs": np.mean(a["cs"], axis=0),
                "Z": z,
                "Z_pval": p,
                "Z_FDR": _masked_fdr(p, tested[level]),
            }

    table_layer = _table_layer(adata, layers)
    adata.uns["ct_ccc_results"] = combined
    adata.uns["layer_key_p_test"] = table_layer
    adata.uns["layer_key_np_test"] = table_layer
    adata.uns["ct_ccc_posterior"] = {"layers": list(layers), "combine": combine, "test": test}
    cell_type_key = adata.uns["cell_type_key"]
    get_ct_cell_communication_results(
        adata,
        table_layer,
        table_layer,
        kwargs.get("model"),
        adata.obs[cell_type_key],
        cell_type_pairs,
        adata.uns["D"],
        test,
        resolve_device(kwargs.get("device", torch.device("cpu"))),
    )
    if run_np:
        _add_columns(adata, combined["np"])
    if verbose:
        print(
            f"Finished the posterior cell type-aware communication analysis ({n_draws} draws) "
            f"in {time.time() - start:.3f} seconds"
        )


def _add_columns(adata: AnnData, combined_np: dict) -> None:
    """Extra non-parametric columns of the result tables, read at the tables' own positions."""
    res = adata.uns["ct_ccc_results"]
    cell_type_pairs = [tuple(p) for p in adata.uns["cell_type_pairs"]]
    k_of = {p: k for k, p in enumerate(cell_type_pairs)}
    positions = [list(adata.uns["gene_pairs_per_ct_pair_ind"].get(p, [])) for p in cell_type_pairs]
    rows_ct = np.array([k for k, pos in enumerate(positions) for _ in pos], dtype=int)
    rows_gp = np.array([g for pos in positions for g in pos], dtype=int)
    metabolites = list(adata.uns["gene_pair_dict"].keys())
    m_of = {m: j for j, m in enumerate(metabolites)}
    df_m = res["cell_com_df_m"]
    rows_ct_m = np.array(
        [k_of[(a, b)] for a, b in zip(df_m["Cell Type 1"], df_m["Cell Type 2"], strict=True)],
        dtype=int,
    )
    rows_m = np.array([m_of[m] for m in df_m["metabolite"]], dtype=int)
    for level, df, (r, c) in (
        ("gp", res["cell_com_df_gp"], (rows_ct, rows_gp)),
        ("m", df_m, (rows_ct_m, rows_m)),
    ):
        v = combined_np[level]
        df["pval_np_rubin"] = v["pval_rubin"][r, c]
        df["Z_np_rubin"] = v["z_rubin"][r, c]
        df["pval_np_mean_statistic"] = v["pval_mean_statistic"][r, c]
        df["frac_draws_sig"] = v["frac_draws_sig"][r, c]


def compute_cell_communication_posterior(
    adata: AnnData,
    layers: list[str] | None = None,
    combine: Literal["rubin", "mean_statistic"] = "rubin",
    test: Literal["parametric", "non-parametric", "both"] = "non-parametric",
    sig_threshold: float = 0.05,
    **kwargs,
) -> None:
    """Cell type-agnostic communication on every posterior draw, combined.

    The cell type-agnostic counterpart of :func:`compute_ct_cell_communication_posterior`: runs
    :func:`compute_cell_communication` on each layer in ``layers`` (default: the draws stored by
    :func:`~scviva.tools.harreman.preprocessing.setup_adata_from_gimvi` or
    :func:`~scviva.tools.harreman.preprocessing.setup_deconv_adata_from_destvi`, or any layers
    holding posterior draws of the same observations) with the same arguments and seed, so every
    draw is tested against the same permutations, and combines the draws.

    The non-parametric test of :func:`compute_cell_communication` permutes either gene of a pair
    (``a``: the second, ``b``: the first) and keeps the larger p-value. Each side is combined
    over the ``D`` draws (score ``C_d``, permutation null mean ``mu_d`` and variance ``s2_d``),
    and the larger p-value of the two sides is kept:

    - ``"rubin"``: ``z = mean_d(C_d - mu_d) / sqrt(mean_d(s2_d) + (1 + 1/D) var_d(C_d - mu_d))``,
      one-sided p-value ``norm.sf(z)``.
    - ``"mean_statistic"``: exact permutation p-value of ``mean_d(C_d)`` against the
      draw-averaged permutation scores.

    Both are stored; ``combine`` selects the one in ``pval``/``FDR`` (BH over all tests) and in
    the result tables' ``pval_np``/``FDR_np``. Parametric test: the draws' Z scores are combined
    with Rubin's rules (null variance 1).

    Parameters
    ----------
    adata
        AnnData with the gene pairs computed (``compute_gene_pairs``) and a neighbourhood graph.
    layers
        Layers with the posterior draws. Default: ``adata.uns["deconv_posterior"]["layers"]``
        (or ``adata.uns["gimvi_posterior"]["layers"]``).
    combine
        Combination of the non-parametric test that goes into ``pval``/``FDR``.
    test
        Tests to run on every draw.
    sig_threshold
        Threshold of the per-draw p-values counted in ``frac_draws_sig``.
    **kwargs
        Passed to :func:`compute_cell_communication` (e.g. ``model``, ``M``, ``seed``,
        ``subset_gene_pairs``, ``device``). Not ``layer_key_p_test``, ``layer_key_np_test`` or
        ``store_permutations``.

    Returns
    -------
    None. ``adata.uns["ccc_results"]`` holds the combined results in the format of
    :func:`compute_cell_communication` (result tables in ``cell_com_df_gp`` and
    ``cell_com_df_m``, scores ``cs`` averaged over draws), plus, for the non-parametric test,
    ``pval_rubin``, ``pval_mean_statistic``, ``z_rubin``, ``pval_draws`` (draws x tests) and
    ``frac_draws_sig``; the tables get the columns ``pval_np_rubin``, ``pval_np_mean_statistic``,
    ``Z_np_rubin`` and ``frac_draws_sig``.
    """
    start = time.time()
    if combine not in ("rubin", "mean_statistic"):
        raise ValueError("combine must be 'rubin' or 'mean_statistic'.")
    bad = (_RESERVED | {"store_permutations"}) & set(kwargs)
    if bad:
        raise ValueError(f"{sorted(bad)} are set to each layer; do not pass them.")
    layers = _default_layers(adata, layers)
    run_np = test in ("non-parametric", "both")
    run_p = test in ("parametric", "both")
    verbose = kwargs.get("verbose", False)

    acc: dict = {"np": {}, "p": {}}
    for d, layer in enumerate(layers):
        if verbose:
            print(f"Posterior draw {d + 1}/{len(layers)} (layer '{layer}')...")
        compute_cell_communication(
            adata,
            layer_key_p_test=layer,
            layer_key_np_test=layer,
            test=test,
            store_permutations=run_np,
            **kwargs,
        )
        res = adata.uns["ccc_results"]
        for level in ("gp", "m"):
            if run_np:
                r = res["np"][level]
                a = acc["np"].setdefault(level, {"cs": [], "pval": [], "a": {}, "b": {}})
                cs = np.asarray(r["cs"], dtype=np.float64)
                a["cs"].append(cs)
                a["pval"].append(np.asarray(r["pval"]))
                for side in ("a", "b"):
                    perm = np.asarray(r[f"perm_cs_{side}"], dtype=np.float64)
                    s_ = a[side]
                    s_.setdefault("est", []).append(cs - perm.mean(-1))
                    s_.setdefault("var", []).append(
                        perm.var(-1, ddof=1) if perm.shape[-1] > 1 else np.zeros_like(cs)
                    )
                    s_["perm_sum"] = s_.get("perm_sum", 0.0) + perm
            if run_p:
                r = res["p"][level]
                a = acc["p"].setdefault(level, {"cs": [], "Z": []})
                a["cs"].append(np.asarray(r["cs"], dtype=np.float64))
                a["Z"].append(np.asarray(r["Z"], dtype=np.float64))

    n_draws = len(layers)
    combined: dict = {}
    if run_np:
        combined["np"] = {}
        for level, a in acc["np"].items():
            cs_mean = np.mean(a["cs"], axis=0)
            z_side, p_rubin_side, p_mean_side = [], [], []
            for side in ("a", "b"):
                s_ = a[side]
                z = rubin_z(np.stack(s_["est"]), np.stack(s_["var"]))
                z_side.append(z)
                p_rubin_side.append(norm.sf(z))
                perm_mean = s_["perm_sum"] / n_draws
                m = perm_mean.shape[-1]
                p_mean_side.append(((perm_mean > cs_mean[..., None]).sum(-1) + 1) / (m + 1))
            p_rubin = np.maximum(*p_rubin_side)
            z_rubin = np.minimum(*z_side)
            p_mean = np.maximum(*p_mean_side)
            pvals = np.stack(a["pval"])
            chosen = p_rubin if combine == "rubin" else p_mean
            combined["np"][level] = {
                "cs": cs_mean,
                "pval": chosen,
                "FDR": multipletests(chosen, method="fdr_bh")[1] if len(chosen) else chosen,
                "pval_rubin": p_rubin,
                "z_rubin": z_rubin,
                "pval_mean_statistic": p_mean,
                "pval_draws": pvals,
                "frac_draws_sig": (pvals < sig_threshold).mean(0),
            }
    if run_p:
        combined["p"] = {}
        for level, a in acc["p"].items():
            zs = np.stack(a["Z"])
            z = rubin_z(zs, np.ones_like(zs))
            p = norm.sf(z)
            combined["p"][level] = {
                "cs": np.mean(a["cs"], axis=0),
                "Z": z,
                "Z_pval": p,
                "Z_FDR": multipletests(p, method="fdr_bh")[1] if len(p) else p,
            }

    table_layer = _table_layer(adata, layers)
    adata.uns["ccc_results"] = combined
    adata.uns["layer_key_p_test"] = table_layer
    adata.uns["layer_key_np_test"] = table_layer
    adata.uns["ccc_posterior"] = {"layers": list(layers), "combine": combine, "test": test}
    get_cell_communication_results(
        adata,
        adata.uns["genes"],
        table_layer,
        table_layer,
        kwargs.get("model"),
        adata.uns["D"],
        test,
        resolve_device(kwargs.get("device", torch.device("cpu"))),
        gene_pairs=kwargs.get("subset_gene_pairs"),
    )
    if run_np:
        res = adata.uns["ccc_results"]
        for level in ("gp", "m"):
            v, df = combined["np"][level], res[f"cell_com_df_{level}"]
            df["pval_np_rubin"] = v["pval_rubin"]
            df["Z_np_rubin"] = v["z_rubin"]
            df["pval_np_mean_statistic"] = v["pval_mean_statistic"]
            df["frac_draws_sig"] = v["frac_draws_sig"]
    if verbose:
        print(
            f"Finished the posterior cell type-agnostic communication analysis ({n_draws} draws) "
            f"in {time.time() - start:.3f} seconds"
        )

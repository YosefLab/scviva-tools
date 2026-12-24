"""Cell-type-aware CCC: row alignment of the metabolite sums, unused cell types and t = u variance.

Regression tests:
- the metabolite sums masked row k of the (ct pairs x gene pairs) scores with the k-th key of
  ``gene_pairs_per_ct_pair``, not with ``cell_type_pairs[k]``, so a metabolite summed another
  cell-type pair's gene pairs whenever the two orders differed (and on CPU the masking also
  overwrote the stored gene-pair scores);
- a cell-type pair left with no gene pair by ``subset_gene_pairs`` raised a ``KeyError``;
- with ``sample_key`` and a cell type outside every cell-type pair, the per-sample standardisation
  indexed all cells while the counts held only the analysed ones;
- with ``fix_ct=None``, the gene-pair variance in a cell-type pair (t, t) left out the reversed
  edges, sum_ij w_ij w_ji * corr_t(a, b)^2 (twice the variance for a homomeric pair).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import scviva.tools.harreman as harreman

sys.path.insert(0, str(Path(__file__).parent))
from test_ct_unequal_gene_pairs import CT_PAIRS, GENE_PAIRS, _adata

KEY = ["Cell Type 1", "Cell Type 2"]


def _run(adata, **kwargs):
    params = {
        "layer_key_p_test": "counts",
        "layer_key_np_test": "counts",
        "model": "normal",
        "cell_type_key": "lab",
        "center_counts_for_np_test": False,
        "M": 20,
        "seed": 0,
        "test": "both",
        "device": torch.device("cpu"),
    }
    params.update(kwargs)
    harreman.tl.compute_ct_cell_communication(adata, **params)
    res = adata.uns["ct_ccc_results"]
    return res["cell_com_df_gp"], res["cell_com_df_m"]


def _gene_pair_sums(gp, gene_pairs_per_metabolite, column):
    """Per (cell-type pair, metabolite), the sum of ``column`` over its tested gene pairs."""
    gp = gp.copy()
    gp["pair"] = list(zip(gp["Gene 1"], gp["Gene 2"], strict=True))
    sums = {}
    for metabolite, entry in gene_pairs_per_metabolite.items():
        members = set(entry["gene_pair"])
        rows = gp[gp["pair"].isin(members)]
        for ct_pair, value in rows.groupby(KEY)[column].sum().items():
            sums[(*ct_pair, metabolite)] = value
    return sums


@pytest.mark.parametrize("fix_ct", ["all", None])
def test_metabolite_sums_follow_cell_type_pairs_order(fix_ct):
    """(A, B) tests only L1-R1, the dict lists the pairs in another order than cell_type_pairs and
    (A, A) is dropped from cell_type_pairs: each metabolite is still the sum of its own tested gene
    pairs, and the stored gene-pair scores are not masked."""
    per_ct_pair = {ct: list(GENE_PAIRS) for ct in reversed(CT_PAIRS)}
    per_ct_pair[("A", "B")] = [GENE_PAIRS[0]]
    adata = _adata(per_ct_pair)
    adata.uns["fix_ct"] = fix_ct
    adata.uns["cell_type_pairs"] = CT_PAIRS[1:]
    gp, m = _run(adata)

    for col_gp, col_m in [("C_p", "C_p"), ("C_np", "C_np")]:
        expected = _gene_pair_sums(gp, adata.uns["gene_pairs_per_metabolite"], col_gp)
        observed = {
            (r["Cell Type 1"], r["Cell Type 2"], r["metabolite"]): r[col_m]
            for _, r in m.iterrows()
        }
        assert observed.keys() == expected.keys()
        for key, value in expected.items():
            np.testing.assert_allclose(observed[key], value, rtol=1e-10, err_msg=str(key))

    # the stored (ct pairs x gene pairs) scores keep the untested entries of (A, B) (row 0)
    res = adata.uns["ct_ccc_results"]
    assert np.abs(res["p"]["gp"]["cs"][0, 1:]).min() > 0
    assert np.abs(res["np"]["gp"]["cs"][0, 1:]).min() > 0


def test_subset_gene_pairs_emptying_a_cell_type_pair():
    per_ct_pair = {ct: list(GENE_PAIRS) for ct in CT_PAIRS}
    per_ct_pair[("A", "B")] = [GENE_PAIRS[1]]  # L2-R2 only, left out by the subset below
    adata = _adata(per_ct_pair)
    gp, m = _run(adata, subset_gene_pairs=[GENE_PAIRS[0], GENE_PAIRS[2]])

    ct_pairs_gp = set(zip(gp["Cell Type 1"], gp["Cell Type 2"], strict=True))
    assert ("A", "B") not in ct_pairs_gp
    assert len(gp) == 2 * (len(CT_PAIRS) - 1)
    assert ("A", "B") not in set(zip(m["Cell Type 1"], m["Cell Type 2"], strict=True))
    assert gp[["C_norm_p", "C_norm_np", "Z_FDR", "FDR_np"]].notna().all().all()
    np.testing.assert_array_equal(adata.uns["ct_ccc_results"]["p"]["gp"]["cs_norm"][1], np.nan)


@pytest.mark.parametrize("sample_key", [None, "sample"])
def test_unused_cell_type_does_not_change_results(sample_key):
    """Cells of a type outside every cell-type pair are left out: with the full library size
    (umi_counts_obs_key), the danb model and centred counts, the results equal those computed
    without these cells, also with per-sample standardisation."""
    rng = np.random.default_rng(1)
    adata = _adata({ct: list(GENE_PAIRS) for ct in CT_PAIRS})
    labels = np.asarray(adata.obs["lab"].astype(str))
    labels[rng.random(len(labels)) < 0.2] = "C"
    adata.obs["lab"] = pd.Categorical(labels)
    adata.obs["tc"] = rng.poisson(80, adata.n_obs).astype(float)
    adata.obs["sample"] = pd.Categorical(rng.choice(["s1", "s2"], adata.n_obs))
    if sample_key is not None:
        adata.uns["sample_key"] = sample_key
    without = adata[adata.obs["lab"] != "C"].copy()
    without.obs["lab"] = without.obs["lab"].cat.remove_unused_categories()

    tables = []
    for x in (adata, without):
        gp, _ = _run(
            x, model="danb", center_counts_for_np_test=True, umi_counts_obs_key="tc", M=10
        )
        tables.append(gp.set_index(KEY + ["Gene 1", "Gene 2"]).sort_index())
    for col in ["C_p", "Z", "C_norm_p", "C_np", "pval_np", "C_norm_np"]:
        np.testing.assert_allclose(
            tables[0][col].to_numpy(), tables[1][col].to_numpy(), rtol=1e-8, err_msg=col
        )


def test_homomeric_pair_variance_within_one_cell_type():
    """fix_ct=None, (L1, L1) and a co-expressed (L1, L2) in (A, A): the parametric variance matches
    the permutation variance (it was about half of it for (L1, L1) without the reversed edges), and
    the single-pair metabolite has the same Z as its gene pair."""
    rng = np.random.default_rng(3)
    gene_pairs = [("L1", "L1"), ("L1", "R1"), ("L1", "L2")]
    adata = _adata({})
    adata.layers["counts"][:, 2] = adata.layers["counts"][:, 0] + rng.poisson(0.5, adata.n_obs)
    adata.X = adata.layers["counts"].copy()
    adata.uns.update(
        {
            "fix_ct": None,
            "gene_pairs": gene_pairs,
            "cell_type_pairs": [("A", "A")],
            "gene_pairs_per_ct_pair": {("A", "A"): gene_pairs},
            "gene_pairs_per_metabolite": {
                f"m{i}": {"gene_pair": [g], "gene_type": [("LIG", "REC")]}
                for i, g in enumerate(gene_pairs)
            },
        }
    )
    _run(adata, center_counts_for_np_test=True, M=1500)
    res = adata.uns["ct_ccc_results"]
    cs, z, eg = res["p"]["gp"]["cs"][0], res["p"]["gp"]["Z"][0], res["p"]["gp"]["EG"][0]
    perm = res["np"]["gp"]["perm_cs"][0]
    ratio = ((cs - eg) / z) ** 2 / perm.var(axis=1, ddof=1)
    assert np.all((ratio > 0.85) & (ratio < 1.2)), ratio
    # the null mean (not 0: the standardised values are not mean 0 within the type)
    np.testing.assert_allclose(eg, perm.mean(axis=1), atol=0.15 * np.sqrt(perm.var(axis=1)).max())
    np.testing.assert_allclose(res["p"]["m"]["Z"][0], z, rtol=1e-10)


def test_interacting_cell_scores_centred_np_independent_of_test():
    """The centred non-parametric interacting cell scores are standardised within cell types, as
    the parametric ones: they do not depend on whether the parametric test also runs."""
    adata = _adata({ct: list(GENE_PAIRS) for ct in CT_PAIRS})
    _run(adata)
    harreman.tl.select_significant_interactions(
        adata, ct_aware=True, test="parametric", use_FDR=False, threshold=1.01
    )
    scores = {}
    for test in ("both", "non-parametric"):
        harreman.tl.compute_ct_interacting_cell_scores(
            adata,
            center_counts_for_np_test=True,
            test=test,
            restrict_significance="both",
            device=torch.device("cpu"),
        )
        scores[test] = adata.uns["ct_interacting_cell_results"]["np"]["gp"]["cs"]
    np.testing.assert_allclose(scores["both"], scores["non-parametric"], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"check_analytic_null": True, "center_counts_for_np_test": False},
        {
            "check_analytic_null": True,
            "center_counts_for_np_test": True,
            "layer_key_np_test": None,
        },
        {"umi_counts_obs_key": "missing"},
    ],
)
def test_invalid_options_raise_before_adata_is_modified(kwargs):
    """check_analytic_null needs the permutation scores on the parametric standardized values;
    a missing umi_counts_obs_key raises. Both before anything is written to adata.uns."""
    adata = _adata({ct: list(GENE_PAIRS) for ct in CT_PAIRS})
    uns_before = set(adata.uns)
    with pytest.raises((ValueError, KeyError)):
        _run(adata, **kwargs)
    assert set(adata.uns) == uns_before


def test_denoised_layer_with_umi_counts_warns():
    adata = _adata({ct: list(GENE_PAIRS) for ct in CT_PAIRS})
    adata.layers["harreman_denoised"] = adata.layers["counts"] / adata.layers["counts"].sum(1)[
        :, None
    ].clip(1)
    adata.obs["tc"] = adata.layers["counts"].sum(1)
    with pytest.warns(UserWarning, match="harreman_denoised"):
        _run(
            adata,
            layer_key_p_test="harreman_denoised",
            umi_counts_obs_key="tc",
            test="parametric",
        )


def test_interacting_cell_scores_centering_defaults_to_ccc_call():
    """center_counts_for_np_test=None uses the value stored by compute_ct_cell_communication; the
    library-size warning is raised for the interacting cell scores too."""
    adata = _adata({ct: list(GENE_PAIRS) for ct in CT_PAIRS})
    _run(adata, center_counts_for_np_test=True)
    harreman.tl.select_significant_interactions(
        adata, ct_aware=True, test="parametric", use_FDR=False, threshold=1.01
    )
    scores = {}
    for center in (None, True):
        with pytest.warns(UserWarning, match="compute_ct_interacting_cell_scores"):
            harreman.tl.compute_ct_interacting_cell_scores(
                adata,
                center_counts_for_np_test=center,
                test="non-parametric",
                device=torch.device("cpu"),
            )
        scores[center] = adata.uns["ct_interacting_cell_results"]["np"]["gp"]["cs"]
    np.testing.assert_array_equal(scores[None], scores[True])

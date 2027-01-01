"""Integration tests: naming scviva-tools clusters and niches with LAMBDA.

LAMBDA (https://github.com/YosefLab/scLAMBDA) is a separate package that scviva-tools does not
import. These tests cover the handoff documented in
``docs/user_guide/use_cases/lambda_annotation.md``: the output of a model is written to an
``.h5ad`` file, annotated there, and the labels are read back. They need the ``lambda`` dependency
group (Python 3.12) and are skipped without it.

No test but the ``private`` one calls an LLM: the decisions a model would take are scripted, while
the measurements they cite come from LAMBDA's own statistics on the data.
"""

import json
import os
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scvi.data import synthetic_iid
from scvi.model import CondSCVI
from sklearn.cluster import KMeans

from scviva.model import SCVIVA, DestVI, ResolVI

pytest.importorskip("sclambda", reason="needs the `lambda` dependency group (Python 3.12)")

# One marker program per synthetic label, so that the measurements carry a signal.
MARKERS = {
    "label_0": ["CD3D", "CD3E", "TRAC", "IL7R"],
    "label_1": ["MS4A1", "CD79A", "CD19", "BANK1"],
    "label_2": ["EPCAM", "KRT8", "KRT18", "CDH1"],
}
NAMES = {"label_0": "T cells", "label_1": "B cells", "label_2": "Epithelial cells"}
N_CLUSTERS = 3


def _make_adata(n_batches: int = 2):
    """Cells of three types with known markers, each type filling its own third of the section."""
    adata = synthetic_iid(batch_size=100, n_genes=100, n_batches=n_batches, n_labels=len(MARKERS))
    adata.obs_names = [f"cell_{i}" for i in range(adata.n_obs)]
    markers = [gene for genes in MARKERS.values() for gene in genes]
    adata.var_names = markers + [f"GENE{i}" for i in range(adata.n_vars - len(markers))]

    rng = np.random.default_rng(0)
    counts = rng.poisson(1, adata.shape).astype(np.float32)
    spatial = rng.random((adata.n_obs, 2)) * 1000
    for i, (label, genes) in enumerate(MARKERS.items()):
        cells = np.flatnonzero(adata.obs["labels"] == label)
        counts[np.ix_(cells, adata.var_names.get_indexer(genes))] += 15
        spatial[cells, 0] += 1000 * i
    adata.X = counts
    adata.layers["counts"] = counts.copy()
    adata.obsm["spatial"] = spatial
    adata.obsm["X_scVI"] = rng.normal(size=(adata.n_obs, 10)).astype(np.float32)
    return adata


def _cluster(embedding) -> pd.Categorical:
    labels = KMeans(N_CLUSTERS, n_init=3, random_state=0).fit_predict(np.asarray(embedding))
    return pd.Categorical([f"cluster_{i}" for i in labels])


@pytest.fixture
def lambdakit(tmp_path, monkeypatch):
    """Run ``lambdakit`` commands on one run directory, with the dataset cache in ``tmp_path``."""
    from sclambda.cli.main import main

    monkeypatch.setenv("LAMBDA_CACHE_DIR", str(tmp_path / "cache"))
    run = tmp_path / "run"

    def call(*args):
        assert main([*map(str, args), "--run", str(run)]) == 0, f"lambdakit {args} failed"

    call.run = run
    return call


def _dossier(lambdakit, cluster: str) -> dict:
    return json.loads((lambdakit.run / "dossiers" / f"{cluster}.json").read_text())


def _decide(lambdakit, cluster: str, label: str, support: dict, **extra):
    """Record and commit the decision that the critic would take."""
    decision = {
        "label": label,
        "status": "best_effort",
        "reason": "Scripted decision.",
        "support": [support],
        "counterevidence": [],
        "alternatives": ["Another identity"],
        "uncertainty": "Synthetic data.",
        "next_question": "",
        **extra,
    }
    lambdakit("dossier", "decision", "--cluster", cluster, "--json", json.dumps(decision))
    lambdakit("dossier", "commit", "--cluster", cluster)


def _export(lambdakit, adata, path) -> pd.DataFrame:
    """Export the labels and check that they join back to ``adata`` by cell name."""
    lambdakit("export", "--csv", path)
    labels = pd.read_csv(path, index_col=0)
    labels.index = labels.index.astype(str)
    assert labels.index.is_unique
    assert set(labels.index) == set(adata.obs_names)
    return labels.loc[adata.obs_names]


def _annotate_niches(lambdakit, adata, tmp_path, *init_args) -> pd.DataFrame:
    """Name every niche after its most abundant cell type, from LAMBDA's composition table."""
    path = tmp_path / "niches.h5ad"
    adata.write_h5ad(path)
    lambdakit("init", path, "--organism", "human", "--tissue", "synthetic", *init_args)
    for cluster in map(str, range(adata.obs["niche"].nunique())):
        lambdakit("spatial", "composition", "--niche", cluster)
        lambdakit("spatial", "de", "--niche", cluster)
        measurements = _dossier(lambdakit, cluster)["measurements"]
        assert "expression" in {m["kind"] for m in measurements}
        composition = next(m for m in measurements if m["kind"] == "composition")
        top = max(composition["rows"], key=lambda row: row["proportion"])["cell_type"]
        _decide(
            lambdakit,
            cluster,
            f"{NAMES[top]} niche",
            {"measurement_id": composition["id"], "items": [top]},
            pending_checks=[],
        )
    return _export(lambdakit, adata, tmp_path / "niches.csv")


def _expected_niche_names(adata, cell_type_key: str) -> pd.Series:
    """The most abundant cell type of each cell's niche, computed without LAMBDA."""
    counts = pd.crosstab(adata.obs["niche"], adata.obs[cell_type_key])
    assert (counts.eq(counts.max(axis=1), axis=0).sum(axis=1) == 1).all(), "tied cell types"
    names = counts.idxmax(axis=1).map(lambda label: f"{NAMES[label]} niche")
    return adata.obs["niche"].astype(str).map(names)


def test_scviva_niches(lambdakit, tmp_path):
    """Niches from the neighborhood composition that scVIVA computes, on two sections."""
    adata = _make_adata()
    keys = {
        "sample_key": "batch",
        "labels_key": "labels",
        "cell_coordinates_key": "spatial",
        "expression_embedding_key": "X_scVI",
    }
    SCVIVA.preprocessing_anndata(adata, k_nn=5, **keys)
    SCVIVA.setup_anndata(adata, layer="counts", batch_key="batch", **keys)
    model = SCVIVA(adata, prior_mixture=False)
    model.train(max_epochs=1)
    adata.obsm["X_scVIVA"] = model.get_latent_representation()
    adata.obs["niche"] = _cluster(adata.obsm["niche_composition"])

    labels = _annotate_niches(
        lambdakit,
        adata,
        tmp_path,
        *("--obs-column", "niche", "--cell-type-col", "labels"),
        *("--spatial-key", "spatial", "--slice-key", "batch", "--embedding-key", "X_scVIVA"),
    )

    # LAMBDA hides the original cluster names from the LLM and restores them on export.
    assert (labels["original_cluster"] == adata.obs["niche"].astype(str)).all()
    assert (labels["cell_type_L1"] == _expected_niche_names(adata, "labels")).all()
    # The three types occupy separate thirds of the section, so the niches recover all of them.
    assert set(labels["cell_type_L1"]) == {f"{name} niche" for name in NAMES.values()}

    lambdakit("spatial", "image", "--niche", "0", "--slide", "batch_0", "--mode", "whole")
    assert list((lambdakit.run / "images").glob("*.png"))


def test_destvi_niches(lambdakit, tmp_path):
    """Spot niches from the DestVI proportions, with the dominant type of a spot as cell type."""
    sc_adata, st_adata = _make_adata(), _make_adata(n_batches=1)
    CondSCVI.setup_anndata(sc_adata, layer="counts", labels_key="labels")
    sc_model = CondSCVI(sc_adata, weight_obs=False)
    sc_model.train(max_epochs=1)
    DestVI.setup_anndata(st_adata, layer="counts")
    st_model = DestVI.from_rna_model(st_adata, sc_model)
    st_model.train(max_epochs=1)

    proportions = st_model.get_proportions()
    st_adata.obs["dominant_cell_type"] = pd.Categorical(proportions.idxmax(axis=1))
    st_adata.obs["niche"] = _cluster(proportions)

    labels = _annotate_niches(
        lambdakit,
        st_adata,
        tmp_path,
        *("--obs-column", "niche", "--cell-type-col", "dominant_cell_type"),
        *("--spatial-key", "spatial"),
    )
    assert (labels["original_cluster"] == st_adata.obs["niche"].astype(str)).all()
    assert (labels["cell_type_L1"] == _expected_niche_names(st_adata, "dominant_cell_type")).all()


@pytest.fixture(scope="module")
def resolvi_adata():
    """Cells with the resolVI latent space, clustered by the cell type resolVI predicts."""
    adata = _make_adata()
    ResolVI.setup_anndata(
        adata,
        layer="counts",
        labels_key="labels",
        prepare_data_kwargs={"spatial_rep": "spatial"},
    )
    model = ResolVI(adata, semisupervised=True)
    model.train(max_epochs=20)
    adata.obsm["X_resolVI"] = model.get_latent_representation(adata)
    predicted = np.asarray(model.predict(adata, num_samples=3, soft=False)).astype(str)
    assert (predicted == adata.obs["labels"].astype(str)).mean() > 0.9
    adata.obs["resolvi_predicted"] = pd.Categorical(predicted)
    return adata


def _cell_type_of(genes) -> str:
    """The cell type whose marker program is ``genes``."""
    return next(NAMES[label] for label, markers in MARKERS.items() if set(markers) == set(genes))


def test_resolvi_cell_types(resolvi_adata, lambdakit, tmp_path):
    """Cell types of the resolVI predictions, from marker genes."""
    path = tmp_path / "cells.h5ad"
    resolvi_adata.write_h5ad(path)
    lambdakit(
        *("init", path, "--organism", "human", "--tissue", "synthetic"),
        *("--obs-column", "resolvi_predicted", "--embedding-key", "X_resolVI"),
    )
    for cluster in map(str, range(len(MARKERS))):
        lambdakit("dossier", "init", "--cluster", cluster)
        lambdakit("de", "rank", "--cluster", cluster, "--n", 4, "--record")
        table = _dossier(lambdakit, cluster)["measurements"][-1]
        top = sorted(table["rows"], key=lambda row: -row["lfc"])[:4]
        genes = [row["gene"] for row in top]
        support = {"measurement_id": table["id"], "genes": genes}
        _decide(lambdakit, cluster, _cell_type_of(genes), support)

    labels = _export(lambdakit, resolvi_adata, tmp_path / "cells.csv")
    predicted = resolvi_adata.obs["resolvi_predicted"].astype(str)
    assert (labels["original_cluster"] == predicted).all()
    assert (labels["cell_type_L1"] == predicted.map(NAMES)).all()


def _annotate_with_python_api(lam) -> pd.Series:
    """Annotate the resolVI clusters through ``sclambda.main.Lambda``; one label per cell."""
    lam.annotate(
        obs_columns="resolvi_predicted",
        organism="human",
        tissue="lymph node",
        use_dossier=True,
        max_workers=1,
    )
    overlay = lam.get_overlay()
    return overlay["L1"].astype(str).map(lam.get_annotations())


def test_python_api_with_scripted_llm(resolvi_adata, tmp_path, monkeypatch):
    """The LangGraph pipeline on resolVI output, with the provider replaced by a script."""
    pytest.importorskip("langchain_anthropic")
    from sclambda.main import Lambda

    monkeypatch.setenv("LAMBDA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    path = tmp_path / "cells.h5ad"
    resolvi_adata.write_h5ad(path)
    lam = Lambda(path, provider="anthropic", embedding_key="X_resolVI", n_top_genes=4)

    def query(prompt, power="medium", **kwargs):
        if power == "strong":  # the critic: cite the marker program in the recorded table
            table_id = re.search(r"^Measurement (m_\w+);", prompt, flags=re.MULTILINE)[1]
            genes = re.findall(r"^\| (\w+) \| [\d.]+ \|", prompt, flags=re.MULTILINE)
            reply = {
                "label": _cell_type_of(genes),
                "status": "resolved",
                "reason": "Scripted decision.",
                "support": [{"measurement_id": table_id, "genes": genes}],
                "counterevidence": [],
                "alternatives": [],
                "uncertainty": "",
                "next_question": "",
            }
        else:  # the actor: no further measurement
            reply = {"reasoning": "", "hypotheses": [], "action": {"tool": "finalize"}}
        return SimpleNamespace(
            content=json.dumps(reply), failed_after_retries=False, stop_reason="end_turn"
        )

    monkeypatch.setattr(lam.llm_client, "query", query)
    labels = _annotate_with_python_api(lam)
    expected = resolvi_adata.obs["resolvi_predicted"].astype(str).map(NAMES)
    assert (labels.loc[resolvi_adata.obs_names] == expected).all()


@pytest.mark.private
@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="needs ANTHROPIC_API_KEY")
def test_python_api_with_live_llm(resolvi_adata, tmp_path, monkeypatch):
    """The same pipeline with real calls to the Anthropic API (three clusters)."""
    pytest.importorskip("langchain_anthropic")
    from sclambda.main import Lambda

    monkeypatch.setenv("LAMBDA_CACHE_DIR", str(tmp_path / "cache"))
    path = tmp_path / "cells.h5ad"
    resolvi_adata.write_h5ad(path)
    lam = Lambda(path, provider="anthropic", embedding_key="X_resolVI", n_top_genes=10)
    labels = _annotate_with_python_api(lam).loc[resolvi_adata.obs_names]

    # The wording is the model's; the lineage must match.
    lineage = {"label_0": r"\bT\b", "label_1": r"\bB\b", "label_2": "(?i)epitheli"}
    for label, pattern in lineage.items():
        named = labels[resolvi_adata.obs["resolvi_predicted"] == label]
        assert named.str.contains(pattern).all(), named.unique()

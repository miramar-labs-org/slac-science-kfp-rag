"""Shared test fixture: builds pipeline.py from the notebook in a temp copy of
the project and imports it with fake MLflow, Qdrant and embedder modules.
No cluster, network, GPU or MLflow server needed.
"""

import importlib
import pathlib
import shutil
import subprocess
import sys
import types
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("kfp")

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROJECT = "slac-science-kfp-rag"


# ---------------------------------------------------------------- fakes

class _Run:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_mlflow():
    m = types.ModuleType("mlflow")
    m.logged = {}
    m.set_tracking_uri = lambda *a: None
    m.set_experiment = lambda *a: None
    m.start_run = lambda **k: _Run()

    def log_metric(key, value):
        assert isinstance(value, (int, float)), f"non-numeric metric logged: {key}={value!r}"
        m.logged[key] = value

    m.log_metric = log_metric
    return m


class FakeQdrant:
    """Returns the chunk doc_ids listed in `results` for each question, in order."""

    results: dict = {}

    def __init__(self, **_kw):
        pass

    def query_points(self, query, limit, **_kw):
        question = query[0]
        doc_ids = self.results.get(question, [])[:limit]
        return NS(points=[NS(payload={"doc_id": d}) for d in doc_ids])


class FakeEmbedder:
    def __init__(self, *a, **k):
        pass

    def encode(self, question):
        # Pass the question straight through so FakeQdrant can look it up.
        return NS(tolist=lambda: [question])


# ---------------------------------------------------------------- fixture

@pytest.fixture(scope="session")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rag")
    proj = tmp / "proj"
    shutil.copytree(ROOT, proj, ignore=shutil.ignore_patterns("tests", "__pycache__", "pipeline.py", ".venv"))
    data_root = tmp / "hf"
    nb_path = proj / "notebook.ipynb"
    # Keep the components' fixed /root/.cache paths inside the temp dir.
    nb_path.write_text(nb_path.read_text().replace("/root/.cache/huggingface", str(data_root)))
    subprocess.run([sys.executable, "scripts/build_pipeline.py"], cwd=proj, check=True)

    st = types.ModuleType("sentence_transformers")
    st.SentenceTransformer = FakeEmbedder
    qc = types.ModuleType("qdrant_client")
    qc.QdrantClient = FakeQdrant
    mlflow = _fake_mlflow()
    names = ("mlflow", "sentence_transformers", "qdrant_client", "pipeline")
    saved = {k: sys.modules.get(k) for k in names}
    sys.modules.update({"mlflow": mlflow, "sentence_transformers": st, "qdrant_client": qc})
    sys.modules.pop("pipeline", None)
    sys.path.insert(0, str(proj))
    try:
        pipeline = importlib.import_module("pipeline")
    finally:
        sys.path.remove(str(proj))
        sys.modules.pop("pipeline", None)

    yield NS(p=pipeline, tmp=tmp, data_root=data_root, mlflow=mlflow, project=PROJECT)

    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v

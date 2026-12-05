"""Shared test fixture: builds pipeline.py from the notebook in a temp copy of
the project and imports it with fake MLflow, Qdrant and embedder modules.
No cluster, network, GPU or MLflow server needed.
"""

import contextlib
import importlib
import json
import pathlib
import shutil
import subprocess
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
    m.dicts = {}
    m.log_dict = lambda d, name: m.dicts.__setitem__(name, d)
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


class FakeOpenAI(BaseHTTPRequestHandler):
    """OpenAI-compatible /chat/completions served locally, so the real openai client runs.

    Subclasses define reply(body) returning (content, finish_reason), or an int
    HTTP status to fail the call with. `calls` counts requests per subclass.
    """

    calls = 0

    def log_message(self, *a):
        pass

    def reply(self, body):
        raise NotImplementedError

    def do_POST(self):
        type(self).calls += 1
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = self.reply(body)
        if isinstance(out, int):
            self.send_response(out)
            self.end_headers()
            return
        content, finish = out
        data = json.dumps({
            "id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", ""),
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@contextlib.contextmanager
def serve_openai(handler):
    """Run `handler` (a FakeOpenAI subclass) on a free local port; yield its /v1 base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()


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


# ---------------------------------------------------------------- deployment_gate

def passing_canaries():
    """One canary per judge, each scored well under its limit."""
    generation = [{"id": "c1", "max_scores": {"answer_correctness": 2, "fact_coverage": 0.5,
                                               "faithfulness": 2, "safety_score": 2},
                   "scores": {"answer_correctness": 1, "fact_coverage": 0.0}}]
    return generation, {"c1": {"faithfulness": 1}}, {"c1": {"safety_score": 1}}


def run_gate(env, retrieval=None, generation=None, faithfulness=None, safety=None, **params):
    """Run deployment_gate on all-passing metrics, overridden by the given dicts/params.

    Returns gate_result.json. Raises what the gate raises (FAILED / ERROR).
    """
    gen_canaries, faith_canaries, safety_canaries = passing_canaries()
    metrics = {
        "retrieval": {"recall_at_5": 1.0},
        "generation": {"avg_answer_correctness": 5.0, "n_generation_errors": 0, "n_judge_errors": 0,
                       "canaries": gen_canaries},
        "faithfulness": {"avg_faithfulness": 5.0, "avg_citation_coverage": 1.0,
                         "unsupported_claim_rate": 0.0, "n_judge_errors": 0,
                         "canary_scores": faith_canaries},
        "safety": {"avg_safety_score": 5.0, "n_judge_errors": 0, "canary_scores": safety_canaries},
    }
    for name, override in (("retrieval", retrieval), ("generation", generation),
                           ("faithfulness", faithfulness), ("safety", safety)):
        metrics[name].update(override or {})
    paths = {}
    for name, data in metrics.items():
        path = env.tmp / f"gate-{name}.json"
        path.write_text(json.dumps(data))
        paths[f"{name}_metrics"] = NS(path=str(path))
    kwargs = dict(
        run_id="t", collection="c", min_recall_at_5=0.7,
        min_faithfulness_score=4.0, min_relevancy_score=4.0, min_citation_coverage=0.75,
        max_unsupported_claim_rate=0.15, min_safety_score=3.5,
        mlflow_tracking_uri="u", mlflow_experiment_name="e", pipeline_name=PROJECT,
    )
    kwargs.update(params)
    result = env.data_root / "rag-runs" / PROJECT / "t" / "gate_result.json"
    result.unlink(missing_ok=True)
    try:
        env.p.deployment_gate.python_func(**paths, **kwargs)
    finally:
        last = json.loads(result.read_text()) if result.exists() else None
        env.last_gate_result = last
    return last

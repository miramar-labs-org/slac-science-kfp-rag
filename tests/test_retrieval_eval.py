"""Tests for retrieval_eval (ranx, doc level) and the configurable recall gate.

The test copies this project to a temp dir, builds pipeline.py from the
notebook, and runs each component's Python function with fake Qdrant,
embedder and MLflow modules. ranx itself is real. No cluster, network, GPU or
MLflow server needed.

Run:  pip install kfp kfp-kubernetes ranx==0.3.21 pyyaml pytest && python -m pytest -q tests
"""

import importlib
import json
import pathlib
import shutil
import subprocess
import sys
import types
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("kfp")
pytest.importorskip("ranx")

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

@pytest.fixture(scope="module")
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

    yield NS(p=pipeline, tmp=tmp, data_root=data_root, mlflow=mlflow)

    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


def _retrieval(env, name, rows, results, top_k=5):
    """Run retrieval_eval on `rows`, with Qdrant returning `results[question]`."""
    eval_dir = env.data_root / "rag-input" / PROJECT
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "eval_dataset.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    FakeQdrant.results = results
    out = NS(path=str(env.tmp / f"{name}.json"))
    env.p.retrieval_eval.python_func(
        run_id="t", qdrant_url="q", collection="c", embedding_model="m", top_k=top_k,
        eval_sample_size=100, mlflow_tracking_uri="u", mlflow_experiment_name="e",
        retrieval_metrics=out, project_name=PROJECT,
    )
    return json.loads(pathlib.Path(out.path).read_text())


def _row(q, gold):
    return {"question": q, "reference_answer": "", "gold_doc_ids": gold, "required_facts": []}


# ---------------------------------------------------------------- retrieval_eval

def test_chunks_are_collapsed_to_docs_before_ranking(env):
    # Two chunks of d2 come before the gold doc. At chunk level the gold doc is at
    # rank 3 (MRR 1/3); at doc level it is at rank 2 (MRR 1/2).
    m = _retrieval(env, "dedupe", [_row("q1", ["d1"])], {"q1": ["d2", "d2", "d1"]})
    assert m["recall_at_1"] == 0.0
    assert m["recall_at_5"] == 1.0
    assert m["mrr"] == pytest.approx(0.5)
    assert m["ndcg_at_5"] == pytest.approx(1 / 1.5849625007211562)  # 1/log2(3)


def test_recall_counts_every_gold_doc(env):
    # The old code's "recall@5" was success@5 (any gold doc found). With two gold
    # docs and one found, true recall@5 is 0.5 and hit rate is 1.0.
    m = _retrieval(env, "recall", [_row("q1", ["d1", "d9"])], {"q1": ["d1", "d2"]})
    assert m["recall_at_5"] == pytest.approx(0.5)
    assert m["hit_rate"] == 1.0
    assert m["mrr"] == 1.0


def test_known_values_on_a_mixed_set(env):
    rows = [_row("a", ["d1"]), _row("b", ["d2"]), _row("c", ["d3"]), _row("u", [])]
    results = {
        "a": ["d1", "d5"],            # rank 1
        "b": ["d5", "d6", "d2"],      # rank 3
        "c": ["d5", "d6", "d7", "d8", "d9", "d3"],  # rank 6, cut by top_k=5
        "u": ["d1"],                  # unlabeled: not scored
    }
    m = _retrieval(env, "mixed", rows, results)
    assert m["n_eval_rows"] == 4
    assert m["n_labeled"] == 3
    assert m["recall_at_1"] == pytest.approx(1 / 3)
    assert m["recall_at_5"] == pytest.approx(2 / 3)
    assert m["hit_rate"] == pytest.approx(2 / 3)
    assert m["mrr"] == pytest.approx((1 + 1 / 3) / 3)
    assert m["ndcg_at_5"] == pytest.approx((1 + 1 / 2) / 3)  # 1/log2(2), 1/log2(4)


def test_question_with_no_results_scores_zero_not_dropped(env):
    rows = [_row("a", ["d1"]), _row("b", ["d2"])]
    m = _retrieval(env, "empty", rows, {"a": ["d1"], "b": []})
    assert m["recall_at_5"] == pytest.approx(0.5)
    assert m["mrr"] == pytest.approx(0.5)


def test_no_labeled_rows_raises_instead_of_reporting_zero(env):
    with pytest.raises(ValueError, match="gold_doc_ids"):
        _retrieval(env, "unlabeled", [_row("a", [])], {"a": ["d1"]})


def test_no_results_for_any_question_raises(env):
    with pytest.raises(RuntimeError, match="empty"):
        _retrieval(env, "allempty", [_row("a", ["d1"])], {"a": []})


def test_metrics_are_logged_as_numbers(env):
    env.mlflow.logged.clear()
    _retrieval(env, "logged", [_row("a", ["d1"])], {"a": ["d1"]})
    for key in ("recall_at_1", "recall_at_5", "mrr", "hit_rate", "ndcg_at_5", "n_labeled"):
        assert key in env.mlflow.logged


# ---------------------------------------------------------------- deployment_gate

def _gate(env, recall_at_5, min_recall_at_5):
    paths = {}
    for name, data in {
        "retrieval": {"recall_at_5": recall_at_5},
        "generation": {"avg_answer_correctness": 5.0, "n_generation_errors": 0, "n_judge_errors": 0},
        "faithfulness": {"avg_faithfulness": 5.0, "avg_citation_coverage": 1.0,
                         "unsupported_claim_rate": 0.0, "n_judge_errors": 0},
        "safety": {"avg_safety_score": 5.0, "n_judge_errors": 0},
    }.items():
        p = env.tmp / f"gate-{name}.json"
        p.write_text(json.dumps(data))
        paths[name] = NS(path=str(p))
    env.p.deployment_gate.python_func(
        retrieval_metrics=paths["retrieval"], generation_metrics=paths["generation"],
        faithfulness_metrics=paths["faithfulness"], safety_metrics=paths["safety"],
        run_id="t", collection="c", min_recall_at_5=min_recall_at_5,
        min_faithfulness_score=4.0, min_relevancy_score=4.0, min_citation_coverage=0.75,
        max_unsupported_claim_rate=0.15, min_safety_score=3.5,
        mlflow_tracking_uri="u", mlflow_experiment_name="e", pipeline_name=PROJECT,
    )
    return json.loads((env.data_root / "rag-runs" / PROJECT / "t" / "gate_result.json").read_text())


def test_gate_uses_configured_recall_threshold(env):
    assert _gate(env, recall_at_5=0.6, min_recall_at_5=0.5)["gate"] == "PASS"
    with pytest.raises(RuntimeError, match="FAILED"):
        _gate(env, recall_at_5=0.6, min_recall_at_5=0.7)


def test_recall_threshold_default_comes_from_config(env):
    import yaml

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    assert cfg["eval"]["min_recall_at_5"] == 0.70
    from kfp import compiler

    out = env.tmp / "p.yaml"
    compiler.Compiler().compile(env.p.pipeline, str(out))
    spec = next(yaml.safe_load_all(out.read_text()))  # doc 2 is the k8s platform spec
    params = spec["root"]["inputDefinitions"]["parameters"]
    assert params["min_recall_at_5"]["defaultValue"] == 0.70

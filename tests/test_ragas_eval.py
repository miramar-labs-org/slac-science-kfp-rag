"""Tests for ragas_eval (shadow RAGAS metrics) and its score_or_error rule:
a failed judgement is a judge error on the row, never a score, NaN or default.

The judge is a local fake OpenAI server, so the real openai -> instructor ->
RAGAS path runs. Cases that a real reply can't easily produce (a happy-path
score, an out-of-range value) patch the RAGAS metric class instead.

Run:  pip install kfp kfp-kubernetes ragas==0.4.4 instructor==1.18.0 pyyaml pytest
      python -m pytest -q tests
"""

import json
import math
import pathlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("ragas")

METRICS = ("faithfulness", "factual_correctness", "context_recall", "context_precision")


# ---------------------------------------------------------------- fake judge

class FakeJudge(BaseHTTPRequestHandler):
    """OpenAI-compatible /chat/completions. `mode` picks the failure to serve."""

    mode = "ok"
    calls = 0

    def log_message(self, *a):
        pass

    def do_POST(self):
        type(self).calls += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        mode = type(self).mode
        if mode == "http500":
            self.send_response(500)
            self.end_headers()
            return
        if mode == "slow":
            time.sleep(3)
        content, finish = {
            "length": ('{"statements": ["The beam', "length"),
            "badjson": ("Sure! Here is my verdict: it looks fine.", "stop"),
            "empty": ('{"statements": []}', "stop"),
        }.get(mode, ('{"statements": []}', "stop"))
        body = json.dumps({
            "id": "x", "object": "chat.completion", "created": 0, "model": "phi4",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def judge_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeJudge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


# ---------------------------------------------------------------- helpers

def _row(q="What does LCLS produce?", answer="X-ray laser pulses.", ref="Ultrafast X-ray pulses.",
         contexts=("LCLS is an X-ray free-electron laser.",), generation_error=None):
    return {"question": q, "reference_answer": ref, "answer": answer,
            "cited_docs": [{"doc_id": f"d{i}", "text": t} for i, t in enumerate(contexts)],
            "generation_error": generation_error}


def _ragas(env, judge_url, rows, mode="ok", timeout_s=30, name="r"):
    FakeJudge.mode, FakeJudge.calls = mode, 0
    gen = env.tmp / f"{name}-gen.jsonl"
    gen.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = NS(path=str(env.tmp / f"{name}-ragas.json"))
    env.mlflow.logged.clear()
    env.p.ragas_eval.python_func(
        generation_results=NS(path=str(gen)), run_id="t", judge_model="phi4",
        judge_base_url=judge_url, judge_max_tokens=2048, judge_timeout_s=timeout_s,
        judge_concurrency=2, mlflow_tracking_uri="u", mlflow_experiment_name="e",
        ragas_metrics=out,
    )
    return json.loads(pathlib.Path(out.path).read_text())


def _assert_all_errors(m, n_rows, needle):
    """Every metric on every row is a judge error, and no score was produced."""
    assert m["std_n_judge_errors"] == n_rows * len(METRICS)
    for name in METRICS:
        assert m[f"std_{name}"] is None
        assert m[f"std_{name}_n_scored"] == 0
    for e in m["judge_errors"]:
        assert needle in e["error"], e


@pytest.fixture
def fixed_scores(monkeypatch):
    """Make every RAGAS metric return `value` without calling the judge."""
    from ragas.metrics import collections as c
    from ragas.metrics.result import MetricResult

    def set_value(value):
        async def ascore(self, **_):
            return MetricResult(value=value)
        for cls in (c.Faithfulness, c.FactualCorrectness, c.ContextRecall, c.ContextPrecision):
            monkeypatch.setattr(cls, "ascore", ascore)
    return set_value


# ---------------------------------------------------------------- score_or_error: failure table

def test_truncated_reply_is_a_judge_error(env, judge_url):
    m = _ragas(env, judge_url, [_row()], mode="length")
    _assert_all_errors(m, 1, "IncompleteOutput")


def test_reply_that_never_matches_schema_is_a_judge_error(env, judge_url):
    m = _ragas(env, judge_url, [_row()], mode="badjson")
    _assert_all_errors(m, 1, "InstructorRetryException")


def test_nan_from_ragas_is_a_judge_error_not_a_score(env, judge_url):
    # An empty statement list makes RAGAS return NaN instead of raising.
    m = _ragas(env, judge_url, [_row()], mode="empty")
    assert m["std_n_judge_errors"] >= 1
    assert m["std_faithfulness"] is None
    assert any("nothing to score" in e["error"] for e in m["judge_errors"])
    for k, v in m.items():
        assert not (isinstance(v, float) and math.isnan(v)), k


def test_timeout_is_a_judge_error(env, judge_url):
    m = _ragas(env, judge_url, [_row()], mode="slow", timeout_s=1)
    _assert_all_errors(m, 1, "Timeout")


def test_server_error_is_a_judge_error_without_client_retries(env, judge_url):
    m = _ragas(env, judge_url, [_row()], mode="http500")
    _assert_all_errors(m, 1, "InternalServerError")
    assert FakeJudge.calls == len(METRICS)  # max_retries=0: one call per metric


def test_unreachable_judge_is_a_judge_error(env):
    m = _ragas(env, "http://127.0.0.1:9/v1", [_row()])
    _assert_all_errors(m, 1, "APIConnectionError")


def test_out_of_range_score_is_a_judge_error(env, judge_url, fixed_scores):
    fixed_scores(1.5)
    m = _ragas(env, judge_url, [_row()])
    _assert_all_errors(m, 1, "outside 0-1")


def test_non_numeric_score_is_a_judge_error(env, judge_url, fixed_scores):
    fixed_scores(None)
    m = _ragas(env, judge_url, [_row()])
    _assert_all_errors(m, 1, "not a number")


def test_empty_reference_is_an_error_not_a_call(env, judge_url, fixed_scores):
    fixed_scores(0.9)
    m = _ragas(env, judge_url, [_row(ref="")])
    errs = {e["metric"] for e in m["judge_errors"]}
    assert errs == {"factual_correctness", "context_recall", "context_precision"}
    assert m["std_faithfulness"] == pytest.approx(0.9)


# ---------------------------------------------------------------- aggregation + logging

def test_scores_average_over_scored_rows_and_log_as_std(env, judge_url, fixed_scores):
    fixed_scores(0.8)
    rows = [_row(q="a"), _row(q="b"), _row(q="c", generation_error="boom")]
    m = _ragas(env, judge_url, rows)
    assert m["std_n_rows"] == 2
    assert m["std_n_skipped_generation_errors"] == 1
    assert m["std_n_judge_errors"] == 0
    for name in METRICS:
        assert m[f"std_{name}"] == pytest.approx(0.8)
        assert env.mlflow.logged[f"std_{name}"] == pytest.approx(0.8)
    assert env.mlflow.logged["std_n_judge_errors"] == 0


def test_shadow_metrics_do_not_reach_the_gate(env):
    import inspect

    assert "ragas_metrics" not in inspect.signature(env.p.deployment_gate.python_func).parameters

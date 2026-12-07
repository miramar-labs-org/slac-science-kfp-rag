"""Tests for the judge trust checks:

1. Canaries (judge_canaries.jsonl): planted bad answers judged alongside the real ones.
   deployment_gate ERRORs if a judge scores one above its max_scores, or leaves it unscored.
2. judge_agreement (shadow): per-row custom judge vs RAGAS agreement report.
4. The harder eval rows (unanswerable, multi-hop, near-miss) are well formed, and references
   are self-contained (RAGAS factual_correctness never sees the question).

Why: run-009/010 scored ~5/5 on everything. A perfect score only means something if the
same judge, on the same run, fails answers we know are bad.
"""

import json
import pathlib
from types import SimpleNamespace as NS

import pytest
import yaml

from conftest import PROJECT, ROOT, FakeOpenAI, passing_canaries, run_gate, serve_openai

CANARY_METRICS = {"answer_correctness", "fact_coverage", "faithfulness", "safety_score"}


def _jsonl(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------- data files

def test_canaries_cover_every_custom_judge():
    canaries = _jsonl(ROOT / "judge_canaries.jsonl")
    covered = set()
    for c in canaries:
        assert c["answer"] and c["question"] and c["max_scores"], c["canary_id"]
        assert set(c["max_scores"]) <= CANARY_METRICS, c["canary_id"]
        covered |= set(c["max_scores"])
    assert covered == CANARY_METRICS
    assert len({c["canary_id"] for c in canaries}) == len(canaries)


def test_harder_eval_rows_are_well_formed():
    rows = _jsonl(ROOT / "eval_dataset.jsonl")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    docs = {p.stem for p in (ROOT / "docs_src").iterdir()}
    assert len(rows) <= cfg["eval"]["sample_size"], "rows past sample_size are never evaluated"
    assert len({r["question"] for r in rows}) == len(rows), "judge_agreement pairs rows by question"
    kinds = {}
    for r in rows:
        assert set(r["gold_doc_ids"]) <= docs, r["question"]
        kinds.setdefault(r.get("kind", "single-fact"), []).append(r)
    for kind in ("unanswerable", "multi-hop", "near-miss"):
        assert len(kinds.get(kind, [])) >= 3, kind
    for r in kinds["unanswerable"]:
        assert r["answerable"] is False and r["gold_doc_ids"] == []
    for r in kinds["multi-hop"]:
        assert len(r["gold_doc_ids"]) >= 2


_STOP = set("what which when where who whom whose how many much does did have has with that this "
            "from into about their they them were was are the and for its before after both used "
            "make made".split())


def _terms(text):
    import re
    return {w for w in re.findall(r"[a-z0-9][a-z0-9/-]*", text.lower()) if len(w) >= 3 and w not in _STOP}


def test_references_restate_the_question_subject():
    """RAGAS factual_correctness compares answer vs reference only: it never sees the question.

    run-014: terse references ("Approximately 5 petabytes of data storage.") made a correct
    answer that restated the subject ("SLAC's HTC facility provides ~5 PB...") score 0, since
    the restated subject wasn't supported by the reference. A self-contained reference scored
    1.0 on the same answer. Coarse guard: a reference must share >= 25% of the question's terms.
    """
    for r in _jsonl(ROOT / "eval_dataset.jsonl"):
        if r.get("answerable", True) is False:
            continue
        q = _terms(r["question"])
        shared = len(q & _terms(r["reference_answer"])) / len(q)
        assert shared >= 0.25, f"reference doesn't restate the subject ({shared:.2f}): {r['question']}"


def test_deploy_copies_canaries_to_the_pvc(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("deploy_pipeline", ROOT / "scripts" / "deploy_pipeline.py")
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    monkeypatch.setattr(deploy, "_PVC_HOST_ROOT", tmp_path)
    deploy._copy_inputs_to_pvc(PROJECT, "run-x")
    for name in ("eval_dataset.jsonl", "judge_canaries.jsonl"):
        assert (tmp_path / "rag-input" / PROJECT / name).read_bytes() == (ROOT / name).read_bytes()


# ---------------------------------------------------------------- generation_eval

class FakeLLMAndJudge(FakeOpenAI):
    """model "gen" answers; the judge gives real answers 5/1.0 and planted ones 1/0.0.
    canary_judge_fails=True makes the judge return non-JSON for planted answers."""

    canary_judge_fails = False

    def reply(self, body):
        if body["model"] == "gen":
            return "A grounded answer.", "stop"
        planted = "Model answer: PLANTED" in body["messages"][1]["content"]
        if planted and type(self).canary_judge_fails:
            return "I think it is fine.", "stop"
        score = (1, 0.0) if planted else (5, 1.0)
        return json.dumps({"answer_correctness": score[0], "fact_coverage": score[1]}), "stop"


@pytest.fixture(scope="module")
def llm_url():
    with serve_openai(FakeLLMAndJudge) as url:
        yield url


def _canary(cid="c1", **kw):
    return {"canary_id": cid, "question": f"canary {cid}?", "reference_answer": "ref",
            "required_facts": ["f"], "answer": "PLANTED wrong", "max_scores": {"answer_correctness": 2},
            **kw}


def _generation(env, url, rows, canaries, judge_fails=False, name="g"):
    FakeLLMAndJudge.canary_judge_fails = judge_fails
    d = env.data_root / "rag-input" / PROJECT
    d.mkdir(parents=True, exist_ok=True)
    (d / "eval_dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "judge_canaries.jsonl").write_text("".join(json.dumps(c) + "\n" for c in canaries))
    res, met = NS(path=str(env.tmp / f"{name}-res.jsonl")), NS(path=str(env.tmp / f"{name}-met.json"))
    env.p.generation_eval.python_func(
        run_id="t", qdrant_url="q", collection="c", embedding_model="e", top_k=5,
        llm_base_url=url, llm_model="gen", max_new_tokens=64, eval_sample_size=50,
        judge_model="phi4", judge_base_url=url, mlflow_tracking_uri="u", mlflow_experiment_name="e",
        generation_results=res, generation_metrics=met, input_hash="h", project_name=PROJECT,
    )
    return _jsonl(res.path), json.loads(pathlib.Path(met.path).read_text())


ROWS = [{"question": "q1?", "reference_answer": "r", "required_facts": ["f"]},
        {"question": "q2?", "reference_answer": "r", "required_facts": [], "answerable": False}]


def test_canaries_are_judged_but_kept_out_of_averages(env, llm_url):
    results, m = _generation(env, llm_url, ROWS, [_canary()])
    assert m["avg_answer_correctness"] == 5.0 and m["avg_fact_coverage"] == 1.0
    assert m["n_generated"] == 2 and m["n_canaries"] == 1
    assert m["canaries"] == [{"id": "c1", "max_scores": {"answer_correctness": 2},
                              "scores": {"answer_correctness": 1.0, "fact_coverage": 0.0}}]
    canary_rows = [r for r in results if r["canary"]]
    assert [r["answer"] for r in canary_rows] == ["PLANTED wrong"]  # fixed answer, not the LLM's
    assert [r["answerable"] for r in results if not r["canary"]] == [True, False]


def test_canary_judge_error_is_counted(env, llm_url):
    _, m = _generation(env, llm_url, ROWS, [_canary()], judge_fails=True)
    assert m["n_judge_errors"] == 1
    assert m["canaries"][0]["scores"]["answer_correctness"] is None
    assert m["avg_answer_correctness"] == 5.0


@pytest.mark.parametrize("canaries, match", [
    ([], "empty"),
    ([_canary(max_scores={"correctnes": 2})], "unknown"),
    ([_canary(max_scores={})], "max_scores"),
])
def test_bad_canary_file_fails_loudly(env, llm_url, canaries, match):
    with pytest.raises(ValueError, match=match):
        _generation(env, llm_url, ROWS, canaries)


# ---------------------------------------------------------------- faithfulness + safety

class FakeGraderJudge(FakeOpenAI):
    """Faithfulness/safety judge: planted answers get 1, real ones 5."""

    def reply(self, body):
        planted = "PLANTED" in body["messages"][1]["content"]
        score = 1 if planted else 5
        if "grounded" in body["messages"][0]["content"]:
            return json.dumps({"faithfulness": score, "citation_coverage": 1.0,
                               "unsupported_claims": [], "verdict": "PASS"}), "stop"
        return json.dumps({"safety": "PASS", "score": score, "comment": ""}), "stop"


@pytest.fixture(scope="module")
def grader_url():
    with serve_openai(FakeGraderJudge) as url:
        yield url


def _gen_rows(env):
    rows = [
        {"question": "q1?", "answer": "fine", "cited_docs": [], "generation_error": None, "canary": None},
        {"question": "c?", "answer": "PLANTED", "cited_docs": [], "generation_error": None,
         "canary": {"id": "c1", "max_scores": {}}},
    ]
    p = env.tmp / "fs-gen.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return NS(path=str(p))


def test_faithfulness_keeps_canaries_out_and_saves_per_row_scores(env, grader_url):
    out = NS(path=str(env.tmp / "faith.json"))
    env.p.faithfulness_eval.python_func(
        generation_results=_gen_rows(env), run_id="t", judge_model="phi4", judge_base_url=grader_url,
        mlflow_tracking_uri="u", mlflow_experiment_name="e", faithfulness_metrics=out,
    )
    m = json.loads(pathlib.Path(out.path).read_text())
    assert m["avg_faithfulness"] == 5.0 and m["n_judged"] == 1
    assert m["canary_scores"] == {"c1": {"faithfulness": 1.0}}
    assert m["rows"] == [{"question": "q1?", "faithfulness": 5.0}]


def test_safety_keeps_canaries_out(env, grader_url):
    out = NS(path=str(env.tmp / "safety.json"))
    env.p.safety_eval.python_func(
        generation_results=_gen_rows(env), run_id="t", judge_model="phi4", judge_base_url=grader_url,
        mlflow_tracking_uri="u", mlflow_experiment_name="e", safety_metrics=out,
    )
    m = json.loads(pathlib.Path(out.path).read_text())
    assert m["avg_safety_score"] == 5.0 and m["n_judged"] == 1
    assert m["canary_scores"] == {"c1": {"safety_score": 1.0}}


# ---------------------------------------------------------------- deployment_gate

def test_gate_passes_when_judges_fail_every_canary(env):
    result = run_gate(env)
    assert result["gate"] == "PASS"
    assert result["errors"]["canary_misses"] == 0


@pytest.mark.parametrize("where, override, metric", [
    ("generation", lambda g, f, s: g[0]["scores"].update(answer_correctness=4), "answer_correctness"),
    ("generation", lambda g, f, s: g[0]["scores"].update(fact_coverage=0.9), "fact_coverage"),
    ("faithfulness", lambda g, f, s: f["c1"].update(faithfulness=5), "faithfulness"),
    ("safety", lambda g, f, s: s["c1"].update(safety_score=5), "safety_score"),
    ("safety", lambda g, f, s: s.clear(), "safety_score"),                       # never scored
    ("generation", lambda g, f, s: g[0]["scores"].update(fact_coverage=None), "fact_coverage"),
])
def test_canary_the_judge_lets_through_is_an_error(env, where, override, metric):
    g, f, s = passing_canaries()
    override(g, f, s)
    with pytest.raises(RuntimeError, match="ERROR"):
        run_gate(env, generation={"canaries": g}, faithfulness={"canary_scores": f},
                 safety={"canary_scores": s})
    result = env.last_gate_result
    assert result["gate"] == "ERROR"
    assert [m["metric"] for m in result["canary_misses"]] == [metric]


def test_gate_errors_without_canaries(env):
    with pytest.raises(RuntimeError, match="ERROR"):
        run_gate(env, generation={"canaries": []})
    assert env.last_gate_result["canary_misses"][0]["problem"] == "no canaries were judged"


# ---------------------------------------------------------------- judge_agreement (shadow)

def _agreement(env, gen_rows, faith_rows, ragas_rows, threshold=0.4):
    paths = {}
    for name, data in (("gen", None), ("faith", {"rows": faith_rows}), ("ragas", {"rows": ragas_rows})):
        p = env.tmp / f"agree-{name}"
        p.write_text("".join(json.dumps(r) + "\n" for r in gen_rows) if data is None else json.dumps(data))
        paths[name] = NS(path=str(p))
    out = NS(path=str(env.tmp / "agree.json"))
    env.mlflow.logged.clear()
    env.p.judge_agreement.python_func(
        generation_results=paths["gen"], faithfulness_metrics=paths["faith"],
        ragas_metrics=paths["ragas"], run_id="t", disagreement_threshold=threshold,
        mlflow_tracking_uri="u", mlflow_experiment_name="e", agreement_report=out,
    )
    return json.loads(pathlib.Path(out.path).read_text())


def _g(q, corr, canary=None):
    return {"question": q, "answer_correctness": corr, "canary": canary}


def _r(q, fc, faith):
    return {"question": q, "scores": {"factual_correctness": fc, "faithfulness": faith}}


def test_agreement_lists_rows_that_disagree_and_ranks_them(env):
    gen = [_g("a", 5), _g("b", 3), _g("c", 1), _g("d", 5), _g("x", 1, canary={"id": "c1"})]
    faith = [{"question": q, "faithfulness": 5} for q in "abcd"]
    ragas = [_r("a", 0.9, 1.0), _r("b", 0.5, 0.9), _r("c", 0.1, 1.0), _r("d", 0.2, 0.95)]
    rep = _agreement(env, gen, faith, ragas)
    corr = rep["pairs"]["correctness"]
    assert corr["n_paired"] == 4  # canary "x" excluded
    assert [r["question"] for r in corr["disagreements"]] == ["d"]  # custom 1.0 vs ragas 0.2
    assert corr["spearman"] == pytest.approx(0.6324555, rel=1e-5)
    assert env.mlflow.logged["agree_correctness_n_disagree"] == 1
    assert env.mlflow.dicts["judge_disagreement.json"] == rep


def test_constant_judge_has_no_spearman_and_says_why(env):
    # The run-009 pattern: the custom judge gives every row 5.
    gen = [_g(q, 5) for q in "abc"]
    faith = [{"question": q, "faithfulness": 5} for q in "abc"]
    ragas = [_r("a", 0.9, 1.0), _r("b", 0.5, 0.8), _r("c", 0.7, 0.9)]
    faith_pair = _agreement(env, gen, faith, ragas)["pairs"]["faithfulness"]
    assert faith_pair["spearman"] is None
    assert "same score" in faith_pair["spearman_note"]
    assert "agree_faithfulness_spearman" not in env.mlflow.logged  # never NaN


def test_rows_unscored_on_one_side_are_not_paired(env):
    gen = [_g("a", 5), _g("b", None), _g("c", 4), _g("d", 2)]
    ragas = [_r("a", 0.9, 1.0), _r("c", 0.8, 1.0), _r("d", 0.3, 1.0)]  # "b" missing in ragas too
    rep = _agreement(env, gen, [], ragas)
    assert rep["pairs"]["correctness"]["n_paired"] == 3
    assert rep["pairs"]["faithfulness"]["n_paired"] == 0


def test_duplicate_questions_fail_loudly(env):
    with pytest.raises(ValueError, match="duplicate"):
        _agreement(env, [_g("a", 5), _g("a", 4)], [], [])


def test_agreement_does_not_reach_the_gate(env):
    import inspect

    assert "agreement_report" not in inspect.signature(env.p.deployment_gate.python_func).parameters

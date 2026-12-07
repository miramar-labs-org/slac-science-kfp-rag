"""Regression test: changed input data must not reuse cached KFP step results.

run-015 was submitted twice under the same run name, with eval_dataset.jsonl
edited in between. KFP's cache key covers a step's inputs, not the PVC files it
reads, so ingest/retrieval/generation returned the first attempt's results and
the judges scored answers against the old references.
"""

import importlib.util
import re
import shutil

import pytest
import yaml

from conftest import ROOT


@pytest.fixture
def deploy():
    spec = importlib.util.spec_from_file_location("deploy_pipeline", ROOT / "scripts" / "deploy_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def project(tmp_path):
    for name in ("eval_dataset.jsonl", "judge_canaries.jsonl"):
        shutil.copy(ROOT / name, tmp_path / name)
    shutil.copytree(ROOT / "docs_src", tmp_path / "docs_src")
    return tmp_path


def test_every_step_that_reads_pvc_inputs_takes_the_input_hash(env):
    from kfp import compiler

    out = env.tmp / "p_hash.yaml"
    compiler.Compiler().compile(env.p.pipeline, str(out))
    spec = next(yaml.safe_load_all(out.read_text()))
    executors = spec["deploymentSpec"]["executors"]
    readers = {
        name for name, ex in executors.items()
        if re.search(r"rag-input", " ".join(ex["container"]["command"]))
    }
    assert len(readers) >= 3, readers  # ingest, retrieval, generation
    component_of = {c["executorLabel"]: n for n, c in spec["components"].items() if "executorLabel" in c}
    tasks = {t["componentRef"]["name"]: t for t in spec["root"]["dag"]["tasks"].values()}
    for name in readers:
        params = tasks[component_of[name]]["inputs"]["parameters"]
        assert params.get("input_hash") == {"componentInputParameter": "input_hash"}, name
    # No default: a run submitted without a hash must fail, not share a cache key.
    root_param = spec["root"]["inputDefinitions"]["parameters"]["input_hash"]
    assert "defaultValue" not in root_param and not root_param.get("isOptional")


def test_hash_is_stable_for_unchanged_inputs(deploy, project):
    assert deploy.input_hash(project) == deploy.input_hash(project)


@pytest.mark.parametrize("path", ["eval_dataset.jsonl", "judge_canaries.jsonl", "docs_src/kipac-cosmology.txt"])
def test_hash_changes_when_an_input_changes(deploy, project, path):
    before = deploy.input_hash(project)
    f = project / path
    f.write_text(f.read_text() + " ")
    assert deploy.input_hash(project) != before


def test_hash_changes_when_a_doc_is_added_renamed_or_removed(deploy, project):
    docs = project / "docs_src"
    seen = {deploy.input_hash(project)}
    (docs / "new.txt").write_text("x")
    seen.add(deploy.input_hash(project))
    (docs / "new.txt").rename(docs / "renamed.txt")
    seen.add(deploy.input_hash(project))
    (docs / "kipac-cosmology.txt").unlink()
    seen.add(deploy.input_hash(project))
    assert len(seen) == 4

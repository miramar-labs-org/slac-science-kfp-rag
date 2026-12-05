"""Regression test: a step that uploads an MLflow artifact must install boto3.

run-012: judge_agreement called mlflow.log_dict. Metrics go to the MLflow
server, but artifacts are uploaded by the client straight to the MinIO (S3)
artifact store, which needs boto3. python:3.11-slim doesn't have it, so the
step crashed with ModuleNotFoundError after logging its metrics.
"""

import re

import yaml

ARTIFACT_CALLS = re.compile(r"mlflow\.log_(dict|artifact|artifacts|text|table|figure|image)\(")


def _executors(env):
    from kfp import compiler

    out = env.tmp / "p_artifacts.yaml"
    compiler.Compiler().compile(env.p.pipeline, str(out))
    spec = next(yaml.safe_load_all(out.read_text()))  # doc 2 is the k8s platform spec
    for name, ex in spec["deploymentSpec"]["executors"].items():
        yield name, " ".join(ex["container"]["command"])


def test_steps_that_upload_mlflow_artifacts_install_boto3(env):
    uploaders = {name: cmd for name, cmd in _executors(env) if ARTIFACT_CALLS.search(cmd)}
    assert uploaders, "expected at least one step to upload an MLflow artifact (judge_agreement)"
    for name, cmd in uploaders.items():
        pip = cmd.split("pip install", 1)[1].split("&&", 1)[0] if "pip install" in cmd else ""
        assert "boto3" in pip, f"{name} uploads an MLflow artifact but doesn't install boto3"

"""Regression test: a step that uploads an MLflow artifact must install boto3.

run-012: judge_agreement called mlflow.log_dict. Metrics go to the MLflow
server, but artifacts are uploaded by the client straight to the MinIO (S3)
artifact store, which needs boto3. python:3.11-slim doesn't have it, so the
step crashed with ModuleNotFoundError after logging its metrics.

run-014: with boto3 installed it crashed with NoCredentialsError. The client
also needs the MinIO endpoint and keys from the `mlflow-artifact-env` secret
(same wiring as the kfp-nemo-curator template's uploading step).
"""

import re

import yaml

ARTIFACT_SECRET = "mlflow-artifact-env"
ARTIFACT_ENV = {
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION",
    "AWS_S3_FORCE_PATH_STYLE", "MLFLOW_S3_ENDPOINT_URL", "MLFLOW_S3_IGNORE_TLS",
}
ARTIFACT_CALLS = re.compile(r"mlflow\.log_(dict|artifact|artifacts|text|table|figure|image)\(")


def _compiled(env):
    from kfp import compiler

    out = env.tmp / "p_artifacts.yaml"
    compiler.Compiler().compile(env.p.pipeline, str(out))
    spec, platform = yaml.safe_load_all(out.read_text())  # doc 2 is the k8s platform spec
    return spec, platform["platforms"]["kubernetes"]["deploymentSpec"]["executors"]


def _executors(env):
    spec, _ = _compiled(env)
    for name, ex in spec["deploymentSpec"]["executors"].items():
        yield name, " ".join(ex["container"]["command"])


def _secret_env(k8s_executor, secret):
    for s in k8s_executor.get("secretAsEnv", []):
        name = s.get("secretName") or s.get("secretNameParameter", {}).get("runtimeValue", {}).get("constant")
        if name == secret:
            yield from (kv["envVar"] for kv in s["keyToEnv"])


def test_steps_that_upload_mlflow_artifacts_install_boto3(env):
    uploaders = {name: cmd for name, cmd in _executors(env) if ARTIFACT_CALLS.search(cmd)}
    assert uploaders, "expected at least one step to upload an MLflow artifact (judge_agreement)"
    for name, cmd in uploaders.items():
        pip = cmd.split("pip install", 1)[1].split("&&", 1)[0] if "pip install" in cmd else ""
        assert "boto3" in pip, f"{name} uploads an MLflow artifact but doesn't install boto3"


def test_steps_that_upload_mlflow_artifacts_get_minio_credentials(env):
    _, k8s = _compiled(env)
    uploaders = [name for name, cmd in _executors(env) if ARTIFACT_CALLS.search(cmd)]
    assert uploaders
    for name in uploaders:
        got = set(_secret_env(k8s.get(name, {}), ARTIFACT_SECRET))
        missing = ARTIFACT_ENV - got
        assert not missing, f"{name} uploads an MLflow artifact but lacks {ARTIFACT_SECRET} env: {sorted(missing)}"

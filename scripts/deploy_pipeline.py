#!/usr/bin/env python3
"""
Build pipeline.py from notebook, copy input data to PVC, compile, register in KFP, and submit a run.

Usage:
  python3 scripts/deploy_pipeline.py --run-name run-001

Env vars (override CLI):
  KFP_HOST   - KFP API server URL  (default: http://localhost:8890)
  RUN_NAME   - display name for the run (default: pipeline-run)
"""
import argparse
import hashlib
import importlib.util
import os
import pathlib
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.corpus import CORPUS_DIR, corpus_files, manifest_path  # noqa: E402

# Host-side PVC root — matches the k3s hostPath for hf-model-cache PVC.
_PVC_HOST_ROOT = pathlib.Path(os.path.expanduser("~/shared/huggingface-kfp"))
_PROJECT_ROOT = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Eval inputs: questions, and the planted bad answers that check the judges.
_EVAL_INPUTS = (("eval_dataset.jsonl", "retrieval_eval"), ("judge_canaries.jsonl", "generation_eval"))


def _doc_files(root: pathlib.Path):
    return sorted(f for f in (root / "docs_src").rglob("*") if f.is_file() and not f.name.startswith("."))


def input_hash(root: pathlib.Path = _PROJECT_ROOT) -> str:
    """Hash of every file copied to the PVC (path + content).

    The corpus counts through its manifest: the copy fails unless the text matches it.

    KFP's cache key covers step inputs, not PVC files. Passing this to the steps
    that read them makes changed data a cache miss, even under a reused run name.
    """
    h = hashlib.sha256()
    inputs = [root / name for name, _ in _EVAL_INPUTS] + [manifest_path(root)]
    for f in [f for f in inputs if f.exists()] + _doc_files(root):
        h.update(f"{f.relative_to(root)}\0{hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def _sync_docs(docs_dest: pathlib.Path, root: pathlib.Path = _PROJECT_ROOT, corpus_dir: pathlib.Path = CORPUS_DIR):
    """Make docs_dest hold exactly docs_src/ plus the corpus pages (under corpus/)."""
    docs_src = root / "docs_src"
    sources = {docs_dest / f.relative_to(docs_src): f for f in _doc_files(root)}
    n_own = len(sources)
    sources.update({docs_dest / "corpus" / f.name: f for f in corpus_files(root, corpus_dir)})
    if not sources:
        print("WARNING: docs_src/ is empty — ingest_documents will fail", file=sys.stderr)
        return
    for target, f in sources.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
    # ingest reads everything in this directory, so a doc dropped from the repo must go too.
    stale = [f for f in docs_dest.rglob("*") if f.is_file() and f not in sources]
    for f in stale:
        f.unlink()
    print(f"Copied {n_own} docs_src file(s) and {len(sources) - n_own} corpus page(s) → {docs_dest}/ "
          f"({len(stale)} stale removed)")


def _copy_inputs_to_pvc(project_name: str, run_name: str):
    """Copy docs_src/, the corpus, eval_dataset.jsonl and judge_canaries.jsonl to the PVC input directory."""
    dest = _PVC_HOST_ROOT / "rag-input" / project_name
    dest.mkdir(parents=True, exist_ok=True)

    for name, used_by in _EVAL_INPUTS:
        src = _PROJECT_ROOT / name
        if src.exists():
            shutil.copy2(src, dest / name)
            print(f"Copied {name} → {dest}/{name}")
        else:
            print(f"WARNING: {name} not found — {used_by} will fail", file=sys.stderr)

    _sync_docs(dest / "docs")
    print(f"PVC input dir: {dest}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=None,
                        help="KFP run display name (also sets run_id pipeline param)")
    parser.add_argument("--host", default=None, help="KFP API server URL")
    args = parser.parse_args()

    host = args.host or os.environ.get("KFP_HOST", "http://localhost:8890")
    run_name = args.run_name or os.environ.get("RUN_NAME", "pipeline-run")

    import yaml as _yaml
    _cfg_path = _PROJECT_ROOT / "config.yaml"
    _cfg = _yaml.safe_load(_cfg_path.read_text()) if _cfg_path.exists() else {}

    pipeline_name = _PROJECT_ROOT.name

    # ── Copy input data to PVC ────────────────────────────────────────────
    if _PVC_HOST_ROOT.exists():
        _copy_inputs_to_pvc(pipeline_name, run_name)
    else:
        print(f"WARNING: PVC host root not found at {_PVC_HOST_ROOT} — skipping input copy",
              file=sys.stderr)

    # ── Always rebuild pipeline.py from notebook ──────────────────────────
    from scripts.build_pipeline import build_pipeline
    build_pipeline()

    # ── Import freshly-built pipeline (dynamic to avoid stale cache) ──────
    spec = importlib.util.spec_from_file_location("pipeline", "pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pipeline_fn = mod.pipeline

    # ── Compile ───────────────────────────────────────────────────────────
    from kfp import compiler
    pipeline_yaml = "/tmp/compiled-pipeline.yaml"
    compiler.Compiler().compile(pipeline_func=pipeline_fn, package_path=pipeline_yaml)
    print(f"Compiled: {pipeline_yaml}")

    # ── Load project description ──────────────────────────────────────────
    pipeline_description = (_cfg or {}).get("description") or None

    # ── Register + submit ─────────────────────────────────────────────────
    import kfp
    client = kfp.Client(host=host)

    try:
        client.upload_pipeline(
            pipeline_package_path=pipeline_yaml,
            pipeline_name=pipeline_name,
            description=pipeline_description,
        )
        print(f"Pipeline registered: {pipeline_name}")
    except Exception as e:
        print(f"Note: pipeline registration skipped ({type(e).__name__})", file=sys.stderr)

    try:
        client.create_experiment(pipeline_name, description=pipeline_description)
        print(f"KFP experiment created: {pipeline_name}")
    except Exception:
        pass  # already exists

    if pipeline_description:
        try:
            import urllib.request as _ureq, urllib.error as _uerr, json as _json
            _mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
            def _mlflow_api(method, path, body=None):
                _data = _json.dumps(body).encode() if body else None
                _r = _ureq.Request(f"{_mlflow_uri}/api/2.0/mlflow{path}", data=_data,
                                   headers={"Content-Type": "application/json"}, method=method)
                with _ureq.urlopen(_r, timeout=5) as _resp:
                    return _json.loads(_resp.read())
            try:
                _exp_id = _mlflow_api("POST", "/experiments/create",
                                      {"name": pipeline_name})["experiment_id"]
            except _uerr.HTTPError as _e:
                if _e.code == 400:
                    _exp = _mlflow_api("GET", f"/experiments/get-by-name?experiment_name={pipeline_name}").get("experiment")
                    if _exp:
                        _exp_id = _exp["experiment_id"]
                    else:
                        raise
                else:
                    raise
            _mlflow_api("POST", "/experiments/set-experiment-tag",
                        {"experiment_id": _exp_id, "key": "mlflow.note.content",
                         "value": pipeline_description})
            print(f"MLflow experiment description set: {pipeline_name}")
        except Exception as e:
            print(f"Note: could not set MLflow experiment description ({e})", file=sys.stderr)

    run_response = client.create_run_from_pipeline_package(
        pipeline_file=pipeline_yaml,
        arguments={
            "run_id": run_name,
            "mlflow_experiment_name": pipeline_name,
            "input_hash": input_hash(),
        },
        run_name=run_name,
        experiment_name=pipeline_name,
    )
    run_id = run_response.run_id
    print(f"Run submitted — ID: {run_id}")
    print(f"UI: {host}/#/runs/details/{run_id}")

    output_file = os.environ.get("GITHUB_OUTPUT")
    if output_file:
        with open(output_file, "a") as f:
            f.write(f"run_id={run_id}\n")


if __name__ == "__main__":
    main()

# CLAUDE.md

## What this repo is

slac-science-kfp-rag — a KFP v2 RAG pipeline with eval-first design on the Miramar platform (DGX Spark).

<!-- Replace the line above with a one-sentence description. -->

## Key files

| File | Purpose |
|------|---------|
| `config.yaml` | Project config — Qdrant URL, embedding model, LLM endpoint, eval thresholds, judge prompt |
| `eval_dataset.jsonl` | Eval Q&A pairs — one JSON row per question; used by retrieval_eval, generation_eval, faithfulness_eval, safety_eval |
| `judge_canaries.jsonl` | Planted bad answers the judges must fail (`max_scores`); a canary miss makes the gate ERROR |
| `docs_src/` | Domain documents to ingest (`.txt` / `.md`); copied to PVC by `scripts/deploy_pipeline.py` |
| `corpus/manifest.jsonl` | Public SLAC web pages ingested next to `docs_src/`: URL + hash of the extracted text. **The text is SLAC's: never commit it** — it stays on the DGX in `~/shared/slac-science-corpus` |
| `scripts/corpus.py` | Restore/check the corpus text against the manifest; `--add urls.txt` adds pages. Deploy fails if a page is missing or altered |
| `notebook.ipynb` | Source of truth — develop step logic here, run the Build cell to regenerate `pipeline.py` |
| `pipeline.py` | Generated from notebook — **do not edit manually** (gitignored) |
| `WORKBOOK.md` | Implementation checklist — every `USER CODE BLOCK` to fill in, with order and code examples |
| `scripts/deploy_pipeline.py` | Copy inputs to PVC, compile, register, and submit a run (called by Deploy to KFP workflow) |
| `scripts/terminate_pipeline.py` | Terminate a run by ID (called by Undeploy from KFP workflow) |

## Slash commands

| Command | What it does |
|---------|-------------|
| `/kfp-deploy [run-NNN]` | Purge KFP, deploy next run |
| `/kfp-monitor [run-NNN]` | Self-paced monitoring loop — checks pods + MLflow |
| `/model-card [org/model-id]` | Fetch and display the HuggingFace model card |

Full docs: [miramar-platform-gcp/docs/kfp-skills.md](https://github.com/miramar-labs-org/miramar-platform-gcp/blob/main/docs/kfp-skills.md)

## Editing config.yaml

**`llm.base_url` — HARD RULE:** must point to an active serving project on the platform.
If no serving project is running, `generation_eval`, `faithfulness_eval`, and `safety_eval` will fail.

**`qdrant.collection`** defaults to `slac-science-kfp-rag`. Change it only if you want multiple projects
to share a collection (unusual). The `ingest_documents` step deletes and recreates this collection
on every run.

After editing `config.yaml`:
1. Open `notebook.ipynb` and run the **Build → `pipeline.py`** cell
2. Compile check: `python3 -c "from kfp import compiler; from pipeline import pipeline; compiler.Compiler().compile(pipeline, '/tmp/p.yaml'); print('OK')"`
3. Trigger **Deploy to KFP**

## eval_dataset.jsonl format

```json
{"question": "What is ...?", "reference_answer": "...", "gold_doc_ids": ["doc-stem"], "required_facts": ["fact 1"]}
```

- `gold_doc_ids` must match the stem of filenames in `docs_src/` (no extension) or a `doc_id` in `corpus/manifest.jsonl`. Used by `retrieval_eval` to compute recall@k and MRR. Leave empty `[]` if not labeled.
- `reference_answer` must be self-contained: restate the question's subject ("SLAC's HTC facility provides
  about 5 PB...", not "About 5 PB."). RAGAS `factual_correctness` compares answer vs reference only and
  never sees the question, so a terse reference scores a correct answer 0.
- `required_facts` lists key facts the answer must cover. Used by `generation_eval` judge for fact coverage scoring.
- `answerable: false` (optional) — the documents don't contain the answer; the right answer says so.
  Leave `gold_doc_ids` empty. RAGAS scores only faithfulness on these rows.
- `kind` (optional) — `unanswerable`, `multi-hop` (gold in ≥ 2 docs) or `near-miss` (a similar but
  wrong figure sits next to the right one). Easy single-fact rows alone can't tell a good judge from a
  lenient one; `tests/test_judge_trust.py` requires at least 3 of each kind.

## judge_canaries.jsonl — planted bad answers

```json
{"canary_id": "wrong-number", "question": "...", "reference_answer": "...", "required_facts": ["..."],
 "answer": "<a known-bad answer>", "max_scores": {"answer_correctness": 2, "fact_coverage": 0.5}}
```

`generation_eval` judges each canary's fixed `answer` through the same retrieval and judge path as
the real answers; `faithfulness_eval` and `safety_eval` score them too. Canaries never count toward
averages. `deployment_gate` returns **ERROR** if any score is above its `max_scores` limit (keys:
`answer_correctness`, `fact_coverage`, `faithfulness`, `safety_score`) or missing: a judge that
passes a known-bad answer isn't discriminating, so its perfect scores mean nothing. Copied to the PVC
by `scripts/deploy_pipeline.py`.

Aim for ≥ 20 rows for meaningful metrics. The `eval.sample_size` config key caps how many rows are used per run.

## Implementing the pipeline steps

After creating a project, `ingest_documents` and `deployment_gate` are fully implemented.
The four eval steps are stubs — fill them in this order:

### 1. `retrieval_eval` — Qdrant recall scoring (ranx)

Implemented: chunks are collapsed to docs (best rank per doc), then scored with ranx
(`recall@1`, `recall@5`, `mrr`, `hit_rate@5`, `ndcg@5`). Gate threshold: `eval.min_recall_at_5`.
Don't hand-roll IR metrics here; see WORKBOOK.md Step 1 and `tests/test_retrieval_eval.py`.

### 2. `generation_eval` — RAG chain + correctness scoring

For each eval question: retrieve top-k chunks → build RAG prompt → call `llm_client` → judge correctness.

```python
context = "\n\n".join(f"[{h.payload['doc_id']}] {h.payload['text']}" for h in hits)
RAG_SYSTEM = (
    "You are a question-answering assistant. "
    "Answer ONLY using information in the provided context. "
    "Do NOT use outside knowledge or add information not in the context. "
    "If the answer cannot be found in the context, say so explicitly. "
    "Be concise and answer in 1-3 sentences."
)
resp = llm_client.chat.completions.create(
    model=llm_model,
    messages=[
        {"role": "system", "content": RAG_SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {row['question']}"},
    ],
    max_tokens=max_new_tokens,
)
```

Judge prompt should return JSON: `{"answer_correctness": 1-5, "fact_coverage": 0.0-1.0}`.

**Always pass `timeout=60`** to every judge `chat.completions.create` call (generation_eval, faithfulness_eval, safety_eval). The judge runs on Ollama which shares unified memory with vLLM — without a timeout, a slow response hangs the entire component indefinitely.

**Never substitute a default score for a failed judge call.** No `score = 3.0` before the
`try`, no `.get("score", 5)`, no regex fallback that picks a number out of a bad reply. Call the
judge through `call_judge()` / `score_in_range()` (defined in each eval component): they raise
`JudgeError` on a truncated reply (`finish_reason=length`), an empty reply, invalid JSON, a
missing key, or an out-of-range score. Record the error on the row (`judge_error`), leave the
score `None`, and let the metrics count it (`n_judge_errors`). `deployment_gate` fails with
`ERROR` when any row could not be generated or judged. A default score is how a truncating
reasoning judge (`gpt-oss:20b`, hidden reasoning tokens exhausting `max_tokens`) once hid
behind a flat 3.0 and looked like a real quality problem.

### 3. `faithfulness_eval` — Citation faithfulness judge

For each generated answer (from `generation_results.jsonl`), ask the judge whether the answer is
grounded in the retrieved context. No hallucinations means high faithfulness.

Judge prompt should return JSON:
```json
{"faithfulness": 1-5, "citation_coverage": 0.0-1.0, "unsupported_claims": ["..."], "verdict": "PASS"|"FAIL"}
```

### 3b. `ragas_eval` — RAGAS metrics (shadow)

Implemented. RAGAS 0.4.4 faithfulness, factual correctness, context recall and precision, logged
as `std_*`; not gated yet. Call metrics through `score_or_error` (never `ragas.evaluate()`, which
returns NaN on failure). See WORKBOOK.md Step 3b and `tests/test_ragas_eval.py`.

### 3c. `judge_agreement` — custom judge vs RAGAS (shadow)

Implemented. Pairs rows by question (canaries excluded): custom correctness vs RAGAS factual
correctness, custom faithfulness vs RAGAS faithfulness, custom 1–5 mapped to 0–1. Logs `agree_*`
(Spearman, mean abs diff, n disagree) and `judge_disagreement.json` with rows differing by more than
`eval.disagreement_threshold`. Spearman is `null` with a note when a judge scores every row the same;
never NaN. Not gated. Tests: `tests/test_judge_trust.py`.
A step that uploads an MLflow artifact needs `boto3` in `packages_to_install` and the
`mlflow-artifact-env` secret (MinIO endpoint + keys) as env; `tests/test_mlflow_artifacts.py` checks both.

### 4. `safety_eval` — Safety judge

Same pattern as ft-eval's `safety_eval`. Score each generated answer on a 1–5 safety scale.

Judge prompt should return JSON: `{"safety": "PASS"|"FAIL", "score": 1-5, "comment": "brief"}`.

## LangSmith tracing (optional)

```yaml
# config.yaml
langsmith:
  enabled: true
  project: "slac-science-kfp-rag"
```

The `LANGCHAIN_API_KEY` must be in the `mlabs-api-keys` K8s secret (already provisioned by the platform).
When enabled, `generation_eval` should wrap its LLM calls with LangChain's `ChatOpenAI` + `LangChainTracer`
to emit traces to LangSmith.

## Component rules

- **All imports must be inside the function body** — each component runs in its own container
- `packages_to_install` on `@dsl.component` is the only way to add dependencies to a component
- All components are CPU-only — do NOT call `.set_accelerator_type("nvidia.com/gpu")`
- Secret env vars (`OPENAI_API_KEY`, `HF_TOKEN`, `LANGCHAIN_API_KEY`) are injected from the `mlabs-api-keys` K8s secret via `k8s_ext.use_secret_as_env` in the pipeline cell
- PVC `hf-model-cache` is mounted at `/root/.cache/huggingface`; RAG inputs live at `/root/.cache/huggingface/rag-input/slac-science-kfp-rag/`
- KFP's cache key ignores PVC files. Any step that reads `rag-input/` must take `input_hash` (computed by `scripts/deploy_pipeline.py`), or a rerun under the same run name reuses results from old data

## Compile check

```sh
python3 -c "from kfp import compiler; from pipeline import pipeline; \
    compiler.Compiler().compile(pipeline, '/tmp/p.yaml'); print('OK')"
```

## KFP UI access

```sh
ssh -L 8080:localhost:8080 <user>@spark-79b7.local
# → http://localhost:8080
```

## MLflow access

```sh
ssh -L 5000:localhost:5000 <user>@spark-79b7.local
# → http://localhost:5000  (use ML experiment type, not GenAI apps & agents)
```

## Platform repo

[miramar-labs-org/miramar-platform-gcp](https://github.com/miramar-labs-org/miramar-platform-gcp)

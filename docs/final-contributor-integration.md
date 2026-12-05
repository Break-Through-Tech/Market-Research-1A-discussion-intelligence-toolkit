# Final contributor integration — December 5, 2026

PR [#35](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/35) was merged as `3752b2396de63115cf95994091c823b4ca748592` at 19:40:45 UTC. The reviewed head `be47d2741e90f0e827813fd2ee7d7a69358e213e` was unchanged; all push/PR Python 3.11–3.13 jobs passed, no unresolved reviews/threads existed, and current repository rules required no approving reviews. The merge used an exact-head guard and a merge commit, preserving history. [Post-merge CI](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/actions/runs/47560977766) passed too.

Franceli's [#36](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/36), head `732bb486b58d5e737b2094cc4f7881da0756b914`, was combined **locally** with that main in a separate worktree/branch, `rohan/final-contributor-integration`. GitHub currently marks #36 ready for review rather than draft; the user's owner-approval restriction still applies. **#36 was not merged on GitHub, and Franceli's branch was not changed.** Her original commit and attribution are preserved in the local integration history. No issue was closed.

## Review and necessary integration changes

All 11 files in #36 were reviewed, including both export/naming scripts, name mapping, adapter, pipeline/renderer, tests and docs. [Its CI](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/actions/runs/47560291974) passed all three Python versions. The local combined baseline passed **314 tests**, no skips, with one known constant-input Spearman warning.

The classifier export reuses the selected target+parent TF-IDF and LogisticRegression configuration: two separately fitted 10,000-feature vectorizers, 50% interpolated class weights, training split only, nine labels. Evaluation transforms the held-out set without fitting. The mapping contains exactly `context_model`, `target_vectorizer`, `parent_vectorizer`. These already work through `load_trusted_bundle` and `ContextClassifierAdapter`; no classifier/adapter rewrite or extra manifest component was needed.

The unified manifest's existing `bundle` can hold both these three fitted objects and Gia's civility objects. A separate, trusted offline assembly step merges the two dictionaries, records their source/export hashes, and changes only the manifest's bundle reference. Analysis does not train or import training scripts. Incomplete target/parent mappings fail clearly and retain extraction.

The only runtime addition is optional `clustering.topic_names: {path, sha256}`. It uses existing artifact containment/checksum checks, reads UTF-8, and passes Franceli's JSON mapping to her existing adapter. Missing/tampered/incomplete names explicitly fail the requested clustering stage while discourse, quality and retrieval continue. An omitted names entry retains numeric topics. The existing preparation script copies/hashes names when supplied beside the fitted K-Means artifact. `MANIFEST.in` includes Franceli's two preparation scripts so their documented source-distribution commands are available; scripts/checkpoints are not added to the runtime wheel.

Names cover all 16 clusters and are unique, but are **contributor drafts**, not validated topic interpretations. Some Python utterances receive off-topic/mixed names. Names are bound to this existing K-Means checksum; a refit needs newly reviewed names. Franceli's pipeline/renderer changes distinguish numeric IDs from names without changing report JSON fields or the exact-quotation contract. Their code is preserved unchanged by the integration patch. Numeric IDs are replaced by names in assignments, so this version does not retain a second numeric-topic field.

## Actual preparation and execution

The cached full Coarse Discourse corpus was rebuilt with the existing loader, `--no-publish`, seed 42, and its tracked preprocessing. Dataset-card JSON exactly matched the tracked card. Counts: **79,010 train / 9,740 dev / 9,555 test** examples; all leakage checks passed. Both unseen discussion IDs were absent from the full source conversation inventory. This is not proof about an encoder's upstream pretraining data.

Franceli's unchanged export command was executed on Python 3.12.15, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 and joblib 1.6.0, with four BLAS/OpenMP threads. The actual held-out result was **accuracy 0.5588697017268446, macro F1 0.4198250124921766**. This differs slightly from her reported 0.5604 / 0.4214. No tuning or implementation change was made to force agreement. Data/card/source identity and fitted feature counts were verified; the exact cause remains unresolved without her training-environment details. Her metric pair is historical contributor evidence, not an exact reproduction in this environment. The exported classifier converged in 207 iterations (limit 1,000).

| Artifact | Observed identity |
|---|---|
| Franceli export script SHA-256 | `622a94d0e166a6f6ddbc9aad0a18ec948b4fc43023489f75e79afa494ed6748e` |
| Coarse Discourse raw utterances SHA-256 | `88f26d3f7e5b530c67cb2bca4efbe144941715b30e00207586b883f2ca93a605` |
| Discourse bundle | 1,610,748 bytes; SHA-256 `b4ece2f46320814ce1996675065123f9404d706593790806bd4eb78e4370b2c2` |
| Combined classifier/civility bundle | 1,634,335 bytes; SHA-256 `4a2fb86c5f9c2eef5af2fa095ea3206599aebefa3de5b3fc703d9e6be984eb97` |
| Topic names SHA-256 | `410ba21ba6672cdd4828bfccccef336faa8e10c366ccfb001fb3a3a77f1aa41c` |
| Actual combined manifest SHA-256 | `e9767c913b4ca5b108b65826b371fdc22982ca73476ec4ce5248a25253257d0c` |
| Unchanged trained K-Means SHA-256 | `33737162a3aa6a5d032a728146296a41f2abea66f8dd94dcd840803b4fe39955` |

The local manifest retains prior civility preparation provenance and provisional choice, classifier source/export/input/prepared-split hashes, fitted dimensions/classes/parameters, package versions, name source/hash and integration source-file fingerprints. The two vectorizers total 20,000 classifier features. The pinned MiniLM encoder and prior actual fitted civility export are reused without retraining or model selection changes. All fitted objects, weights, full sources, reports and temporary logs remain outside the committed diff.

| Previously unseen discussion | Actual discourse / topic coverage | Conversation P(civil) | Notes |
|---|---|---:|---|
| [Python imports, `1f3m4r7`](https://www.reddit.com/r/learnpython/comments/1f3m4r7/about_to_give_up_on_relative_importsorganizing_my/) | 21/21 labels; 21/21 readable assignments | 0.5601930022239685 | 8 answer, 6 elaboration, 2 appreciation, 5 question; topic coherence is weak |
| [PC compatibility, `1f3ocko`](https://www.reddit.com/r/buildapc/comments/1f3ocko/lmk_if_this_processor_works_with_my_motherboard/) | 11/11 labels; 11/11 readable assignments | 0.6328433156013489 | 3 answer, 1 elaboration, 2 appreciation, 5 question; 10 hardware-themed, 1 thanks/links |

Both real CLI runs made all six components available: discourse, civility, clustering, embeddings, retrieval and deterministic extractive synthesis. The Python run supplied a query; the hardware run used centroid ranking. No live LLM was used. Every report label matched direct predictions from the exported classifier and both fitted vectorizers. Original source/parent/text/URL identities and exact quotations passed the audit: **32 evidence records and 10 unique claim-citation checks** across these two reports. Per-comment argument quality remained empty. Reopening the fitted objects and rerunning the Python query produced a byte-identical JSON report; receipt/canonical/manifest/source hashes were checked.

The hardware Markdown contains **one exact repeated quotation** because the existing renderer repeats a key point under its predicted question role. This is documented renderer behavior, not an invented citation; it is retained for human redundancy review. Automated source checks do not establish factual truth, discourse accuracy, topic coherence or human usefulness. The prior six-query plan and evidence proposals remain frozen and all human fields remain blank.

The frozen six-query replay with the actual classifier and names reproduced the prior TF-IDF Recall@1/3/5 of 0.875/0.875/0.875 and semantic 0.5/0.5/0.75 on agent proposals. Both no-answer cases still failed abstention for both backends. All six reports had all components available and passed **96 evidence / 30 claim-citation checks**, with **9 exact repeated main-body quotation blocks** from the existing discourse-role rendering. The old zero-repeat count belongs to the earlier run without a fitted classifier. Human rating fields in all **46 candidate rows and six report rows** were verified blank.

## Final checks

| Check | Actual result |
|---|---|
| Full core-only suite, offline model/provider flags | **321 passed, no skips**, one known constant-input Spearman warning (12.47 s) |
| Scoped Ruff lint and format, including both owner scripts/new tests | Passed; 47 Python files formatted |
| Core default `examples/final_demo.py` | Passed, four output files, no model or API key |
| Core-only request for full trusted manifest | Missing optional dependencies explicitly reported; TF-IDF/extractive report still produced |
| Wheel and source-distribution builds | Passed; source archive includes both owner preparation scripts; wheel excludes fitted/encoder artifacts |
| Installed wheel, isolated Python outside checkout | Both actual discussions had all six components available; JSON byte-identical to source runs; receipt hashes matched |
| Exact documented assembly snippet | Executed against trusted existing civility/classifier exports; both vectorizers, civility and named clusterer loaded |
| Seven added integration regressions | Combined owner bundle/both vectorizers, UTF-8 names and headings; missing/tampered/incomplete/escaping names; missing target/parent vectorizers; numeric-topic compatibility retained |
| `git diff --check` | Passed |

The automated full suite includes the existing installed-package build/import/CLI regression. The additional actual-model wheel check used `uv pip install --offline --no-deps --target <fresh directory> dist/discussion_intelligence_toolkit-0.1.0-py3-none-any.whl`, then the locked environment's Python with `-I`, explicitly importing that installed copy and changing working directory outside the checkout. Both installed reports matched source-run JSON bytes. No training-script import occurred at inference. The temporary verification harness initially referenced the wrong evidence-field name and lacked its source-only script import path; those harness errors were corrected before the successful audits above. They were not product failures or substituted model results.

## Reproduce from the combined source checkout

Use [the existing guide](final-demo.md#prepare-actual-fitted-artifacts-separately) to provision the pinned encoder/corpora and create `$DEMO_ROOT/models/models.json` outside Git. With this integration, that preparation step also copies/hashes `topic_names.json` when available. Use the same locked environment for fitting and inference.

```bash
uv sync --locked --extra embeddings --extra corpora
# If the Coarse Discourse corpus is absent, provision it explicitly first:
uv run --no-sync python -c "from convokit import download; download('reddit-coarse-discourse-corpus')"
uv run --no-sync --offline python -m utils.modeling_data.build --no-publish
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 uv run --no-sync --offline \
  python -m scripts.export_discourse_classifier --output "$DEMO_ROOT/discourse.joblib"

# Assemble only locally produced/trusted files. Joblib/pickle can execute code.
uv run --no-sync --offline python - <<'PY'
import json
import os
import shutil
from pathlib import Path
import joblib
from discussion_intelligence.runtime import ModelManifest, sha256

root = Path(os.environ["DEMO_ROOT"])
folder = root / "models"
manifest_path = folder / "models.json"
record = json.loads(manifest_path.read_text(encoding="utf-8"))
original = folder / record["bundle"]["path"]
assert sha256(original) == record["bundle"]["sha256"]
civility = joblib.load(original)
discourse_path = root / "discourse.joblib"
discourse = joblib.load(discourse_path)
assert set(discourse) == {"context_model", "target_vectorizer", "parent_vectorizer"}
assert not set(civility).intersection(discourse)
combined = folder / "combined.joblib"
assert not combined.exists(), "Keep prior runs; choose a fresh preparation directory"
joblib.dump({**civility, **discourse}, combined, compress=3)
record["bundle"] = {"path": combined.name, "sha256": sha256(combined)}
names = Path("artifacts/topic_clustering/semantic/models/topic_names.json")
shutil.copy2(names, folder / names.name)
record["clustering"]["topic_names"] = {"path": names.name, "sha256": sha256(names)}
prepared = Path("data/processed/coarse_discourse")
record["provenance"]["discourse_preparation"] = {
    "owner": "Franceli Gonzalez",
    "source_commit": "732bb486b58d5e737b2094cc4f7881da0756b914",
    "script_sha256": sha256(Path("scripts/export_discourse_classifier.py")),
    "export_sha256": sha256(discourse_path),
    "input_sha256": json.loads((prepared / "dataset_card.json").read_text(encoding="utf-8"))["source"]["utterances_sha256"],
    "prepared_sha256": {n: sha256(prepared / n) for n in ("train.jsonl", "dev.jsonl", "test.jsonl", "dataset_card.json", "split_manifest.csv")},
    "vectorizer_features": {n: len(discourse[n].vocabulary_) for n in ("target_vectorizer", "parent_vectorizer")},
    "labels": discourse["context_model"].classes_.tolist(),
    "topic_names_status": "contributor drafts; human interpretation pending",
}
ModelManifest.model_validate(record)
output = folder / "combined-models.json"
assert not output.exists()
output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"Manifest SHA-256: {sha256(output)}")
PY

# Use a fresh output directory each time; both formats and receipt are written.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync --offline \
  discussion-intelligence --input "$DEMO_ROOT/unseen.jsonl" \
  --conversation-index 0 --query 'How should the project be launched as a package?' \
  --trusted-models "$DEMO_ROOT/models/combined-models.json" --retrieval semantic \
  --output-dir "$DEMO_ROOT/combined-python"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync --offline \
  discussion-intelligence --input "$DEMO_ROOT/unseen.jsonl" --conversation-index 1 \
  --trusted-models "$DEMO_ROOT/models/combined-models.json" --retrieval semantic \
  --output-dir "$DEMO_ROOT/combined-hardware"
```

Obtain `$DEMO_ROOT/unseen.jsonl` with [the frozen snapshot recipe](unseen-evaluation.md#reproduce); reject source drift rather than changing labels after ranking. The final local validation used that existing snapshot, so no new archive success is claimed here. New manifests include local encoder paths and environment-specific artifact hashes; do not expect their JSON bytes to match this machine's receipt. Keep paths local, retain the prior civility provenance, verify hashes and use only trusted exports.

For core validation, use `uv sync --locked`, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --offline pytest -q -ra`, scoped `ruff check`/`ruff format --check` over `src/discussion_intelligence tests/integration examples scripts tests/test_discourse_export_and_topic_names.py`, `uv build`, and `uv run --offline python examples/final_demo.py`. Restore optional embeddings before actual model inference. Installed-wheel validation must load the wheel outside the checkout, not inherit source `PYTHONPATH`.

## Windows and remaining decisions

Franceli reported eight Windows failures without `PYTHONUTF8=1` and an LF reference file; she reported 208 passing with that workaround. Those counts are her earlier environment snapshot, not the current combined suite or an independently executed Windows result. This session ran on macOS; no Windows test success is claimed. Locale-default test-file reads and byte-bound source fingerprints need consistent encoding/newlines. Use PowerShell `$env:PYTHONUTF8='1'`, preserve UTF-8/LF fixture bytes (for a new clone, `git -c core.autocrlf=false clone <repository-url>`), and rerun the suite. Do not change frozen source hashes just to accept CRLF drift. A Windows CI run remains outstanding.

Gia has not replied to the final model-choice request; MiniLM stays provisional. No new live Gemini evidence from Aisha was published at this check. Independent human labels/usefulness/redundancy remain blank. The classifier's small metric discrepancy and draft topic coherence need owner review, not extra training/tuning in this integration task.

Recommended sequence: #35 is already merged; obtain Franceli's approval and review #36, then merge it preserving her history. Review the separate integration patch against that resulting main, refresh hashes/CI if her head changes, and merge only under subsequent authorization. Retain Gia's provisional status and Aisha's live-validation follow-up. No outstanding issue or redundant PR is closed here.

# Unified final demonstration

The unified workflow was merged in #35 at `3752b2396de63115cf95994091c823b4ca748592`, after ingestion #34. The subsequent [#36 contributor integration](final-contributor-integration.md) is isolated on `rohan/final-contributor-integration` and remains subject to Franceli's approval. Existing owner models, adapters, report rendering and synthesis implementations are reused.

## Civility model decision for Gia

MiniLM is the provisional CPU demonstration candidate, not a final team default. Its official-split ROC-AUC 0.64725447 was reproduced with Gia's unchanged code; that historical export was 23,117 bytes. The new preparation script produces the separately named 23,122-byte candidate recorded in [validation](unified-demo-validation.md). It shares the existing clustering encoder (384 dimensions). Gia's published MPNet result is 0.66358682, with 768 dimensions; that result was not independently rerun here. Their reported confidence intervals overlap, which does not prove equivalence.

Gia should confirm whether to use MiniLM for the student-compute demonstration and retain MPNet as the alternative, or provision MPNet for civility. Both choices remain explicit configuration. Neither predicts per-comment argument strength. The owner-approved encoder revision, preprocessing, split and export checksums belong in the model manifest. No checkpoint or fitted bundle is committed.

The [concrete model-choice request](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/22#issuecomment-7443204392) was sent to Gia. No confirmation had arrived at validation time; nothing here claims owner approval.

## One public workflow

`discussion-intelligence` remains the installed entry point. `examples/final_demo.py` calls that same entry point, defaults to the reference source and creates a fresh output directory. It does not automatically load models, download weights, fit anything or construct an LLM client.

```bash
uv sync --locked
uv run --offline python examples/final_demo.py

# Equivalent installed CLI; choose a new output directory.
uv run --offline discussion-intelligence \
  --input data/coarse-discourse-reference-sample.jsonl \
  --query 'RAID data drives' --output-dir /path/to/new/offline-run

# Previously unseen local data; JSON, JSONL, canonical and reference formats.
uv run --offline discussion-intelligence --input /path/to/thread-export.jsonl \
  --input-format reddit --conversation-index 0 --output-dir /path/to/new/local-run

# Explicit archive-network opt-in. Omit --query for centroid-ranked excerpts.
uv run --offline discussion-intelligence --reddit 'https://redd.it/1f3ocko' \
  --output-dir /path/to/new/url-run
```

Each `--output-dir` contains `report.json`, `report.md`, `conversation.json` and `run.json`. The receipt records canonical-file SHA-256, query, top-k, supplied model provenance/checksums, toolkit source hashes, runtime Python/package versions, provider/model override and actual component states. Existing output directories are rejected. `--output`/`--format` retain their original single-report behavior; directory output always writes both formats. `uv --offline` controls dependency resolution; `--reddit` and `--llm` explicitly authorize their respective network calls.

## Prepare actual fitted artifacts separately

Install optional dependencies once. Choose an output root outside Git. The following POSIX-shell example uses Python's portable temporary-directory implementation; all source/model locations are discovered or supplied, not tied to the original developer's machine.

```bash
uv sync --locked --extra corpora --extra embeddings
export DEMO_ROOT="$(uv run --no-sync --offline python -c 'import tempfile; print(tempfile.mkdtemp(prefix="toolkit-final-"))')"

# Explicit public data/model provisioning step; requires network on first use.
# Use a trusted local CA bundle if this environment needs one. Never disable TLS.
uv run --no-sync python - <<'PY'
import json
import os
from pathlib import Path
from convokit import download
from huggingface_hub import snapshot_download

root = Path(os.environ["DEMO_ROOT"])
corpora = root / "corpora"
corpora.mkdir()
corpus = download("conversations-gone-awry-cmv-corpus", data_dir=str(corpora), verbose=False)
encoder = snapshot_download(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    allow_patterns=[
        "config.json", "config_sentence_transformers.json", "modules.json",
        "sentence_bert_config.json", "1_Pooling/config.json", "model.safetensors",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "vocab.txt", "README.md",
    ],
)
(root / "locations.json").write_text(json.dumps({"corpus": corpus, "encoder": encoder}))
PY
export CORPUS_DIR="$(uv run --no-sync --offline python -c 'import json,os; print(json.load(open(os.path.join(os.environ["DEMO_ROOT"],"locations.json")))["corpus"])')"
export ENCODER_DIR="$(uv run --no-sync --offline python -c 'import json,os; print(json.load(open(os.path.join(os.environ["DEMO_ROOT"],"locations.json")))["encoder"])')"

# Actual fitting belongs here, never inside analyze() or the demonstration.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync --offline \
  python examples/prepare_final_models.py \
  --corpus-dir "$CORPUS_DIR" --encoder-dir "$ENCODER_DIR" \
  --encoder-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --model-choice minilm --output-dir "$DEMO_ROOT/models"
```

If ConvoKit encounters local CA discovery failure, its documented workaround can use the installed trust bundle: `export SSL_CERT_FILE="$(uv run --no-sync --offline python -m certifi)"`. This does not bypass certificate validation. The default corpus URL is supplied by ConvoKit; the fitting script itself performs no network IO.

The preparation script reuses Gia's official-split loader, leakage checks, `SentenceTransformerEmbedder` and `EmbeddingScorer`. It fits only the official train context with C=0.0003, excludes terminal outcomes through her loader, and exports conversation-level civility. It copies Franceli's existing trusted K-Means artifact/metadata without retraining or modifying it. Reference/held-out test labels never enter inference. No model comparison is retuned on the unseen evaluation.

`models.json` contains fitted artifact SHA-256, every local encoder file's SHA-256, supplied upstream encoder revision, package versions, corpus hashes, preprocessing/source hashes, source commit and explicit provisional choice. Encoder revision is operator-supplied provenance; file hashes are checked at load time. The fitted bundle retains stable model identity rather than an absolute path. The local manifest locates the encoder; after moving it, update only its path while retaining/rechecking file hashes. Do not commit local manifests containing personal filesystem paths or raw data.

Preparation examples run from a source checkout. The installed wheel contains runtime/owner modules, not fitted artifacts or repository example scripts. For a source distribution without the tracked K-Means file, supply a trusted repository/release model directory via `--clustering-dir`; otherwise the manifest records that no clustering artifact was supplied.

MPNet remains available via `--model-choice mpnet` with a separately provisioned, pinned `sentence-transformers/all-mpnet-base-v2` encoder. Supply `--clustering-encoder-dir` and `--clustering-encoder-revision` for MiniLM when civility uses MPNet. Without that matching clustering encoder, the report explicitly marks clustering unavailable. No unverified MPNet revision or final team default is invented here.

## Run the complete optional model path

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync --offline \
  python examples/final_demo.py --input /path/to/thread-export.jsonl \
  --query 'How should the project be launched as a package?' \
  --trusted-models "$DEMO_ROOT/models/models.json" --retrieval semantic \
  --output-dir "$DEMO_ROOT/trained-run"
```

The same options work on the installed CLI and with `--reddit URL_OR_ID`. Manifest entries opt into civility and clustering; `--retrieval semantic` explicitly uses Gia's embedder. `--retrieval tfidf` forces the original retrieval path. Without an explicit retrieval option, legacy supplied bundle embedder behavior is preserved, otherwise TF-IDF is used. A civility-only legacy bundle does not automatically enable semantic retrieval. Optional `clustering.topic_names` supplies a checksummed JSON mapping to Franceli's readable-topic adapter; omitting it preserves numeric IDs. See [the separate #36 integration record](final-contributor-integration.md) for approval status, actual classifier execution and draft-name limitations.

Only pass **trusted** manifests/artifacts. Pickle/joblib can execute code; a correct checksum is an identity check, not proof of a trustworthy author. Manifests are bounded to 1 MiB. Artifact paths must remain inside the model directory. Hashes and versions are checked before deserialization; encoder inventory/configuration/safetensors are verified before use. Manifest mode discards any embedded retrieval encoder in favor of the verified local encoder. No model is downloaded implicitly by the manifest path. Required local encoder files must already exist. Legacy `--trusted-bundle` remains compatible and retains its original trust/dependency behavior.

Missing optional files/dependencies and invalid artifact identities appear as unavailable/failed components, with extractive/TF-IDF fallback. Malformed manifest schemas and invalid user arguments fail clearly. Missing credentials/SDK initialization errors yield a visible synthesis failure and extraction; SDK exception messages are not persisted. The default no-model workflow always remains usable offline.

## Optional synthesis and future contributor handoffs

```bash
uv sync --locked --extra embeddings --extra llm
# Configure the provider credentials outside source/artifacts, then explicitly opt in.
uv run --no-sync discussion-intelligence --input /path/to/export.jsonl \
  --trusted-models /path/to/models/models.json --retrieval semantic \
  --llm gemini --output-dir /path/to/new/llm-run
```

`--llm openai` also reuses Aisha's existing factory; `--llm-model` optionally overrides the factory's model name. Default synthesis is extractive. Only mocked provider integration was tested here; Aisha owns live Gemini validation. Accepted output still follows the existing exact-quotation contract, not free-form abstraction. No credentials are stored in the run receipt or artifact manifest.

Franceli supplies existing bundle keys `context_model`, `target_vectorizer`, `parent_vectorizer`; the existing alternative `discourse_model` remains supported. Her fitted objects can share the trusted bundle with Gia's civility objects; [the integration recipe](final-contributor-integration.md#reproduce-from-the-combined-source-checkout) preserves both implementations and provenance. A named-topic `topic_clusterer` implementing the existing `assign()` protocol can also be supplied in the bundle with the `clustering` entry omitted. Owner source/modules, versions and trusted artifact hashes must accompany exports. No new classifier, model rewrite or invented topic name is introduced here.

See [unseen evaluation design/results](unseen-evaluation.md), [human evaluation worksheet](human-evaluation-worksheet.md), [#34 review](pr34-merge-review.md), [validation](unified-demo-validation.md), and [final readiness matrix](final-delivery-readiness.md).

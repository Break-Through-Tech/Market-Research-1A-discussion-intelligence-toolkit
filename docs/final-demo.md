# Unified final demonstration

The [offline demo](../examples/final_demo.py) uses the same CLI as local Reddit exports and optional model runs. [PR #34](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/34) added Reddit ingestion and [PR #35](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/35) brought these paths together on `main`.

## Run the offline demo

`discussion-intelligence` remains the installed entry point. `examples/final_demo.py` calls that same entry point, defaults to the reference source and creates a fresh output directory. It does not automatically load models, download weights, fit anything or construct an LLM client.

```bash
uv sync --locked
uv run --offline python examples/final_demo.py

# Reproduce the README example with the installed CLI. Use a new output directory.
uv run --offline discussion-intelligence \
  --input data/coarse-discourse-reference-sample.jsonl \
  --query 'higher base clock Sapphire' --top-k 1 --output-dir clock-speed
```

Compare `clock-speed/report.md` and `clock-speed/report.json` with the [committed reports](../examples/clock-speed/).

## Analyze a different thread

Replace the example paths with your own. The first command reads a local export. The second contacts Arctic Shift even with `uv` in offline mode.

```bash
uv run --offline discussion-intelligence --input /path/to/thread-export.jsonl \
  --input-format reddit --conversation-index 0 --output-dir /path/to/new/local-run

# Explicit archive-network opt-in. Omit --query for centroid-ranked excerpts.
uv run --offline discussion-intelligence --reddit 'https://redd.it/1f3ocko' \
  --output-dir /path/to/new/url-run
```

Each `--output-dir` contains `report.json`, `report.md`, `conversation.json` and `run.json`. The receipt records canonical-file SHA-256, query, top-k, supplied model provenance/checksums, toolkit source hashes, runtime Python/package versions, provider/model override and actual component states. Existing output directories are rejected. `--output`/`--format` retain their original single-report behavior; directory output always writes both formats. `uv --offline` controls dependency resolution; `--reddit` and `--llm` explicitly authorize their respective network calls.

Before sharing local runs, check for source text, usernames and provenance details. Archived threads may be incomplete.

## Prepare actual fitted artifacts separately

The optional CPU demonstration uses **MiniLM** for semantic search and clustering. It can share the same encoder with Gia's provisional civility model. [The scorer comparison](quality-scoring.md) recommends MPNet for civility when resources allow. Neither is an approved default. The repository contains Franceli's fitted K-Means model, but no encoder weights, fitted civility bundle or fitted discourse classifier.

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

MPNet remains available via `--model-choice mpnet` with a separately provisioned, pinned `sentence-transformers/all-mpnet-base-v2` encoder. Supply `--clustering-encoder-dir` and `--clustering-encoder-revision` for MiniLM when civility uses MPNet. Without that matching clustering encoder, the report explicitly marks clustering unavailable. The example above pins only the MiniLM revision.

## Run the complete optional model path

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync --offline \
  python examples/final_demo.py --input /path/to/thread-export.jsonl \
  --query 'How should the project be launched as a package?' \
  --trusted-models "$DEMO_ROOT/models/models.json" --retrieval semantic \
  --output-dir "$DEMO_ROOT/trained-run"
```

The same options work on the installed CLI and with `--reddit URL_OR_ID`. Manifest entries enable civility and clustering. Use `--retrieval semantic` for Gia's embedder or `--retrieval tfidf` for lexical search. Without an explicit choice, the CLI uses a supplied legacy bundle embedder if present and otherwise defaults to TF-IDF.

The integrated clusterer returns numeric IDs. [PR #36](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/36) proposes readable topics and a discourse classifier export. Neither is part of this workflow.

Only pass **trusted** manifests/artifacts. Pickle/joblib can execute code; a correct checksum is an identity check, not proof of a trustworthy author. Manifests are bounded to 1 MiB. Artifact paths must remain inside the model directory. Hashes and versions are checked before deserialization; encoder inventory/configuration/safetensors are verified before use. Manifest mode discards any embedded retrieval encoder in favor of the verified local encoder. No model is downloaded implicitly by the manifest path. Required local encoder files must already exist. Legacy `--trusted-bundle` remains compatible and retains its original trust/dependency behavior.

Missing optional files/dependencies and invalid artifact identities appear as unavailable/failed components, with extractive/TF-IDF fallback. Malformed manifest schemas and invalid user arguments fail clearly. Missing credentials/SDK initialization errors yield a visible synthesis failure and extraction; SDK exception messages are not persisted. The default no-model workflow always remains usable offline.

## Optional synthesis

```bash
uv sync --locked --extra embeddings --extra llm
# Configure the provider credentials outside source/artifacts, then explicitly opt in.
uv run --no-sync discussion-intelligence --input /path/to/export.jsonl \
  --trusted-models /path/to/models/models.json --retrieval semantic \
  --llm gemini --output-dir /path/to/new/llm-run
```

`--llm openai` selects the other [quotation provider](llm_synthesis.md). `--llm-model` overrides the selected provider's default model. Only enable a provider for data you can share with that service. The default workflow sends nothing to an LLM.

## Reproduce the engineering checks

Run these commands from the repository root. The [CI workflow](../.github/workflows/tests.yml) also runs the installed CLI and the default demo above. Setup and packaging may need network access.

```bash
uv sync --locked
uv run --offline ruff check src/discussion_intelligence tests/integration examples
uv run --offline ruff format --check src/discussion_intelligence tests/integration examples
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --offline pytest -q
uv run --offline python examples/end_to_end_demo.py
uv run --offline python examples/evaluate_retrieval.py
uv build
```

The [reference evaluation](retrieval-evaluation.md) runs on the repository sample. The [two-thread pilot](unseen-evaluation.md) uses separately provisioned data and models. The [validation record](unified-demo-validation.md) and [readiness matrix](final-delivery-readiness.md) document the December 5 review before #35 merged.

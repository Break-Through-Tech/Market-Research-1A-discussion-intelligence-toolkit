# Inference contracts

The Python API validates a copy of each [canonical conversation](../artifacts/schema.py). From the repository root after [setup](../README.md#quickstart), run the same query as the offline demo.

```python
from discussion_intelligence import analyze, load_conversations

conversation = load_conversations("data/coarse-discourse-reference-sample.jsonl")[0]
report = analyze(conversation, query="higher base clock Sapphire", top_k=1)
print(report.to_markdown())
```

Optional models are supplied by the caller. The pipeline does not train them.

## Data passed to models

Each `InferenceUtterance` is an immutable record with `id`, cleaned `text`, `parent_id`, usable `parent_text`, `speaker_id`, and nullable `created_at`. Deleted/empty source content is excluded. Annotation metadata and gold discourse labels are absent. Inputs use parent-before-child source traversal; epoch sentinels become `None`. IDs always identify the original canonical utterance.

| Argument | Contract | Validation/failure behavior |
|---|---|---|
| `classifier` | `predict(utterances) -> Mapping[canonical_id, discourse_label]` | Only input IDs and the documented Coarse Discourse labels; partial mapping allowed |
| `quality_scorer` | `score(utterances) -> ConversationQuality` | Finite `[0,1]` civility probability, scope `conversation`, nonempty actual context IDs |
| `clusterer` | `assign(utterances) -> Mapping[canonical_id, str_cluster_id]` | Partial mapping allowed; unknown IDs/blank/non-string labels rejected |
| `embedder` | `embed(texts) -> numpy.ndarray` of shape `(N,D)` | Finite values, stable nonzero dimension; vectors need not be normalized |
| `synthesis_provider` | `synthesize(retrieved_evidence, query) -> SynthesisDraft` | Nonempty exact quotations from every attached citation; only retrieved IDs accepted |

Invalid input/arguments raise. Optional components catch ordinary exceptions, expose `failed` status and exception type, and retain the working pipeline. Exception messages are not copied into reports. Partial predictions are counted explicitly; unassigned utterances remain unlabeled/ungrouped. An empty conversation skips optional model calls. An embedding failure during indexing or query encoding uses TF-IDF. A synthesis failure uses the original deterministic extractive points.

## Franceli's context classifier

The existing experiments fit two `TfidfVectorizer` objects and concatenate target features followed by parent features before a `LogisticRegression` classifier. They are not safe to import for inference: training executes at module import and requires prepared corpora. No fitted discourse artifact is tracked on `main`.

The adapter accepts **three fitted objects**. [PR #36](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/36) proposes an export script.

```python
from discussion_intelligence import analyze
from discussion_intelligence.adapters import ContextClassifierAdapter

# model, target_vectorizer, parent_vectorizer are fitted objects from the owner.
classifier = ContextClassifierAdapter(model, target_vectorizer, parent_vectorizer)
report = analyze(conversation, classifier=classifier)
```

The adapter only calls `transform` and `predict`, with target features first. Unavailable/deleted parents contribute empty text. Text-only sklearn pipelines or other existing `TextClassifier` implementations can use `TextClassifierAdapter(model)` instead. These bridges were verified with small synthetic fitted sklearn models, not Franceli's unavailable production artifact. Export version, class order, feature order, cleaning policy, and package versions with the artifact.

## Gia's civility scorer and embeddings

The [scorers](../utils/quality/scorers.py) merged in PR #22 implement `predict([list_of_comment_texts]) -> [P(civil)]`. Fit a scorer [separately](quality-scoring.md#using-the-scorer-in-the-pipeline) before using this adapter.

```python
from discussion_intelligence.adapters import ConversationCivilityAdapter

quality = ConversationCivilityAdapter(fitted_scorer, model_name="owner/version")
report = analyze(conversation, quality_scorer=quality)
```

The adapter orders comments chronologically when **all** real timestamps are available; otherwise it keeps parent-before-child traversal and the report discloses missing chronology. It cites the IDs actually passed to the scorer. It never writes civility into `Utterance.quality_score`: that existing schema field describes per-comment argument quality, a different target.

All input is **observed context**. The adapter does not infer and drop a future outcome from arbitrary new threads. For CGA-CMV evaluation, use Gia's outcome-excluding, official-split dataset loader. Feeding a complete labeled CGA-CMV conversation with its terminal removed outcome into `analyze` is not a valid prediction evaluation.

Gia's embedder implements the existing `artifacts.evaluation.TextEmbedder` structural contract. Install the optional dependencies with `uv sync --locked --extra embeddings` before running this example.

```python
from utils.quality.embeddings import SentenceTransformerEmbedder

# Construct/load once outside analyze; initial use may download an open model.
embedder = SentenceTransformerEmbedder()
report = analyze(conversation, embedder=embedder)
```

The default pipeline runs without the optional encoder. For an offline model run, use the [trusted manifest workflow](final-demo.md) with an encoder already on disk.

## Franceli's topic clusters

[SemanticTopicClusterer](../src/discussion_intelligence/topic_clustering.py) applies a supplied encoder and the fitted K-Means model to assign numeric IDs. The [Markdown report](report-format.md) displays assigned excerpts under `Theme <id>`. The headings below describe the JSON sections.

Supply an object implementing `assign(utterances)` with canonical IDs. The pipeline groups selected excerpts under `Topic cluster <id>`; it does not invent a semantic theme title. Unassigned/mixed-cluster evidence goes under `Discussion excerpts`. Persisted assignments can be exposed by a small mapping adapter; online clustering belongs to the cluster owner. No clustering algorithm is duplicated by this branch.

## Trusted artifacts in the CLI and example

The CLI's opt-in `--trusted-bundle PATH` and `examples/fitted_model_integration.py` share one loader and reuse the existing adapters. They accept a trusted joblib mapping with any of:

- `discourse_model`: fitted text classifier;
- `context_model`, `target_vectorizer`, `parent_vectorizer`: Franceli-compatible fitted context objects;
- `civility_model`, optional `civility_model_name`: Gia-compatible fitted scorer;
- `topic_clusterer`: object implementing `assign`;
- `embedder`: object implementing `embed`.

All three context keys are required together. As in the original example, a complete context classifier takes precedence over `discourse_model` when both are present. Omitted components remain unavailable; inference failures are reported by the pipeline. A malformed mapping, incomplete context bundle, or unreadable/incompatible artifact is a CLI error. Models' original importable classes and compatible package versions must be installed separately; this loader does not train, install dependencies, or initiate model downloads.

**Pickle/joblib deserialization can execute code. Load only trusted model-owner artifacts.** For `--trusted-bundle`, mapping checks occur after loading. The alternative `--trusted-models` [manifest](final-demo.md) verifies hashes and versions before loading, but a matching checksum does not establish trust. The default CLI loads no model files.

```bash
uv run --offline discussion-intelligence \
  --trusted-bundle /path/to/trusted-fitted-models.joblib \
  --input data/coarse-discourse-reference-sample.jsonl \
  --query "RAID data drives" --top-k 3 --format json

# The original example's --bundle interface remains supported.
uv run --offline python examples/fitted_model_integration.py \
  --bundle /path/to/trusted-fitted-models.joblib \
  --input data/coarse-discourse-reference-sample.jsonl
```

For a self-contained smoke test with tiny synthetic fitted sklearn objects:

```bash
uv run --offline pytest -q tests/integration/test_trusted_bundles.py
```

This exercises serialized text/context classifiers, conversation civility, existing assignment/embedding interfaces, load errors, missing/failed components, gold-label isolation, source IDs and citation validation. Subprocess checks execute both the CLI and the original example. These are interface checks, **not production model results or accuracy evaluation**. Only test setup trains on invented data; runtime inference never fits a supplied model.

## Synthesis and grounding

An injected provider receives copies of **retrieved** evidence, not the full conversation. It may return a `SynthesisDraft` model or matching dictionary containing `points: [{text, evidence_ids}]`. Every point must be a nonempty exact substring of each cited evidence's whitespace-normalized source text. Duplicate, unknown, or unretrieved IDs and invented paraphrases trigger extractive fallback. The [OpenAI and Gemini providers](llm_synthesis.md) use this interface.

This restrictive contract is intentional: checking ID existence alone cannot establish entailment. Free-form abstractive synthesis needs a separate validation/evaluation design before it can be accepted. Model labels do not establish agreement between participants or whether a question is unresolved; `open_questions` remains empty. `agreements`, `disagreements`, and `questions` contain selected quotations whose supplied/predicted discourse labels match those roles.

The report's `summary` is up to three cited excerpts. The default extractive path puts up to `top_k` selected excerpts in `sections`, each capped at 400 characters; full usable source text remains in `evidence`. Injected quotation providers may select longer exact excerpts. Gold annotations remain provenance metadata, never predictions. Model-produced fields retain explicit availability status. Serialization checks ID consistency and exact quotations again, including after nested mutable data is changed.

See the [report format](report-format.md), [JSON schema](../examples/insight-report.schema.json), [mock provider demo](report-contract-proposal.md#aishas-synthesis-integration-demo) and [retrieval evaluation](retrieval-evaluation.md).

## Integration tests and packaging

[Component tests](../tests/integration/test_owner_components.py) load Gia's constant scorer trained on synthetic data and exercise Aisha's OpenAI factory with a mocked client. [Workflow tests](../tests/integration/test_final_workflow.py) cover model manifests and fallbacks. These tests do not measure model accuracy or live provider behavior.

The wheel includes the toolkit, `artifacts` and `utils` Python packages, including `utils.quality`. The [distribution test](../tests/integration/test_distribution.py) builds and installs a wheel and runs the CLI outside the checkout. Supply your own input path when using the wheel. The reference data is in the repository and source distribution.

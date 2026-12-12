# Discussion Intelligence Toolkit | NYU-Advised Research Project

Turn a threaded conversation into a structured report whose discussion points cite the original utterances. This is the Break Through Tech Fall 2026 team project.

The November integration provides an installable Python package, deterministic TF-IDF retrieval, extractive synthesis, JSON/Markdown reports, and an offline demo. Trained discourse, civility, embedding, and clustering models are optional injected components. The default demo requires no API key, model download, or full training corpus.

December 5 update: local raw Reddit JSON/JSONL exports and optional single-thread Arctic Shift retrieval now feed the same pipeline. See the [input guide](docs/reddit-ingestion.md), [current technical audit and owner plan](docs/final-readiness-audit.md), and [reproduced validation](docs/reddit-ingestion-validation.md). Earlier November audit documents are historical snapshots. PR #33 integrated Aisha's providers and Franceli's fitted clusterer; Gia's #22 and #32 have since merged into main and are included in the latest ingestion validation.

## Project overview and motivation

Developed by the Market Research 1A team during the Fall 2026 Break Through Tech program, with NYU challenge advisor Tom Mathews, the toolkit addresses the difficulty of extracting useful insights from large, asynchronous discussions. Its goal is to preserve conversational structure, identify relevant evidence, and generate reports whose discussion points can be traced back to original utterances.

For market researchers, product teams, and community analysts, this approach can reduce the manual effort of reviewing long discussion threads and help surface recurring themes, questions, and disagreements. Evidence-linked reporting supports reviewability rather than treating automatically generated summaries as verified facts. The current system is a research prototype, not a validated production decision-making tool.

## Project highlights

- Built an installable Python toolkit with a CLI and Python API, offline evidence retrieval, and structured JSON and Markdown reporting.
- Explored 115,827 utterances from 9,483 conversations and constructed a separate, standardized 98,305-example classification dataset with conversation-level splits and leakage checks.
- Developed a context-aware discourse classifier achieving 0.4214 macro F1 and 56.04% accuracy on 9,555 held-out examples.
- Evaluated TF-IDF and semantic topic clustering using silhouette scores, NPMI coherence, and sampled review; integrated a fitted 16-cluster MiniLM model.
- Integrated raw Reddit ingestion, optional fitted-model adapters, and evidence-grounded extractive reporting with explicit fallback and validation behavior.

## Data exploration and preprocessing

The primary discourse dataset is the [ConvoKit Reddit Coarse Discourse Corpus](https://convokit.cornell.edu/documentation/reddit-coarse-discourse.html). The original exploratory snapshot contained 115,827 utterances across 9,483 conversations with ten discourse labels. The canonical schema represents each conversation as a tree of utterances with source IDs, speaker IDs, parent links, text, and available metadata. The separate quality-scoring experiments use the CGA-CMV corpus, with a conversation-level civility outcome and official test split of 1,364 threads; see [quality scoring](docs/quality-scoring.md).

The initial cleaning workflow excluded missing majority labels, empty text, and deleted or removed content, retaining 100,277 utterances. A later standardized modeling pipeline also excludes the `other` label and normalizes label names, yielding 98,305 examples for nine-class classification. These are separate processing checkpoints, not two interchangeable corpus totals. Splits are grouped by conversation to reduce leakage between related comments.

| Modeling split | Examples | Purpose |
|---|---:|---|
| Training | 79,010 | Fit features and classifiers |
| Development | 9,740 | Model selection and error analysis |
| Held-out test | 9,555 | Final evaluation after selection |
| Total | 98,305 | Nine-class modeling dataset |

![Exploratory class distribution after initial cleaning](docs/figures/eda_class_distribution.png)

**Figure 1.** The initial cleaned dataset is imbalanced: answers account for roughly 40% of utterances, while announcements account for roughly 1.4%. This motivated macro F1, class-weight experiments, and per-class error analysis rather than relying on accuracy alone.

![Dataset preparation and record counts](docs/figures/eda_dataset_counts.png)

**Figure 2.** The initial cleaning retained approximately 86.6% of the raw exploratory utterances. The separate nine-class modeling pipeline retained 98,305 examples. The totals refer to documented preparation checkpoints, not a claim that the second pipeline is a direct row-by-row continuation of the first.

See the [dataset documentation](data/README.md), [modeling dataset contracts](docs/modeling-datasets.md), and `users/franceli/dataset_finalization/` for the cleaning and exploratory analysis.

## Model development and method selection

- **Discourse classification:** A majority-class predictor provides a simple reference for class imbalance. TF-IDF with logistic regression is an inexpensive, reproducible supervised baseline. A separate parent-comment TF-IDF feature block adds conversational context; development-set ablations test whether that context contributes useful signal. The selected configuration is evaluated on the untouched test split.
- **Topic clustering:** TF-IDF offers an interpretable lexical baseline; MiniLM sentence embeddings provide a semantic representation of related utterances. Clustering experiments compare candidate values of K and use silhouette, normalized pointwise mutual information (NPMI), and sampled review to distinguish geometric separation from human interpretability. The fitted 16-cluster MiniLM model remains experimental.
- **Civility scoring:** Logistic regression over length, TF-IDF, and sentence embeddings compares simple and richer representations on the official CGA-CMV split. ROC-AUC measures ranking discrimination, not calibration or per-utterance argument quality.
- **Evidence retrieval and reporting:** Deterministic TF-IDF/cosine retrieval is the offline default, with optional embedding retrieval. Extractive synthesis and citation validation prioritize traceability and reduce unsupported claims. Optional provider output must satisfy the same quotation policy or the pipeline falls back to extractive reporting.

Training and fitting take place outside the inference pipeline. The installed toolkit can accept trusted, already-fitted components without retraining. See the architecture and integration contracts below.

## Results and key findings

### Discourse classification

| Experiment | Evaluation split | Macro F1 | Accuracy |
|---|---|---:|---:|
| Standardized TF-IDF/logistic regression baseline | Development | 0.3018 | 52.42% |
| Text-only ablation | Development | 0.3590 | — |
| Target and parent-context model | Development | 0.4183 | — |
| Selected context model | Held-out test (9,555) | 0.4214 | 56.04% |

The parent-context ablation increased development macro F1 by 0.0593 over the text-only configuration. The final held-out result is reported separately; the integration tests do not rerun model training. See `experiments/franceli/` for the evaluation scripts and documentation.

### Topic clustering (Issue #17)

| Method | Selected K | Recorded silhouette | Mean NPMI | Heuristically flagged topics |
|---|---:|---:|---:|---:|
| TF-IDF | 8 | 0.00642 | 0.19646 | 6/8 |
| Semantic MiniLM | 16 | 0.03370 | 0.17056 | 14/16 |

The recorded experiments used 12,000 utterances. Semantic embeddings had a higher recorded silhouette but lower mean NPMI; low absolute silhouette scores and review flags indicate that meaningful topic naming is still challenging. The feature spaces may differ, so silhouette comparisons are descriptive rather than proof of superiority. Review flags are heuristics, not measured error rates. See [PR #30](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/30) for the clustering evaluation contribution.

### Conversation-level civility scoring

| Representation (logistic regression) | Official test ROC-AUC |
|---|---:|
| Length-only baseline | 0.559 |
| TF-IDF | 0.611 |
| all-MiniLM-L6-v2 | 0.647 |
| all-mpnet-base-v2 | 0.664 |

The official CGA-CMV test split contains 1,364 threads. Richer embeddings improved the observed ranking metric, but these results do not establish generalization to arbitrary Reddit conversations. See [quality-scoring results](docs/quality-scoring.md).

### End-to-end evaluation

The default workflow generates evidence-linked Markdown and JSON reports from two reference discussions, with offline execution and explicit status reporting. The [retrieval evaluation](docs/retrieval-evaluation.md) contains a ten-query pilot, not an independently annotated generalization benchmark. The [unseen evaluation pilot](docs/unseen-evaluation.md) and [validation record](docs/unified-demo-validation.md) document additional integration checks and limitations.

## Discussion, reflection, and next steps

The project showed the value of preserving reply context, separating training from inference, and validating citations before returning reports. Class imbalance and overlapping discourse categories limited classifier performance. Adding parent context improved development macro F1, but the held-out result leaves substantial room for improvement. Topic clustering illustrated the difference between numerical separation and interpretable themes; the low silhouette values and coherence tradeoffs motivate further evaluation rather than confident topic labels. Exact-quotation reporting improves traceability but does not establish factual correctness, coverage, or human-rated usefulness.

Future work should prioritize independently annotated held-out retrieval queries and report evaluation (recall@k, coverage, citation usefulness), human-reviewed cluster naming and alternative clustering approaches, versioned fitted model artifacts with reproducible loading, and broader testing on new discussion sources. Any live LLM integration should be evaluated separately from mock-client tests and remain subject to the evidence-validation policy.

## Quickstart

For the unified demonstration, see the [workflow and model manifest guide](docs/final-demo.md), [unseen evaluation pilot](docs/unseen-evaluation.md), [human evaluation worksheet](docs/human-evaluation-worksheet.md), [validation record](docs/unified-demo-validation.md), and [final readiness matrix](docs/final-delivery-readiness.md). `uv run --offline python examples/final_demo.py` runs the default workflow without models or an API key. Optional models and providers use the same installed CLI; fitting stays in a separate preparation script. Ingestion PR #34 is merged; this separate demonstration change reuses contributor models.

Use Python 3.11 or later and [uv](https://docs.astral.sh/uv/). From a clone:

```bash
git clone https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit.git
cd Market-Research-1A-discussion-intelligence-toolkit
uv sync --locked
uv run discussion-intelligence \
  --input data/coarse-discourse-reference-sample.jsonl \
  --query "RAID data drives" --top-k 3 --format markdown
```

The first installation downloads Python dependencies. Subsequent analysis and tests work offline with the environment installed:

```bash
uv run --offline python -m discussion_intelligence \
  --input data/coarse-discourse-reference-sample.jsonl \
  --query "RAID data drives" --top-k 3 --format json \
  --output /tmp/buildapc-report.json

# The second reference conversation; no query selects representative excerpts.
uv run --offline discussion-intelligence \
  --input data/coarse-discourse-reference-sample.jsonl \
  --conversation-index 1 --format markdown

uv run --offline pytest -q
```

The input is two small source-derived Reddit conversations. Its labels are reference annotations, not model predictions. Missing timestamps use the existing dataset normalizer's flagged epoch sentinel; report evidence dates are `null`. Missing authors use an explicitly flagged shared placeholder. The adapter preserves reply relationships and records any orphan repair.

See the committed [Markdown example](examples/buildapc-report.md), [JSON example](examples/buildapc-report.json), and [integration handoff](docs/ROHAN_INTEGRATION_HANDOFF.md).

Analyze a previously unseen discussion exported by [Sonia's scraper](utils/reddit_scraper.py):

```bash
uv run --offline discussion-intelligence --input /path/to/threads.jsonl \
  --input-format reddit --conversation-index 0 --format json --output /tmp/reddit-report.json
uv run --offline discussion-intelligence --input /path/to/threads.jsonl \
  --input-format reddit --conversation-index 0 --format markdown --output /tmp/reddit-report.md

# Explicit network opt-in; archive access and completeness are not guaranteed.
uv run --offline discussion-intelligence --reddit 'https://redd.it/1f613uc' --format markdown
```

`--offline` controls uv's dependency resolution; `--reddit` still makes archive requests. Local `--input` analysis needs no network. Input format defaults to automatic detection; existing reference commands and `--canonical` continue to work. Raw ingestion and direct retrieval use core dependencies only; the `reddit` extra is needed for the separate parquet connector.

Run both real reference threads through validation, retrieval and grounded JSON/Markdown reporting:

```bash
uv run --offline python examples/end_to_end_demo.py
```

This creates a fresh temporary directory, prints its location and each component's actual status, and preserves source IDs and citations. The demo uses the documented RAID and karma questions; it is not a generalization benchmark. `--output-dir PATH` requires a new directory and never overwrites existing output. An explicit `--trusted-bundle PATH` reuses the CLI's fitted-owner-model loader; missing models remain unavailable. No API key, training, model download or paid service is needed for the default demo.

## Python API

```python
from discussion_intelligence import analyze, EvidenceIndex
from discussion_intelligence.sample import load_reference_conversations

conversation = load_reference_conversations(
    "data/coarse-discourse-reference-sample.jsonl"
)[0]
report = analyze(conversation, query="RAID data drives", top_k=3)
print(report.to_markdown())

hits = EvidenceIndex(conversation).search("student discounts", top_k=2)
for hit in hits:
    print(hit.evidence.id, hit.score, hit.evidence.conversation_url)
```

`analyze()` accepts the existing `artifacts.schema.Conversation`. It validates a deep copy, so caller data and gold labels remain untouched. Nonempty input must be one connected tree with unique canonical IDs and valid speaker references. Empty input produces an empty report; invalid input raises. Empty, deleted, and removed content is excluded from retrieval.

Each substantive discussion point is an exact excerpt of its cited evidence. Reports retain full usable source text, IDs, parents, speaker references, supplied URLs, and available enrichments. Query retrieval returns positive cosine matches, without unrelated padding. Without a query, centroid similarity selects representative excerpts. Ties sort by canonical utterance ID.

## Architecture and current status

```mermaid
flowchart TD
    A[Reference adapter or existing connector] --> B[Canonical Conversation]
    B --> C[Validation and conservative text cleaning]
    C --> D[Optional fitted discourse classifier]
    C --> E[Optional conversation civility scorer]
    C --> F[Optional topic assignments]
    D --> G[TF-IDF or injected embedding retrieval]
    E --> G
    F --> G
    G --> H[Extractive report with validated citations]
    H --> I[JSON and Markdown]
```

| Component | Status |
|---|---|
| Canonical schema and reference connectors | Existing advisor scaffolds; schema unchanged |
| Modeling datasets and leakage checks | Existing Gia Khanh contribution; [dataset contracts](docs/modeling-datasets.md) |
| Discourse models | Aisha's baselines and Franceli's context experiments exist; production fitted artifacts are not shipped |
| Discourse inference integration | Working text and target/parent adapters for caller-supplied fitted objects |
| Quality model | Gia's CGA-CMV civility scorers in `utils/quality/` ([write-up](docs/quality-scoring.md)); conversation-level **P(civil)** adapter available; no fitted bundle committed yet |
| Topic clustering | Franceli's fitted 16-cluster MiniLM model and adapter are integrated via #33; numeric IDs still need interpretable names |
| Retrieval | Working deterministic TF-IDF/cosine; optional `embed(texts)` backend compatible with `TextEmbedder` |
| Report generation | Working extractive fallback, strict citation validation, JSON and Markdown |
| Injected synthesis | Quotation selection only; unknown citations, unretrieved evidence, and non-extractive claims trigger fallback |
| LLM synthesis | Aisha's exact-quotation provider is in separate [PR #29](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/29); the default extractive path requires no API key. Free-form abstraction remains unsupported. |

Component statuses distinguish unavailable models from failed models. The pipeline never creates default labels, quality scores, or embeddings. A conversation civility estimate is stored separately from the canonical per-utterance argument-quality slot. Agreement/disagreement/question excerpts require supplied or predicted discourse labels; these do not establish consensus, targets of disagreement, or unanswered questions. `open_questions` remains empty.

## Connecting fitted models

See [integration contracts](docs/integration-contracts.md) and the executable [artifact example](examples/fitted_model_integration.py). The pipeline never imports training experiments or calls `fit()`.

The normal CLI can explicitly load a model-owner bundle. **Only supply files you trust: pickle/joblib deserialization can execute code.** Bundle validation happens after loading and cannot make an untrusted artifact safe. Without `--trusted-bundle`, the CLI never loads an artifact and keeps its existing behavior.

```bash
# Replace this path with a trusted bundle exported by the model owner.
uv run --offline discussion-intelligence \
  --input data/coarse-discourse-reference-sample.jsonl \
  --trusted-bundle /path/to/trusted-fitted-models.joblib \
  --query "RAID data drives" --top-k 3 --format json

# Self-contained synthetic interface checks; no production artifacts required.
# Creates tiny fitted sklearn objects in temporary test directories and runs
# both the CLI and the fitted-model example. NOT production model results.
uv run --offline pytest -q tests/integration/test_trusted_bundles.py
```

Supported bundle keys are `discourse_model` (text classifier), or `context_model` with both `target_vectorizer` and `parent_vectorizer`; `civility_model` with optional `civility_model_name`; `topic_clusterer` (`assign` interface); and `embedder` (`embed` interface). Context objects take precedence if both classifiers are present, matching the existing example. Missing components stay unavailable; supplied components that fail stay explicitly failed. Predictions retain source IDs and never use gold annotations. Civility remains a conversation-level estimate. Model classes and compatible dependencies must already be installed; loading a bundle does not install dependencies or select/download a checkpoint.

Optional installations are explicit:

```bash
uv sync --locked --extra embeddings  # sentence-transformers and its ML dependencies
uv sync --locked --extra reddit      # pandas, pyarrow, requests for reference ingestion
uv sync --locked --extra corpora     # ConvoKit corpus download/loading
```

Installing an extra does not select or download a model. Supply an already loaded embedder to `EvidenceIndex` or `analyze`. `utils.quality.embeddings.SentenceTransformerEmbedder` implements `embed(texts)` and can be injected directly.

## Evaluation and review demos

The [curated retrieval evaluation](docs/retrieval-evaluation.md) measures the existing retriever on 10 source-inspected queries from the two reference threads. Its judgments are tool-generated draft proposals pending Franceli’s review, **not an independently annotated held-out benchmark**. The committed [results](examples/retrieval-evaluation.json) retain both successful retrieval and known failures.

```bash
uv run --offline python examples/evaluate_retrieval.py
uv run --offline python examples/synthesis_provider_demo.py --mode fabricated
```

The second command demonstrates rejection of an unsupported claim and safe extractive fallback using a deterministic mock; **no LLM executes**. `--mode quote` demonstrates an accepted quotation, and `--mode error` demonstrates a provider exception.

The report layout decided in #26 is described in [docs/report-format.md](docs/report-format.md), with a [full example](examples/full-report-example.md). It builds on the [report contract](docs/report-contract-proposal.md), [JSON Schema snapshot](examples/insight-report.schema.json), and [actual karma sample report](examples/karma-report.md). Report v1 fields and the exact-quotation policy remain unchanged. The [November team audit](docs/november-team-audit.md) separates implemented code from pending artifacts and owner decisions.

## Repository map

| Path | Purpose |
|---|---|
| `src/discussion_intelligence/` | Public pipeline, retrieval, report models, adapters, CLI |
| `artifacts/` | Canonical schema, connectors, dataset loaders, evaluation scaffolds |
| `utils/modeling_data/` | Existing deterministic dataset preparation and leakage checks |
| `utils/quality/` | CGA-CMV civility target, quality scorers, cached sentence embeddings and metrics |
| `experiments/franceli/` | Training/evaluation experiments, separate from inference |
| `experiments/quality_scoring/` | Quality scorer comparison and its generated results |
| `users/franceli/dataset_finalization/` | Existing dataset cleaning and EDA |
| `utils/reddit_scraper.py` | Sonia's Arctic Shift scraper |
| `data/` | Small reference conversations, dataset card, split manifest; [data documentation](data/README.md) |
| `examples/` | Reproducible reports and fitted-model integration example |
| `tests/` | Original dataset tests and offline integration tests |
| `docs/` | Dataset documentation, adapter contracts, handoff, validation record, draft PR text |
| `pyproject.toml`, `uv.lock` | Package metadata, dependency extras, locked environment |

The wheel discovers regular packages only under the toolkit, `artifacts`, and `utils` namespaces. This includes future owner subpackages such as `utils.quality` when their reviewed code lands, without importing or copying that code into this branch. Raw corpora, checkpoints, exploration files, and caches are excluded. The CLI accepts an explicit input path; reference data is available in the repository/source distribution, not embedded in the wheel.

See the [December audit and owner handoffs](docs/final-readiness-audit.md). Gia's integrated scorer now passes the owner compatibility test; the earlier missing-module skip is resolved. A separate actual-corpus run reproduced MiniLM civility scoring, export/reload and explicit embedding retrieval on an unseen discussion. Aisha's integrated factories are tested with mocked clients; these tests do not establish live API success. Franceli's fitted clusterer also ran on reference and unseen discussions; availability does not establish topic quality.

## Team and attribution

| Contributor | Verifiable repository contribution |
|---|---|
| Aisha Mouss ([@aishamouu](https://github.com/aishamouu)) | Majority-class and TF-IDF + Logistic Regression baselines (`b2624bf`); exact-quotation LLM provider in PR #29 |
| Franceli Gonzalez ([@francelivgonzalez](https://github.com/francelivgonzalez)) | Baseline integration, context-aware discourse classifier and evaluation, dataset cleaning/EDA; clustering issue #17 |
| Gia Khanh Trieu ([@Gin-CS](https://github.com/Gin-CS)) | Modeling-data preparation, deterministic splits/leakage checks; CGA-CMV quality scoring and embedding comparison (`utils/quality/`) |
| Sonia Tyburczy ([@soniatyburczy](https://github.com/soniatyburczy)) | Arctic Shift Reddit scraper (`02531f1`) |
| Rohan Verma ([@rverma44-sudo](https://github.com/rverma44-sudo)) | November pipeline integration coordinated on Rohan’s branch; implementation prepared using automated coding tools for his review, without a personal-authorship claim |

At the audit base `e734489`, the original tests passed **36/36**. Franceli reports held-out discourse macro F1 **0.4214** on 9,555 examples in her experiment documentation; this branch does not rerun that training/evaluation or claim model accuracy from integration tests. Actual branch test and demo results are recorded in [validation](docs/integration-validation.md).

## Development and evaluation

```bash
uv sync --locked
uv run --offline ruff check src/discussion_intelligence tests/integration examples/fitted_model_integration.py
uv run --offline ruff format --check src/discussion_intelligence tests/integration examples/fitted_model_integration.py
uv run --offline pytest -q
uv build
```

CI runs lint, tests, the reference demo, and package builds on Python 3.11–3.13. Dependency installation needs network access; the tests and demo do not. No large dataset or model download is part of CI.

The starter `CgaCmvLoader` now follows a linear reply chain, excludes the final outcome before taking the context limit, and hashes a shared pair key when available. This intentionally changes leaky short-thread examples and some hash split assignments. Malformed chains raise instead of guessing an outcome. For the official-split quality benchmark, use `utils.quality.cga_cmv.load_quality_dataset`.

The CGA-CMV quality target, context rules, pair-preserving splits and results are documented in [`docs/quality-scoring.md`](docs/quality-scoring.md). On the official test split (1,364 threads), test ROC-AUC is 0.559 for a length-only baseline, 0.611 for TF-IDF, 0.647 for all-MiniLM-L6-v2 and 0.664 for all-mpnet-base-v2 embeddings, each with logistic regression.

Remaining evaluation priorities include versioning fitted model artifacts and evaluating retrieval recall@k plus human-reviewed report coverage and citation usefulness on held-out threads. Exact quotations establish source attribution, not factual correctness, completeness, or human-rated summary quality.

Read [Challenge-Project-Overview.md](Challenge-Project-Overview.md) for advisor expectations and monthly milestones. Training, dataset, and report changes should remain reviewable through issues and draft PRs.

## License

License decision pending advisor and program approval. No open-source license has been approved or added. Do not assume permission to redistribute or reuse code or data beyond applicable terms. The team should confirm the licensing decision with the advisor before public release.

## Combined model demonstration

Run the toolkit with the trained MiniLM topic clustering model
and evidence-grounded reporting:

```bash
uv sync --locked --extra embeddings --extra llm
uv run --extra embeddings --extra llm python examples/combined_demo.py
```

The first run downloads the free MiniLM embedding model.
The demo generates JSON and Markdown reports from two real
Reddit discussions. No API key is required by default.

To enable live Gemini synthesis, configure your own
GEMINI_API_KEY environment variable and run:

```bash
uv run --extra embeddings --extra llm python examples/combined_demo.py --gemini
```

Never commit API keys. Gemini availability is subject to API quotas.

Topic clustering was developed by Franceli Gonzalez.
LLM synthesis was developed by Aisha Mouss.
Pipeline integration was coordinated by Rohan Verma.

The current clustering model is experimental. Topic IDs are
numeric, and clustering quality still requires improvement.
Discourse classification and civility scoring require additional
fitted model integration.

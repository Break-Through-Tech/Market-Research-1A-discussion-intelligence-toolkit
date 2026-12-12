# Discussion Intelligence Toolkit

[![Offline unit tests on main](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)

Search a Reddit thread from Python or the command line. Every key point links an exact quotation to its source comment. Read the report in Markdown or inspect the evidence in JSON.

**Break Through Tech AI Studio** · Fall 2026 · Presented December 12, 2026

## Example report

A PC builder asks whether a graphics card is worth an extra $100. The offline demo finds a reply about clock speed and shows it in context.

[![Report preview showing the parent question about a $100 price difference and the cited reply comparing two graphics cards](examples/clock-speed/preview.svg)](examples/clock-speed/report.md)

[Read the report](examples/clock-speed/report.md) · [Inspect the JSON](examples/clock-speed/report.json) · [Source data](data/README.md) · [Second example](examples/karma-report.md)

## Quickstart

Install [uv](https://docs.astral.sh/uv/). The first sync downloads dependencies. The demo needs no API key, model download or training corpus.

```bash
git clone https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit.git
cd Market-Research-1A-discussion-intelligence-toolkit
uv sync --locked --python 3.12
uv run --offline python examples/final_demo.py --query "higher base clock Sapphire" --top-k 1
```

Open `report.md` in the printed directory. It also contains `report.json`, the normalized thread (`conversation.json`) and a receipt with versions, hashes and component status (`run.json`).

[Use your own export](docs/reddit-ingestion.md) · [Configure optional models](docs/final-demo.md) · [Explore the Python API](docs/integration-contracts.md)

## Architecture

1. [Load and validate](src/discussion_intelligence/ingestion.py) Reddit JSON/JSONL exports, reference data or a canonical `Conversation`. The adapter preserves source IDs and flags repaired parent links.
2. [Rank comments](src/discussion_intelligence/retrieval.py) by TF-IDF cosine similarity to the query, or to the thread centroid if no query is given. Empty, deleted and removed text is excluded.
3. [Extract quotations](src/discussion_intelligence/pipeline.py) and [check citations](src/discussion_intelligence/reports.py) against whitespace-normalized source text. Markdown includes parent comments. JSON retains all usable evidence.

### Optional features and limits

- **Experimental models** can add semantic search, numeric topic clusters and conversation-level civility scores. Civility does not measure argument strength. The demo marks missing models as unavailable. It includes no fitted civility or discourse bundle. [PR #36](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/36) proposes a classifier export and readable topic names.
- **Network access** requires explicit opt-in for Arctic Shift or [OpenAI and Gemini quotation selection](docs/llm_synthesis.md). Both providers were integrated in [PR #33](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/33). CI uses mocks. The pipeline falls back to local extraction if a provider returns unsupported text.

## Evaluation

| Task | Evaluation set | Result |
| --- | --- | --- |
| [TF-IDF retrieval](docs/retrieval-evaluation.md) | 2 reference threads, 8 positive queries | Macro Recall@3 **0.875**. Returned no evidence on **1/2** unanswerable queries. |
| [Retrieval pilot](docs/unseen-evaluation.md) | 2 unseen threads, 4 positive queries | Macro Recall@3 **0.875** for TF-IDF and **0.500** for MiniLM. Both returned evidence for **2/2** unanswerable queries. |
| [Discourse classification](experiments/franceli/results/heldout_test_report.txt) | 9,555 held-out Coarse Discourse examples | With parent context, macro F1 **0.4214** and accuracy **0.5604**. |
| [Topic clustering](docs/topic_clustering_evaluation.md) | 12,000 sampled utterances | MiniLM silhouette **0.03370**. Heuristics flagged **14/16** clusters for review. |
| [Civility prediction](experiments/quality_scoring/results/quality_results.md) | 1,364 CGA-CMV test conversations | ROC-AUC **0.647** with MiniLM and **0.664** with MPNet. |

The [reference rankings](examples/retrieval-evaluation.json) were reproduced for this release. Other rows summarize prior experiments. Both retrieval sets use AI-drafted relevance judgments. [Independent human review](docs/human-evaluation-worksheet.md) is pending.

TF-IDF misses the reply shown above for `graphics upgrade worth extra cost`. The query shares no terms with the reply.

## Engineering validation

[CI](.github/workflows/tests.yml) runs scoped Ruff checks, pytest, both offline demos, the CLI and package builds on Python 3.11–3.13. On December 12, **308 tests passed** locally on Python 3.12. [Reproduce the checks](docs/final-demo.md#reproduce-the-engineering-checks).

The [six pilot reports](examples/unseen-evaluation-summary.json) passed 96 evidence and 30 citation checks. Matching source text cannot establish factual accuracy, completeness or usefulness.

## Contributors

| Contributor | Work |
| --- | --- |
| Aisha Mouss | Majority-class and TF-IDF baselines, OpenAI and Gemini quotation providers |
| Franceli Gonzalez | Data cleaning and exploration, context-aware discourse classification, topic clustering and evaluation |
| Gia Khanh Trieu | Dataset splits and leakage checks, civility scorers, embeddings and report renderer |
| Sonia Tyburczy | Arctic Shift scraper and Reddit thread export format |
| Rohan Verma | Coordinated integration, packaging, CLI, evidence retrieval, evaluation and demos with AI assistance |

Tom Mathews provided the [starter schema, connectors and evaluation tools](artifacts/README.md). Codex prepared integration code, tests and documentation, including this README, on Rohan's branches for team review. See the [November handoff](docs/ROHAN_INTEGRATION_HANDOFF.md) and [December validation](docs/unified-demo-validation.md).

**License** · Pending advisor and program approval.

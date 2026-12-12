# Optional quotation selection

The default pipeline selects excerpts locally. When you opt in with `--llm openai` or `--llm gemini`, the [provider](../src/discussion_intelligence/llm_synthesis.py) sends the query, retrieved comment text and IDs to the selected service. Only use data you have permission to share.

[PR #33](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/33) integrated Aisha's `create_openai_provider()` and `create_gemini_provider()` factories. The original [#29](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/29) and [#31](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/31) remain open against earlier branches as of December 12, 2026. Both factories use `LLMSynthesisProvider` to request exact quotations and validate the response.

## Example usage

```python
from discussion_intelligence.llm_synthesis import create_openai_provider
from discussion_intelligence.pipeline import analyze

provider = create_openai_provider(model="gpt-4.1-mini")

report = analyze(
    conversation,
    query="What are the main discussion points?",
    synthesis_provider=provider,
)
```

The `conversation` variable must contain a valid canonical
Conversation object.

## API configuration

Install the optional SDKs with `uv sync --locked --extra llm`. Configure `OPENAI_API_KEY` or `GEMINI_API_KEY` outside the repository for the provider you choose. Keep API keys and live clients out of saved model bundles. See the [CLI example](final-demo.md#optional-synthesis).

## Evidence validation

Each selected quotation must match the normalized text of every cited comment. The provider rejects unknown IDs and duplicate IDs within a point. Unsupported text or a failed request leaves the pipeline's local excerpts in place. The [report](report-format.md) records the failure.

## Testing

The [provider tests](../tests/test_llm_synthesis.py) and [workflow tests](../tests/integration/test_final_workflow.py) use mocks. Run them after the [core setup](../README.md#quickstart) without credentials.

```bash
uv run --offline pytest -q tests/test_llm_synthesis.py tests/integration/test_final_workflow.py
```

Aisha reported a standalone live Gemini test in [#31](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/31). The offline checks do not verify a live end-to-end run with either service. Source matching cannot establish factual accuracy or whether a quotation answers the question.

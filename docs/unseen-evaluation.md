# Small unseen-discussion evaluation

This pilot uses two new archived discussions, outside the two reference samples and the earlier game-development demo: `1f3m4r7` (relative imports, 21 utterances, depth 5) and `1f3ocko` (CPU/GPU compatibility, 11 utterances, depth 9). No structural repair was needed. Their source URLs and snapshot fingerprint are in `examples/unseen-evaluation-sources.json`. This separates the toolkit's demonstration/training sources; it is not a guarantee about every upstream encoder's pretraining data.

## Freeze before measuring

`examples/unseen-evaluation-plan.json` contains four positive and two no-answer queries with source-inspected relevance **proposals**. The agent drafted them from unranked source text, then froze plan SHA-256 `f5fe0120445d20d623bed7ec00fb438cbd8081e3d35006d49dcaa3611f867319` before running either retriever. No query/gold-set tuning followed inspection of rankings. These are not independently human-annotated relevance labels; metrics below are preliminary diagnostics.

Raw export SHA-256: `0836737dc7c6c4c4d834c9d6d410e5dcd717cd92758ad2066d19b2c014029b09`. Save the source snapshot outside Git. It is one thread per UTF-8 JSONL line, in the listed source order, using `json.dumps(thread, sort_keys=True, ensure_ascii=False) + "\n"` after `fetch_single_thread(id, limit=1000)`. If the live archive changes, the evaluator rejects the drift. Preserve the original snapshot or prospectively version a new source/plan before measuring; do not silently adjust labels after observing new rankings.

## Reproduce

After installing the core dependencies, or the optional models described in [the demo guide](final-demo.md):

```bash
# Explicit network step, storing source outside Git.
uv run --no-sync python - <<'PY'
import json
import os
from pathlib import Path
from utils.reddit_scraper import fetch_single_thread

root = Path(os.environ["DEMO_ROOT"])
records = [fetch_single_thread(i, limit=1000) for i in ("1f3m4r7", "1f3ocko")]
(root / "unseen.jsonl").write_text(
    "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in records),
    encoding="utf-8",
)
PY

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync --offline \
  python examples/evaluate_unseen.py --input "$DEMO_ROOT/unseen.jsonl" \
  --plan examples/unseen-evaluation-plan.json \
  --trusted-models "$DEMO_ROOT/models/models.json" --output-dir "$DEMO_ROOT/evaluation"
```

Omit `--trusted-models` for TF-IDF-only evaluation. The evaluator reuses `evaluate_retrieval`, `EvidenceIndex`, owner embedding/scoring/clustering interfaces and report validation. It does not fit models, alter retrieval or call an LLM. It writes source snapshots, per-query JSON/Markdown reports, `automated-results.json`, and separate blank human worksheets. Output directories must be new.

## Automated results actually observed

| Backend | Recall@1 | Recall@3 | Recall@5 | No-answer abstention (2 cases) |
|---|---:|---:|---:|---:|
| Existing TF-IDF | 0.875 | 0.875 | 0.875 | 0.0 |
| Gia's MiniLM semantic embedder | 0.5 | 0.5 | 0.75 | 0.0 |

These metrics use the four draft positive cases and incomplete proposed relevance sets. The short package-launch answers exposed a semantic miss; both backends retrieved excerpts for questions whose answers were absent. Those failures were retained. TF-IDF scored higher on this tiny proposal set; it does not establish general superiority. Independent reviewers can reject or expand the relevance proposals.

`examples/unseen-evaluation-summary.json` preserves actual per-case returned IDs, metrics, source/plan/model fingerprints and automated audit results without raw comments or author handles. Full generated reports and human worksheets remain outside Git.

Across six actual full-component reports, the source audit checked **96 evidence records and 30 per-report claim-citation checks**, with no identity, source-text or exact-quotation errors. After excluding the source-evidence appendix, it found **zero exactly repeated quotation blocks**. These are mechanical checks, not evidence-link usefulness, factual truth, semantic redundancy or a hallucination-rate estimate. Repeated JSON references shared by summary and themes are not counted as duplicate rendered quotations.

That quotation-repetition count describes the original #35 run before a fitted discourse classifier was available. The later [#36 contributor-integration replay](final-contributor-integration.md) kept the plan, queries and relevance proposals unchanged. All six reports had all actual components available; the same retrieval metrics, **96 evidence / 30 citation checks** and zero source errors were reproduced. It recorded **9 exact repeated main-body quotation blocks**, because the existing renderer also repeats selected quotations under their predicted discourse roles. Those observations are retained; human semantic redundancy/usefulness remain unjudged and the prior zero is not presented as the current combined result.

## Independent human review, still pending

No human judgment was supplied or invented. `human-relevance.csv` pools retrieved candidates and proposed relevant IDs without backend/rank columns. Reviewers must inspect full context in `conversations.jsonl` and the reports, not just the retrieved excerpts. To assess missing evidence, they should add relevant source IDs outside the pool rather than treating every unpooled comment as irrelevant.

The [accessible human-evaluation worksheet](human-evaluation-worksheet.md) includes all six frozen queries, original discussion/comment references, proposed excerpts and blank judgment fields. Its evidence-proposal appendix should be withheld during independent first-pass ratings, as described in the review protocol below. Generated CSVs provide a separate blank entry for every pooled candidate.

Use at least two reviewers who did not author the relevance proposals; where possible they should also be independent of model development. Review independently before discussing disagreements. Record reviewer/date/source and plan hashes in the review log; preserve original individual ratings before adjudication.

Hide backend rankings, automated metrics and the agent's relevance proposals until first-pass ratings are frozen. The pooled worksheet does not disclose which backend or draft proposal contributed a candidate. Preserve independent judgments before comparing against the proposals.

- Relevance: 0 = irrelevant, 1 = partially useful context, 2 = directly answers the query. Separately mark whether the citation semantically supports the query in context. Exact source matching alone cannot decide this.
- Report usefulness: 1 = misleading/unhelpful, 3 = partly useful with material omissions, 5 = clearly useful coverage for the stated question. Note missing viewpoints, misleading truncation and whether retrieved evidence answers the question.
- Redundancy: 1 = little unnecessary repetition, 3 = noticeable repeated information, 5 = substantial avoidable repetition. Exclude intentional source-evidence/context links from the penalty; consider semantic repetition that the exact-duplicate counter misses.
- Use `human-reports.csv` for usefulness/redundancy and omission notes. All rating/reviewer fields begin blank. Do not replace missing ratings with zero or report an average until reviews exist.

After independent reviews, report agreement/disagreements, adjudication procedure, per-query relevance/precision/recall and rating distributions with denominators. Do not claim a representative benchmark from two threads or use the pilot to tune and then re-report the same queries as independent evidence.

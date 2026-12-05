# December ingestion validation — December 5, 2026

The [audit](final-readiness-audit.md) describes the read-only baseline at fetched main `2bcd677`. Implementation was validated in a separate worktree on branch `rohan/reddit-ingestion-finalization`. Original untracked user files remain in the original checkout. The initial validation did not change remote state; publication is a subsequent, explicitly authorized step.

Environment: Python **3.12.15**, uv **0.13.8**, macOS arm64. Core dependencies and optional embedding/LLM extras were installed from the unchanged `uv.lock`; neither dependency configuration nor model artifacts were edited.

Pre-publication verification reran the full core-only suite: **255 passed, 1 skipped in 12.81 s**. Scoped lint, formatting (including both runnable documentation examples), wheel/sdist build, installed-wheel regression and the offline reference demo passed again. The 12 candidate files were reviewed: no credential-pattern matches, public-discussion snapshots, temporary outputs or new model artifacts were included. Machine-specific checkout/temporary/CA paths were removed from published documentation. Remote main remained `2bcd677`; Gia's later #22/#32 heads are separately reviewed in the current audit update.

## Before and after

This table records the initial ingestion-only snapshot before Gia's work merged. Latest main reconciliation and actual civility/embedding results are recorded in the [publication follow-up](#publication-and-combined-integration-follow-up).

| Check | Before implementation | Final result |
|---|---|---|
| Locked core install | Passed | Passed with `uv sync --locked`; optional packages removed before the final core-only test run. |
| Entire suite, model downloads disabled | 174 passed, 1 skipped, 0 failed (12.77 s) | **255 passed, 1 skipped, 0 failed (12.55 s)**. 81 additional deterministic ingestion cases; distribution regression additionally exercises installed raw ingestion. |
| CI scope Ruff lint | Passed | Passed, also including the modified scraper. |
| CI scope Ruff format | Passed, 32 files | Passed, 36 files including new modules/tests and scraper. |
| Repository-wide Ruff lint | 38 pre-existing errors | 37 pre-existing errors; scraper import order fixed as part of its scoped edit. |
| Repository-wide Ruff format | 38 unformatted, 60 formatted | 37 unformatted, 65 formatted; scraper now formatted. A new documentation Python snippet was formatted before the final result. |
| Wheel/sdist | Both built | Both built; no raw discussion snapshots or additional model checkpoints included. |
| Installed package | Existing wheel import/CLI test passed | Wheel built/installed into a temporary target, imports/entry point executed outside checkout using `python -I`; new raw JSON ingestion preserved IDs through the installed CLI. |
| Offline reference demo | 7 and 4 evidence utterances | Same source identities and missing-model states; both JSON/Markdown reports generated. |
| Combined reference demo | Missing optional dependency in core-only environment; succeeded after extras install | With cached weights and extras, actual fitted clustering again assigned 7/7 and 4/4 utterances. |
| New unseen raw/live path | Not implemented | Raw JSON/JSONL tests, Python API, raw/canonical CLI, and direct archive CLI succeeded. |
| Trained clustering on unseen input | Not available through raw input | Actual model assigned 22/22 utterances; all assigned IDs and report quotations validated. |

The single skip in both final and baseline runs is `tests/integration/test_owner_components.py:22`: **Gia's PR #22 code is not installed**. No tests depend on a live Reddit or archive connection. Network responses/timeouts/HTTP failures are mocked in the new suite; download-disabling environment variables are set for the full suite.

During development, 75 initial ingestion cases passed, then the expanded suite passed 254 tests plus the existing skip. One subsequently added test assumed a fixed JSON decoder nesting cutoff; Python 3.12 accepted that depth and correctly rejected the unsupported non-conversation shape instead. The assumption was corrected without changing runtime behavior. The final expanded suite above passed. Its actual 1,200-level nested-tree normalization and 1,500-level flat reply-chain checks both pass. Historical/intermediate failures remain in the temporary logs rather than being relabeled successes.

## Reproducible validation commands

Run from the feature checkout. The commands below use a fresh temporary directory instead of the original developer's absolute paths; no discussion snapshot or trained bundle needs to be committed.

```bash
uv sync --locked
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --offline pytest -q -ra
uv run --offline ruff check src/discussion_intelligence tests/integration examples utils/reddit_scraper.py
uv run --offline ruff format --check src/discussion_intelligence tests/integration examples utils/reddit_scraper.py
uv build
uv run --offline python examples/end_to_end_demo.py
git diff --check

# These broad checks still report unrelated legacy files; do not claim they pass.
uv run --offline ruff check .
uv run --offline ruff format --check .

# Optional trained reference and unseen demonstrations, after installing extras.
uv sync --locked --extra embeddings --extra llm
export REDDIT_DEMO_DIR="$(uv run --no-sync --offline python -c 'import tempfile; print(tempfile.mkdtemp(prefix="reddit-demo-"))')"
# This snapshot step explicitly uses the network; subsequent --input runs are offline.
uv run --no-sync --offline python - <<'PY'
import json
import os
from pathlib import Path
from utils.reddit_scraper import fetch_single_thread

output = Path(os.environ["REDDIT_DEMO_DIR"])
raw = fetch_single_thread("1f613uc", limit=1000)
(output / "unseen-live-export.json").write_text(json.dumps(raw), encoding="utf-8")
print(output)
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync --offline python examples/combined_demo.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync --offline python examples/combined_demo.py \
  --input "$REDDIT_DEMO_DIR/unseen-live-export.json" --input-format reddit \
  --query 'game development time experience complexity'
```

The embedding model was already cached in this environment. Offline combined execution on another machine requires provisioning it first. The tracked trusted K-Means file is a repository artifact; it is not embedded in the wheel/sdist. Core installed-package analysis needs neither artifact nor optional dependency.

An additional reference evaluation was reproduced with:

```bash
uv run --no-sync --offline python examples/evaluate_retrieval.py --format json \
  --output "$REDDIT_DEMO_DIR/after-retrieval-evaluation.json"
```

It matches committed JSON results: macro Recall@1/2/3 **0.7291666667 / 0.8333333333 / 0.875** on eight positive queries; abstention **0.5** on two no-answer queries. The judgments are agent-drafted, source-inspected reference diagnostics pending human review, not an independent held-out benchmark. No unseen-thread retrieval effectiveness metric is claimed from citation integrity.

## Real unseen discussion

Source: [r/learnpython — Could i make a game in 2 years?](https://www.reddit.com/r/learnpython/comments/1f613uc/could_i_make_a_game_in_2_years/), archived submission `1f613uc`, outside the two tracked references. The discussion includes questions and different recommendations about scope, tools and time, with nested exchanges. It was obtained from the public archive, not invented or relabeled reference data.

Both `fetch_single_thread(..., limit=1000)` and the CLI `--reddit https://redd.it/1f613uc` succeeded through the implemented fixed endpoints. A verified platform CA bundle was explicitly configured for the original live runs. On another machine use its configured trust store; the portable command is:

```bash
uv run --no-sync --offline discussion-intelligence \
  --reddit 'https://redd.it/1f613uc' --format json \
  --output "$REDDIT_DEMO_DIR/unseen-cli-live-report.json"
```

The initial host `python3` urllib probe failed local certificate verification; another early probe returned HTTP 403. curl could access the public endpoints. The final toolkit requests succeeded with its descriptive application User-Agent and a verified platform CA bundle. TLS verification and access restrictions were not disabled; permanent 403 responses stop retries. If local CA discovery fails, configure `SSL_CERT_FILE` to a trusted CA bundle supplied by that environment; do not disable certificate verification.

| Observed property | Result |
|---|---|
| Normalized thread | `reddit:t3_1f613uc` |
| Content/participants | 1 submission + 21 comments, 13 source participants |
| Maximum canonical depth | 5 |
| Archived/observed comment count | 21 / 21 |
| Structural repairs / collapsed nodes | 0 / 0 |
| Completeness | `unknown`: matching counts do not prove archive completeness |
| Default report | 22 usable evidence utterances, 8 selected excerpts for the documented top-k 8 query |
| Trained report | 22/22 assigned, cluster 8: 16 utterances; cluster 9: 6; default top-k 5 selected excerpts |
| Evidence integrity | Every ingested ID, original comment text, explicit parent, computed depth and timestamp checked against the returned raw records; all supplied evidence links checked; every cited quotation checked against original normalized text |
| CLI/API agreement | Raw JSON CLI JSON equals Python API JSON; canonical compatibility CLI Markdown reproduces the same report |

The real JSONL path is covered by deterministic fixtures; the live archive snapshot was stored as JSON. No live success is inferred from mocks.

| Component | Actual unseen-demo availability |
|---|---|
| TF-IDF evidence retrieval | Available |
| Deterministic extractive synthesis | Available |
| Franceli fitted topic clustering | Available in the combined run, numeric experimental IDs |
| Embedding retrieval | Unavailable: encoder was used for clustering only |
| Discourse inference | Unavailable: no actual fitted classifier/vectorizer bundle supplied |
| Conversation civility | Unavailable: Gia code/export not integrated |
| Live Gemini | Not attempted: no `GEMINI_API_KEY`; mocked full-pipeline tests pass |

Markdown was inspected. Real source links, thread context and component states are readable, but the current renderer repeats summary excerpts in sections and prints all evidence. Some 400-character excerpts end mid-sentence. Gia's pending #32 addresses presentation/ellipsis/repetition; numeric theme names and human usefulness review remain separate gaps. No renderer or model implementation was rewritten to conceal them.

## Generated artifacts and logs

All session data/reports/logs are **temporary local outputs**, outside Git (may be cleared by the OS). Reproduction above writes to `$REDDIT_DEMO_DIR`; the original session used its own temporary output directory. Filenames are:

- `unseen-live-export.json`: actual raw API snapshot, about 72 KiB.
- `unseen-canonical.json`: normalized canonical conversation.
- `unseen-report.json`, `unseen-report.md`: actual default pipeline reports, top-k 8.
- `unseen-trained-report.json`, `unseen-trained-report.md`: actual fitted clustering reports copied from the combined demo's temporary directory.
- `unseen-cli-report.json`, `unseen-cli-canonical-report.md`, `unseen-cli-live-report.json`: raw/canonical/live CLI validation outputs.
- `unseen-validation.json`: structural/source/quotation validation and default component availability.
- `baseline-tests.log`, `baseline-*.log`, `after-*.log`, `final-tests-corrected.log`, `final-*.log`: executed-check output, including historical/intermediate failures and repository-wide legacy lint output.

The combined demo prints a fresh output directory at runtime. That location varies by machine and is not a required input path.

This demonstrates ingestion, source integrity, component execution and package behavior. It does not establish production readiness, factual truth, independent annotation quality, calibrated civility, accurate discourse predictions, useful theme names or a successful live LLM run. Remaining work and contributor responsibilities are in the [prioritized audit plan](final-readiness-audit.md).

## Publication and combined integration follow-up

[Ingestion PR #34](https://github.com/Break-Through-Tech/Market-Research-1A-discussion-intelligence-toolkit/pull/34) was opened against main from implementation commit `40080e6`. Its initial push and PR Actions matrices passed Python 3.11–3.13. No ingestion-related CI failure needed repair. The connected GitHub app could not create the PR (403 permission error); the already authenticated GitHub CLI created it successfully.

Gia's December 5 heads were reviewed: quality #22 `fbf8cb8` (including lightweight serialization `afd9f69`) and reports #32 `2b3f211`. Both targeted main and passed their own three-version CI. A **separate local integration worktree**, commit `4f5e464`, combined the exact owner heads with ingestion; **283 passed, no skips, one existing constant-input Spearman warning** (32.17 s). Scoped lint/format, wheel/sdist, installed-wheel regression and the offline reference demo passed. Owner quality and renderer source remained byte-for-byte unchanged. The only integration conflict was README status rows; both contributors' updates were preserved.

During this work another actor merged #22 and #32, advancing main to `6770c48`. This agent did not merge those PRs or close issues. The feature branch safely merged that main locally (history preserved, no force push), then reran the suite: **283 passed, no skips, the same warning** (16.01 s). Source/model/test content matches the separately validated integration tree. Current PR checks remain visible on #34; earlier 255/1-skip counts above are historical ingestion-only results.

### Actual fitted civility export

No prebuilt civility bundle was available in Git. The documented export workflow was reproduced using Gia's **unchanged** `EmbeddingScorer` and official-split loader. The public CGA-CMV corpus downloaded through ConvoKit into temporary storage. The first attempt with the platform CA bundle failed certificate verification; using the locked environment's certifi CA bundle succeeded, with verification enabled. The existing cached MiniLM encoder was used on CPU (four Torch threads); MPNet was not downloaded or executed in this session.

| Measured property | Result |
|---|---|
| Encoder / regularization | `sentence-transformers/all-MiniLM-L6-v2`, C = 0.0003 (owner-selected configuration; no new tuning) |
| Actual filtered train/dev/test conversations | 4,089 / 1,367 / 1,364 |
| Leakage checks | Passed; final outcomes excluded, official pair-preserving splits retained |
| Measured test ROC-AUC | **0.6472544719642243**, matching Gia's committed MiniLM result |
| Export | **23,117 bytes**, SHA-256 `b06c082c29745b4fe6730c16bf5b1a41011ab1977c755bc2e01224248639cc57` |
| Export contents | Fitted scaler/LR and encoder settings; no serialized encoder or cached vectors |
| Reload | Our freshly generated trusted artifact loaded through `load_trusted_bundle`; encoder/cache initially empty and cache writes disabled |
| Unseen discussion P(civil) | **0.6231441497802734**, conversation-level, from 22 observed utterances |
| Actual-model validation runtime | About 130.5 s after imports, using cached encoder weights |

This reproduces an actual **local export**, not a permanent owner-approved/versioned model release. The model is trained on CMV civility and its cross-subreddit probability is not an accuracy or calibration guarantee. Per-comment argument-quality fields remain empty. The measured AUC belongs to the official CGA-CMV test split, not the unseen Reddit thread. MPNet's published 0.664 remains owner-reported historical evidence here.

### Embedding retrieval and renderer compatibility

A bundle containing only `civility_model` does **not** automatically connect its embedder to retrieval. This was verified: quality was available, embeddings unavailable, and retrieval remained TF-IDF. `examples/combined_demo.py` also does not supply a quality scorer by default.

The existing public injection interface was then exercised explicitly:

```python
components = load_trusted_bundle(trusted_bundle_path)
components["embedder"] = components["quality_scorer"].model.embedder
components["clusterer"] = SemanticTopicClusterer(
    components["embedder"].model,
    trusted_repository_kmeans_model,
    normalize_embeddings=True,
)
report = analyze(
    conversation, query="game development time experience complexity", top_k=8, **components
)
```

Use the imports and training recipe in [Gia's scorer guide](quality-scoring.md#using-the-scorer-in-the-pipeline), and the existing trusted clustering loading code in `examples/combined_demo.py`. The variables above represent a freshly exported trusted bundle, validated canonical conversation and the repository-owned fitted K-Means object; no untrusted deserialization is implied. A bundle may also explicitly supply the existing `embedder` key. There is no automatic default/model-choice change in this PR.

The unseen combined run reported **quality, clustering, embeddings and retrieval available**, 22/22 topic assignments and eight selected excerpts. The reloaded MiniLM encoder object was reused for scoring, clustering and retrieval. Gia's `embed()` cache is reused by scoring/retrieval; the existing clusterer still calls `encode()` directly and can encode the texts again. No shared-cache architecture was added.

The built combined wheel was also installed into an isolated temporary target and imported using `python -I`, with the import location asserted. Its real CLI ingested the unseen raw export and loaded our actual trusted civility bundle, reproducing P(civil) 0.6231441497802734 and the improved Markdown layout. This validates the installed owner modules as well as source execution; the bundle remains external to the wheel.

Gia's improved Markdown showed 13 participants, two numeric themes, 0.62 civility, linked key points without repeating their theme quotations, explicit clipping ellipses and compact source evidence. JSON quotations/source IDs/text/URLs were checked against the canonical source. Discourse stayed unavailable and synthesis stayed deterministic/extractive; Franceli's discourse/topic-name work and Aisha's live validation were not duplicated.

Temporary outputs from this follow-up (outside Git) are `minilm-civility.joblib`, `actual-model-results.json` (versions, source hashes and provenance), `unseen-quality-only.json/.md`, and `unseen-combined.json/.md`. The corpus, encoder cache and reports are not included in the branch. Reproduction uses `uv sync --locked --extra corpora --extra embeddings`, then the owner recipe with `uv run --no-sync` to reuse that installed environment. Python 3.12.15, sentence-transformers 5.7.0, scikit-learn 1.9.1, NumPy 2.5.4, Torch 2.15.0 and ConvoKit 4.1.2 were used.

Remaining handoffs: owner-approved fitted bundle/versioned encoder provenance and MiniLM-versus-MPNet choice; Franceli's actual discourse and readable topics; Aisha's live Gemini results; independent retrieval/report usefulness and cross-domain calibration review. Since #22/#32 are already merged, recommended next review is #34 against latest main, followed by those owner integrations and final release checks. This agent did not merge #34 or alter issue state.

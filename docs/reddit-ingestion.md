# Reddit discussion ingestion

Sonia Tyburczy's Arctic Shift scraper remains in `utils/reddit_scraper.py`, with its bulk `fetch_and_save_threads()` entry point and `{post, comments}` JSONL format preserved. December integration adds bounded single-thread retrieval and a canonical adapter. No analysis-stage schema, classifier, quality scorer, renderer or synthesis provider is replaced.

## Install and supported inputs

```bash
uv sync --locked
```

Core dependencies suffice for local exports and direct archive retrieval. HTTP uses the Python standard library. The existing `reddit` extra supports the separate pandas/parquet connector; it is not required here. The optional `embeddings`/`llm` extras are needed only when those existing models/providers are used.

`load_conversations(path, input_format="auto")` and the CLI accept:

| Format | Shape |
|---|---|
| `reference` | Existing Coarse Discourse reference JSONL objects (`source`, `conversation_id`, `utterances`). Gold annotations remain metadata. |
| `canonical` | Existing serialized `artifacts.schema.Conversation` objects. `--canonical` remains a compatibility alias. |
| `reddit` | Sonia's raw `{"post": {...}, "comments": [...]}` export, as one JSON object, a JSON array of threads, or one thread per JSONL line. |
| `auto` (default) | Detects the above from their documented object keys/source marker, then validates the selected format. |

Canonical/reference objects can also be supplied as a JSON array. Mixed formats are detected per record under `auto`; repeated conversation IDs are rejected. JSONL blank lines and a UTF-8 BOM are accepted. Arbitrary Reddit listings, CSV, parquet, API error envelopes, and comments without a submission are not raw-thread exports.

The raw comment tree accepts the actual Arctic Shift shape: `{"kind":"t1","data":{...,"replies":{"kind":"Listing","data":{"children":[...]}}}}`. Empty replies can be `""`, null, or an empty list. Plain comment dictionaries with reply arrays or a flat list retaining explicit `parent_id` are also supported. `kind: more` entries are recorded as collapsed IDs, never turned into invented utterances.

```bash
uv run --offline discussion-intelligence --input /path/to/export.jsonl \
  --input-format reddit --conversation-index 0 --query 'game development time' \
  --top-k 8 --format json --output /tmp/report.json
uv run --offline discussion-intelligence --input /path/to/export.jsonl \
  --input-format reddit --conversation-index 0 --query 'game development time' \
  --top-k 8 --format markdown --output /tmp/report.md

# Existing workflows remain valid.
uv run --offline discussion-intelligence --input data/coarse-discourse-reference-sample.jsonl
uv run --offline discussion-intelligence --input /path/to/canonical.json --canonical
```

The CLI analyzes one record selected by zero-based `--conversation-index` (default 0). The Python loader returns all conversations; the combined demo analyzes all supplied records. Unsupported input, malformed records and out-of-range indices produce errors, rather than silently dropping records.

## Direct archive retrieval

```bash
uv run --offline discussion-intelligence --reddit 1f613uc --format json --output /tmp/live-report.json
uv run --offline discussion-intelligence \
  --reddit 'https://www.reddit.com/r/learnpython/comments/1f613uc/could_i_make_a_game_in_2_years/' \
  --format markdown --output /tmp/live-report.md
```

`--input` and `--reddit` are mutually exclusive. `--reddit` accepts a bare base36 ID, `t3_` fullname, an ordinary Reddit `/comments/` URL (including old/np/m/www variants), or a `redd.it` short URL. Comment permalinks select their containing submission. Share-link `/s/` redirects and arbitrary hosts, schemes, credentials or ports are rejected. The supplied URL is parsed only; requests go to the fixed Arctic Shift endpoints. `--canonical`/reference format cannot be combined with retrieval.

**uv's `--offline` only disables dependency resolution network access. `--reddit` explicitly requests network IO.** Reuse `--input` snapshots for fully offline repeatability.

Endpoints were checked against the [upstream API documentation](https://github.com/ArthurHeitmann/arctic_shift/blob/master/api/README.md): `/api/posts/ids?ids=<id>` retrieves the submission; `/api/comments/tree` uses `link_id`, `limit`, `start_breadth` and `start_depth`. The documented tree can contain collapsed `more` nodes. The archive is a community mirror, with no uptime/completeness guarantee. This path does not use a paid API or bypass Reddit/archive access restrictions.

Requests verify TLS, reject HTTP redirects, wait at least 0.5 seconds before each attempt, default to 15-second socket timeouts, and allow at most two retries after the initial attempt. Only timeouts/network errors and selected transient HTTP codes are retried. Long or unparsed `Retry-After` instructions stop retrying; 403/404 errors are surfaced. Responses are limited to 16 MiB. `fetch_single_thread(..., limit=1000, timeout=15, retries=2)` exposes bounded Python options (maximum 25,000 tree nodes, timeout 30 seconds). There is no automatic recursive expansion or unlimited pagination.

If retrieval fails, use an already available legitimate raw export. Archive failure does not disable local ingestion. A successful archive response does not guarantee current Reddit availability or a complete historical discussion. Collapsed entries, mismatching archived comment counts, and structural repairs produce `archive_completeness="incomplete"`; otherwise it stays `"unknown"`. The CLI prints incomplete-archive warnings to stderr.

## Metadata and normalization policies

- Canonical IDs use `reddit:t3_<submission>` and `reddit:t1_<comment>`. `source_id` retains the exact supplied `id` (bare or prefixed); metadata also records the normalized `source_fullname`. Authors remain source handles referenced through canonical Speakers, not predicted identities.
- Submission title and selftext are retained separately in root metadata and combined with a blank line for root text. Comment text is preserved verbatim, including Markdown. Analysis uses the existing conservative whitespace policy; quotations match that documented normalized evidence text.
- Available integer scores remain source scores, not quality labels. No discourse predictions, quality scores, missing votes, or model metrics are invented.
- `created_utc` accepts finite, representable Unix numeric values/strings. Missing values use the existing UTC epoch sentinel with `timestamp_missing`; report evidence dates are null. Invalid supplied timestamps fail.
- Missing authors share `reddit:unknown-author` and set `speaker_missing`; this does not claim distinct participants or account deletion. Explicit `[deleted]` authors are marked deleted Speakers but their surviving text remains usable.
- Deleted/removed/empty content remains in the tree. Deleted/removed body markers are flagged and excluded from evidence. An explicitly removed submission body conservatively excludes the combined root from evidence, retaining its original title/selftext as source metadata.
- Explicit parent fullnames take precedence over listing position. Missing parent fields are inferred from the enclosing tree (top-level defaults to submission), with `parent_inferred_from_tree` and conversation repair records. Parents absent from the export are attached to root using the established orphan policy; original `source_parent_id` and `orphan_reparented` remain identifiable. These are structural repairs, not recovered original relationships.
- Canonical depth is computed iteratively from the resulting tree; supplied `depth` stays in metadata. No recursion is used for normalization/traversal. Duplicate normalized IDs, cycles/self-links, foreign submission IDs, malformed fields/listings, and invalid parent-ID syntax fail explicitly.
- Supplied Reddit evidence permalinks are normalized from relative paths to HTTPS and checked against the actual thread/comment ID. Missing or mismatched links stay absent; outbound article URLs are retained as `original_url`, never substituted as evidence permalinks. No comment link is constructed from an ID alone.
- `subreddit`, original URLs/permalinks, source timestamp/depth/name fields, root title/selftext, collapse details and archive counts remain metadata where supplied. Canonical schema v1 is unchanged.

File loading is capped at 16 MiB and 100 conversations; each raw thread permits at most 25,000 comment/tree nodes. Inputs beyond the standard JSON decoder nesting limit fail clearly; flat parent-preserving exports support very deep chains (1,500 levels tested). Split oversized archives into smaller source-preserving exports rather than silently truncating them.

## Python snapshots and trained demonstration

```python
import json
import tempfile
from pathlib import Path
from utils.reddit_scraper import fetch_single_thread
from discussion_intelligence import adapt_reddit_thread, load_conversations, analyze

# This call needs network access. Store the original response for offline reuse.
output = Path(tempfile.mkdtemp(prefix="reddit-demo-"))
raw = fetch_single_thread("1f613uc", limit=1000)
(output / "thread-export.json").write_text(json.dumps(raw), encoding="utf-8")

conversation = load_conversations(output / "thread-export.json")[0]
# Equivalent for an existing dictionary: adapt_reddit_thread(raw)
(output / "thread-canonical.json").write_text(
    conversation.model_dump_json(indent=2), encoding="utf-8"
)
report = analyze(conversation, query="game development time", top_k=8)
(output / "thread-report.json").write_text(report.to_json(), encoding="utf-8")
(output / "thread-report.md").write_text(report.to_markdown(), encoding="utf-8")
print(output)
```

Use the repository's existing, trusted Franceli model in the combined demo:

```bash
uv sync --locked --extra embeddings --extra llm
uv run --extra embeddings --extra llm python examples/combined_demo.py \
  --input /path/to/thread-export.json --input-format reddit --query 'game development time'
# Alternatively: --reddit 1f613uc. --canonical still accepts a canonical JSON file.
```

The demo prints its temporary report directory. Initial MiniLM provisioning needs a model download; with weights cached, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync --offline ...` exercises the cached path. Joblib is used only for the existing trusted contributor artifact, never for Reddit exports. No new artifact is serialized from public input.

`--gemini` reuses Aisha's provider and requires separately configured API access; keys must not be committed. Without a classifier/scorer/provider, the reports explicitly show missing discourse/civility and extractive synthesis. Trained clustering returns experimental numeric IDs, not invented human theme names. See [actual validation](reddit-ingestion-validation.md) and [remaining owner integrations](final-readiness-audit.md).

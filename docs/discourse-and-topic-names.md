# Discourse classifier export and readable topic names

## Discourse classifier

```bash
uv sync --locked
uv run --with convokit python -c "from convokit import download; download('reddit-coarse-discourse-corpus')"
uv run python -m utils.modeling_data.build
uv run python -m scripts.export_discourse_classifier
uv run discussion-intelligence --input data/coarse-discourse-reference-sample.jsonl \
  --trusted-bundle artifacts/discourse/discourse_bundle.joblib --format markdown
```

The script prints test accuracy and macro F1. Compare them with the earlier
0.5604 / 0.4214 before sharing the bundle. `*.joblib` is gitignored, so the
bundle is not committed. Only load bundles you trust.

## Topic names

`artifacts/topic_clustering/semantic/models/topic_names.json` maps the 16
cluster IDs to readable names. They were drafted from each cluster's top terms
and one example comment, so review them against more comments. Names starting
with "Mixed" mark clusters without a clear subject. If the model is refitted,
the IDs change and the names must be redone. `scripts/name_topics.py` can draft
keyword names for a new model.

`examples/combined_demo.py` uses the file when present. Names must be unique
and cover every cluster.

## Verification

Automated tests use synthetic data. Check the full-corpus export scores by
running the export command above.

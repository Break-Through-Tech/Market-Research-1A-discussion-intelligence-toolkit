"""Draft readable names for the committed semantic clusters from their top terms.

Uses the saved model without refitting it. Review and edit the JSON by hand:
keyword drafts are a starting point, not validated topic names. Needs the
prepared training split and the `embeddings` extra.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

MODELS = Path("artifacts/topic_clustering/semantic/models")
STOP_WORDS = sorted(ENGLISH_STOP_WORDS | {"http", "https", "www", "com", "just", "like", "don"})


def draft_names(texts, assignments, n_clusters, top_n=3):
    vectorizer = TfidfVectorizer(stop_words=STOP_WORDS, sublinear_tf=True, max_features=12000)
    matrix = vectorizer.fit_transform(texts)
    terms = vectorizer.get_feature_names_out()
    assignments = np.asarray(assignments)
    names = {}
    for topic in range(n_clusters):
        rows = np.flatnonzero(assignments == topic)
        if not len(rows):
            names[str(topic)] = f"Unnamed topic {topic}"
            continue
        mean = np.asarray(matrix[rows].mean(axis=0)).ravel()
        top = [terms[i] for i in mean.argsort()[::-1][:top_n] if mean[i] > 0]
        names[str(topic)] = " / ".join(top) or f"Unnamed topic {topic}"
    # Names must be unique so separate clusters never merge in a report.
    for key, name in names.items():
        if list(names.values()).count(name) > 1:
            names[key] = f"{name} ({key})"
    return names


def main():
    from sentence_transformers import SentenceTransformer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/coarse_discourse/train.jsonl")
    )
    parser.add_argument("--output", type=Path, default=MODELS / "topic_names.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} exists; not overwriting reviewed names")
    with args.data.open(encoding="utf-8") as file:
        texts = [json.loads(line)["text"] for line in file]
    texts = [t for t in texts if len(t.strip()) >= 25]
    rng = np.random.default_rng(42)
    texts = [texts[i] for i in rng.choice(len(texts), min(12000, len(texts)), replace=False)]
    metadata = json.loads((MODELS / "model_metadata.json").read_text())
    model = joblib.load(MODELS / "semantic_kmeans.joblib")
    embeddings = SentenceTransformer(metadata["embedding_model"], device="cpu").encode(
        texts, normalize_embeddings=metadata["normalize_embeddings"], convert_to_numpy=True
    )
    names = draft_names(texts, model.predict(embeddings), model.n_clusters)
    args.output.write_text(json.dumps(names, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}; review every name before committing.")


if __name__ == "__main__":
    main()

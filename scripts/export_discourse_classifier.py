"""Fit the selected discourse classifier and export it as a trusted bundle.

Configuration matches experiments/franceli/heldout_test_evaluation.py: separate
target/parent TF-IDF (10,000 features each) and logistic regression with 50%
interpolated class weights. Build the splits first:
    python -m utils.modeling_data.build
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from utils.modeling_data.build import load_prepared_splits


def parent_text(example):
    value = example.metadata.get("parent_text")
    return value.strip() if isinstance(value, str) else ""


def fit_bundle(train):
    labels = np.array([e.label for e in train])
    classes = np.unique(labels)
    balanced = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    weights = {c: 1.0 + 0.5 * (float(w) - 1.0) for c, w in zip(classes, balanced)}
    target = TfidfVectorizer(max_features=10000)
    parent = TfidfVectorizer(max_features=10000)
    features = hstack(
        [
            target.fit_transform([e.text for e in train]),
            parent.fit_transform([parent_text(e) for e in train]),
        ],
        format="csr",
    )
    model = LogisticRegression(max_iter=1000, class_weight=weights)
    model.fit(features, labels)
    return {"context_model": model, "target_vectorizer": target, "parent_vectorizer": parent}


def evaluate(bundle, examples):
    features = hstack(
        [
            bundle["target_vectorizer"].transform([e.text for e in examples]),
            bundle["parent_vectorizer"].transform([parent_text(e) for e in examples]),
        ],
        format="csr",
    )
    truth = [e.label for e in examples]
    predicted = bundle["context_model"].predict(features)
    return {
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, average="macro"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/discourse/discourse_bundle.joblib")
    )
    args = parser.parse_args()
    splits = load_prepared_splits()
    bundle = fit_bundle(splits.train)
    scores = evaluate(bundle, splits.test)
    print(f"Test accuracy {scores['accuracy']:.4f}, macro F1 {scores['macro_f1']:.4f}")
    print("Previously reported: accuracy 0.5604, macro F1 0.4214")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output, compress=3)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

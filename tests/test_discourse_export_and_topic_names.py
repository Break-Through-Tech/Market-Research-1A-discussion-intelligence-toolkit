"""Synthetic interface checks; not measurements of model quality."""

from types import SimpleNamespace

import joblib
import numpy as np
import pytest

from discussion_intelligence import analyze
from discussion_intelligence.bundles import load_trusted_bundle
from discussion_intelligence.sample import load_reference_conversations
from discussion_intelligence.topic_clustering import SemanticTopicClusterer
from scripts.export_discourse_classifier import fit_bundle
from scripts.name_topics import draft_names


def example(text, label, parent):
    return SimpleNamespace(text=text, label=label, metadata={"parent_text": parent})


def conversation():
    return load_reference_conversations("data/coarse-discourse-reference-sample.jsonl")[0]


class Encoder:
    def encode(self, texts, **kwargs):
        return np.zeros((len(texts), 2))


class Model:
    n_clusters = 2

    def predict(self, embeddings):
        return np.zeros(len(embeddings), dtype=int)


def test_exported_bundle_round_trips_through_pipeline(tmp_path):
    train = [
        example("which drive should I buy", "question", ""),
        example("buy the solid state drive", "answer", "which drive should I buy"),
    ] * 3
    path = tmp_path / "bundle.joblib"
    joblib.dump(fit_bundle(train), path)
    report = analyze(conversation(), classifier=load_trusted_bundle(path)["classifier"])
    assert report.components["discourse"].state == "available"
    labels = {e.discourse_act for e in report.evidence.values()}
    assert labels <= {"question", "answer"}


def test_readable_names_reach_assignments_and_headings():
    clusterer = SemanticTopicClusterer(
        Encoder(), Model(), topic_names={"0": "PC hardware", "1": "Gaming"}
    )
    report = analyze(conversation(), clusterer=clusterer)
    assert set(report.topic_assignments.values()) == {"PC hardware"}
    assert "Topic: PC hardware" in {s.heading for s in report.sections}
    assert "### Theme PC hardware (" in report.to_markdown()


@pytest.mark.parametrize("names", [{0: "a"}, {0: "a", 1: "a"}, {0: "a", 1: " "}])
def test_invalid_names_are_rejected(names):
    with pytest.raises(ValueError):
        SemanticTopicClusterer(Encoder(), Model(), topic_names=names)


def test_draft_names_are_unique_and_cover_empty_clusters():
    names = draft_names(["raid drive", "raid drive"], [0, 1], 3)
    assert len(set(names.values())) == 3
    assert names["2"] == "Unnamed topic 2"

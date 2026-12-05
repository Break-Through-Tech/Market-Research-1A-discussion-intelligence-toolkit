"""Offline configuration/grounding tests. Synthetic objects do not establish model quality."""

import json
import runpy
from pathlib import Path

import joblib
import numpy as np
import pytest

from discussion_intelligence import analyze, load_conversations
from discussion_intelligence.cli import main
from discussion_intelligence.report_evaluation import audit_report, write_human_worksheets
from discussion_intelligence.retrieval_evaluation import RetrievalJudgments
from discussion_intelligence.runtime import prepare_runtime, sha256
from utils.quality.scorers import ConstantScorer

SAMPLE = Path(__file__).resolve().parents[2] / "data/coarse-discourse-reference-sample.jsonl"


class SyntheticCluster:
    n_clusters = 16
    n_features_in_ = 384

    def predict(self, vectors):
        return np.zeros(len(vectors), dtype=int)


class SyntheticEncoder:
    def __init__(self, model_name, **kwargs):
        self.model_name = model_name

    @property
    def model(self):
        return self

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 384))

    def embed(self, texts):
        return self.encode(texts)


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    import utils.quality.embeddings as owner

    monkeypatch.setattr(owner, "SentenceTransformerEmbedder", SyntheticEncoder)
    scorer = ConstantScorer().fit([["synthetic civil"], ["synthetic derailed"]], [1, 0])
    bundle = tmp_path / "bundle.joblib"
    joblib.dump({"civility_model": scorer}, bundle)
    model = tmp_path / "clusters.joblib"
    joblib.dump(SyntheticCluster(), model)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "embedding_model": "synthetic/test",
                "selected_k": 16,
                "embedding_dimensions": 384,
                "normalize_embeddings": True,
            }
        )
    )
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    for name in ("config.json", "modules.json", "model.safetensors"):
        (encoder / name).write_text("synthetic unit fixture, not real weights")
    record = {
        "manifest_version": "1",
        "bundle": {"path": bundle.name, "sha256": sha256(bundle)},
        "encoder": {
            "path": "encoder",
            "model_id": "synthetic/test",
            "revision": "a" * 40,
            "files": {p.name: sha256(p) for p in encoder.iterdir()},
        },
        "clustering": {
            "artifact": {"path": model.name, "sha256": sha256(model)},
            "metadata": {"path": metadata.name, "sha256": sha256(metadata)},
        },
        "provenance": {"test_only": True},
    }
    path = tmp_path / "models.json"
    path.write_text(json.dumps(record))
    return path, record


def test_full_configuration_reuses_owner_protocols(manifest):
    path, _ = manifest
    runtime = prepare_runtime(trusted_models=path, retrieval="semantic")
    report = runtime.apply(analyze(load_conversations(SAMPLE)[0], **runtime.components))
    assert not runtime.statuses
    assert all(
        report.components[k].state == "available" for k in ("quality", "clustering", "embeddings")
    )
    assert report.conversation_quality.value == 0.5  # Explicitly synthetic fit.
    assert set(report.topic_assignments.values()) == {"0"}
    assert audit_report(load_conversations(SAMPLE)[0], report)["all_source_checks_passed"]


def add_discourse_and_names(path, data):
    from types import SimpleNamespace

    from scripts.export_discourse_classifier import fit_bundle

    train = [
        SimpleNamespace(text="which drive should I buy", label="question", metadata={}),
        SimpleNamespace(
            text="buy the solid state drive",
            label="answer",
            metadata={"parent_text": "which drive should I buy"},
        ),
    ] * 3
    bundle = path.parent / "bundle.joblib"
    objects = joblib.load(bundle)
    objects.update(fit_bundle(train))
    joblib.dump(objects, bundle)
    data["bundle"]["sha256"] = sha256(bundle)
    names = path.parent / "names.json"
    names.write_text(
        json.dumps({str(i): f"Matériel informatique {i}" for i in range(16)}, ensure_ascii=False),
        encoding="utf-8",
    )
    data["clustering"]["topic_names"] = {"path": names.name, "sha256": sha256(names)}
    path.write_text(json.dumps(data))


def test_combined_owner_bundle_and_names_use_existing_adapters(manifest):
    path, data = manifest
    add_discourse_and_names(path, data)
    runtime = prepare_runtime(trusted_models=path, retrieval="semantic")
    classifier = runtime.components["classifier"]
    assert classifier.model.n_features_in_ == (
        len(classifier.target_vectorizer.vocabulary_)
        + len(classifier.parent_vectorizer.vocabulary_)
    )
    conversation = load_conversations(SAMPLE)[0]
    report = runtime.apply(analyze(conversation, **runtime.components))
    assert not runtime.statuses
    assert all(e.discourse_act in {"question", "answer"} for e in report.evidence.values())
    assert report.components["quality"].state == "available"
    assert set(report.topic_assignments.values()) == {"Matériel informatique 0"}
    assert "Theme Matériel informatique 0" in report.to_markdown()
    assert audit_report(conversation, report)["all_source_checks_passed"]


@pytest.mark.parametrize("case", ["missing", "tamper", "incomplete", "outside"])
def test_invalid_topic_names_fail_clustering_but_preserve_other_components(manifest, case):
    path, data = manifest
    add_discourse_and_names(path, data)
    names = path.parent / "names.json"
    if case == "missing":
        names.unlink()
    elif case == "tamper":
        names.write_text("{}")
    elif case == "incomplete":
        names.write_text('{"0":"only one cluster"}')
        data["clustering"]["topic_names"]["sha256"] = sha256(names)
    else:
        data["clustering"]["topic_names"]["path"] = "../names.json"
    path.write_text(json.dumps(data))
    runtime = prepare_runtime(trusted_models=path, retrieval="semantic")
    report = runtime.apply(analyze(load_conversations(SAMPLE)[0], **runtime.components))
    assert report.components["clustering"].state in {"failed", "unavailable"}
    assert report.components["quality"].state == report.components["discourse"].state == "available"
    assert report.components["retrieval"].state == "available"
    assert not report.topic_assignments


@pytest.mark.parametrize("missing", ["target_vectorizer", "parent_vectorizer"])
def test_incomplete_context_bundle_falls_back_clearly(manifest, missing):
    path, data = manifest
    add_discourse_and_names(path, data)
    bundle = path.parent / "bundle.joblib"
    objects = joblib.load(bundle)
    del objects[missing]
    joblib.dump(objects, bundle)
    data["bundle"]["sha256"] = sha256(bundle)
    path.write_text(json.dumps(data))
    runtime = prepare_runtime(trusted_models=path)
    report = runtime.apply(analyze(load_conversations(SAMPLE)[0], **runtime.components))
    assert report.components["discourse"].state == "failed"
    assert "requires context_model" in report.components["discourse"].detail
    assert report.summary and report.to_markdown()


def test_output_directory_receipt_and_preservation(tmp_path, manifest):
    path, _ = manifest
    output = tmp_path / "run"
    args = [
        "--input",
        str(SAMPLE),
        "--trusted-models",
        str(path),
        "--retrieval",
        "semantic",
        "--output-dir",
        str(output),
    ]
    assert main(args) == 0
    receipt = json.loads((output / "run.json").read_text())
    assert receipt["canonical_sha256"] == sha256(output / "conversation.json")
    assert receipt["model_provenance"]["manifest_sha256"] == sha256(path)
    assert receipt["toolkit_code_sha256"]["cli"] == sha256(
        SAMPLE.parents[1] / "src/discussion_intelligence/cli.py"
    )
    assert receipt["environment"]["packages"]["numpy"]
    assert "## At a glance" in (output / "report.md").read_text()
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    with pytest.raises(SystemExit):
        main(args)
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}


@pytest.mark.parametrize(
    "case",
    [
        "bundle-missing",
        "bundle-tamper",
        "encoder-missing",
        "encoder-tamper",
        "metadata-tamper",
        "model-missing",
        "model-corrupt",
        "version",
    ],
)
def test_missing_and_failed_components_fall_back_explicitly(manifest, case):
    path, data = manifest
    if case == "bundle-missing":
        (path.parent / "bundle.joblib").unlink()
    elif case == "bundle-tamper":
        (path.parent / "bundle.joblib").write_bytes(b"changed")
    elif case == "encoder-missing":
        data["encoder"]["path"] = "absent"
    elif case == "encoder-tamper":
        (path.parent / "encoder/config.json").write_text("changed")
    elif case == "metadata-tamper":
        (path.parent / "metadata.json").write_text("{}")
    elif case == "model-missing":
        (path.parent / "clusters.joblib").unlink()
    elif case == "model-corrupt":
        model = path.parent / "clusters.joblib"
        model.write_bytes(b"")
        data["clustering"]["artifact"]["sha256"] = sha256(model)
    elif case == "version":
        data["versions"] = {"numpy": "not-the-installed-version"}
    path.write_text(json.dumps(data))
    runtime = prepare_runtime(trusted_models=path, retrieval="semantic")
    report = runtime.apply(analyze(load_conversations(SAMPLE)[0], **runtime.components))
    assert runtime.statuses
    assert report.summary and report.components["retrieval"].state == "available"
    assert any(s.state in {"unavailable", "failed"} for s in runtime.statuses.values())
    assert report.to_json() and report.to_markdown()


def test_checksums_and_path_containment_precede_deserialization(manifest, monkeypatch):
    path, data = manifest
    data["bundle"]["path"] = "../outside.joblib"
    path.write_text(json.dumps(data))
    calls = []
    monkeypatch.setattr(joblib, "load", lambda p: calls.append(p))
    data["clustering"] = None
    path.write_text(json.dumps(data))
    runtime = prepare_runtime(trusted_models=path)
    assert not calls
    assert runtime.statuses["quality"].state == "failed"


def test_missing_manifest_does_not_block_offline_cli(tmp_path, capsys):
    assert (
        main(
            [
                "--input",
                str(SAMPLE),
                "--trusted-models",
                str(tmp_path / "missing.json"),
                "--format",
                "json",
            ]
        )
        == 0
    )
    result = capsys.readouterr()
    assert "unavailable" in result.err
    assert json.loads(result.out)["components"]["quality"]["state"] == "unavailable"


def test_default_demo_requires_no_models_or_network(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Default demo must not deserialize models")

    monkeypatch.setattr(joblib, "load", forbidden)
    demo = runpy.run_path(str(SAMPLE.parents[1] / "examples/final_demo.py"))["demo"]
    assert demo(["--output-dir", str(tmp_path / "offline")]) == 0
    report = json.loads((tmp_path / "offline/report.json").read_text())
    assert report["components"]["quality"]["state"] == "unavailable"


@pytest.mark.parametrize(
    "payload",
    ['{"unknown":"field"}', "not json", json.dumps({"provenance": {"note": "x" * (1024 * 1024)}})],
)
def test_invalid_manifest_never_deserializes(tmp_path, monkeypatch, payload):
    path = tmp_path / "models.json"
    path.write_text(payload)
    monkeypatch.setattr(
        joblib, "load", lambda p: pytest.fail("Must validate manifest before loading")
    )
    with pytest.raises(ValueError):
        prepare_runtime(trusted_models=path)


def test_measured_provenance_cannot_be_overridden(manifest):
    path, data = manifest
    data["provenance"]["manifest_sha256"] = "spoofed"
    data["provenance"]["required_versions"] = "spoofed"
    path.write_text(json.dumps(data))
    runtime = prepare_runtime(trusted_models=path)
    assert runtime.provenance["manifest_sha256"] == sha256(path)
    assert runtime.provenance["required_versions"] == {}


def test_manifest_does_not_use_unverified_bundle_encoder(manifest):
    path, data = manifest
    bundle = path.parent / "bundle.joblib"
    joblib.dump({"embedder": SyntheticEncoder("remote/model")}, bundle)
    data["bundle"]["sha256"] = sha256(bundle)
    data["encoder"]["path"] = "missing"
    path.write_text(json.dumps(data))
    runtime = prepare_runtime(trusted_models=path, retrieval="semantic")
    assert runtime.components.get("embedder") is None
    assert runtime.statuses["embeddings"].state == "unavailable"


def test_semantic_without_model_is_visible_fallback(capsys):
    assert main(["--input", str(SAMPLE), "--retrieval", "semantic", "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["components"]["embeddings"]["state"] == "unavailable"
    assert "tfidf" in report["components"]["retrieval"]["detail"]


def test_llm_initialization_failure_redacts_exception(monkeypatch, capsys):
    import discussion_intelligence.llm_synthesis as owner

    def fail(**kwargs):
        raise RuntimeError("secret-token-must-not-appear")

    monkeypatch.setattr(owner, "create_gemini_provider", fail)
    assert main(["--input", str(SAMPLE), "--llm", "gemini", "--format", "json"]) == 0
    result = capsys.readouterr()
    assert "secret-token" not in result.out + result.err
    assert json.loads(result.out)["components"]["synthesis"]["state"] == "failed"


def test_llm_factory_receives_model_override_and_grounded_pipeline(monkeypatch, tmp_path):
    import discussion_intelligence.llm_synthesis as owner

    class MockProvider:
        def synthesize(self, evidence, query):
            return {
                "points": [{"text": evidence[0].text_clean[:30], "evidence_ids": [evidence[0].id]}]
            }

    requested = []
    monkeypatch.setattr(
        owner, "create_openai_provider", lambda **kw: requested.append(kw) or MockProvider()
    )
    runtime = prepare_runtime(llm="openai", llm_model="test-model")
    report = runtime.apply(analyze(load_conversations(SAMPLE)[0], **runtime.components))
    assert requested == [{"model": "test-model"}]
    assert "Injected provider" in report.components["synthesis"].detail
    output = tmp_path / "receipt"
    main(
        [
            "--input",
            str(SAMPLE),
            "--llm",
            "openai",
            "--llm-model",
            "test-model",
            "--output-dir",
            str(output),
        ]
    )
    receipt = json.loads((output / "run.json").read_text())
    assert receipt["llm_model"] == "test-model"
    assert "llm_synthesis" in receipt["toolkit_code_sha256"]


@pytest.mark.parametrize(
    "options", [["--llm-model", "x"], ["--trusted-models", "x", "--trusted-bundle", "y"]]
)
def test_incompatible_options_fail(options):
    with pytest.raises(SystemExit):
        main(["--input", str(SAMPLE), *options])


def test_automated_audit_and_blank_human_worksheets(tmp_path):
    conv = load_conversations(SAMPLE)[0]
    report = analyze(conv)
    audit = audit_report(conv, report)
    assert audit["human_usefulness"] is None and audit["all_source_checks_passed"]
    altered = report.model_copy(deep=True)
    next(iter(altered.evidence.values())).source_id = "fabricated"
    assert not audit_report(conv, altered)["all_source_checks_passed"]
    plan = RetrievalJudgments(
        name="test",
        scope="synthetic",
        curation_note="not human",
        source_sha256="a" * 64,
        cases=[
            {
                "id": "q1",
                "conversation_id": conv.id,
                "query": "test",
                "rationale": "synthetic",
                "relevant": [],
            }
        ],
    )
    results = [{"cases": [{"id": "q1", "returned": [{"id": conv.root().id}]}]}]
    write_human_worksheets(tmp_path, plan, results, ["report.md"])
    assert ",,,,\n" in (tmp_path / "human-relevance.csv").read_text()
    assert (tmp_path / "human-reports.csv").read_text().splitlines()[1] == "report.md,,,,,"


def test_evaluation_reports_missing_requested_backend(tmp_path, capsys):
    evaluate = runpy.run_path(str(SAMPLE.parents[1] / "examples/evaluate_unseen.py"))["main"]
    conv = load_conversations(SAMPLE)[0]
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "name": "synthetic",
                "scope": "interface only",
                "curation_note": "not human",
                "source_sha256": sha256(SAMPLE),
                "cases": [
                    {
                        "id": "missing-model-case",
                        "conversation_id": conv.id,
                        "query": "test",
                        "rationale": "synthetic",
                        "relevant": [],
                    }
                ],
            }
        )
    )
    output = tmp_path / "evaluation"
    evaluate(
        [
            "--input",
            str(SAMPLE),
            "--plan",
            str(plan),
            "--trusted-models",
            str(tmp_path / "missing.json"),
            "--output-dir",
            str(output),
        ]
    )
    result = json.loads((output / "automated-results.json").read_text())
    assert result["provisioning_status"]["embeddings"]["state"] == "unavailable"
    assert len(result["retrieval"]) == 1
    assert (
        result["report_component_states"]["missing-model-case"]["embeddings"]["state"]
        == "unavailable"
    )
    assert "Warning:" in capsys.readouterr().err

"""Fit/export Gia's existing scorer; do not train during analysis or download implicitly."""

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path

from discussion_intelligence.runtime import sha256

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", 384),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", 768),
}


def encoder_record(path, model_id, revision):
    return {
        "path": str(path.resolve()),
        "model_id": model_id,
        "revision": revision,
        "files": {
            str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*")) if p.is_file()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument(
        "--encoder-revision", required=True, help="Pinned 40-character upstream revision"
    )
    parser.add_argument(
        "--model-choice",
        choices=MODELS,
        required=True,
        help="Explicit candidate; final owner choice is not assumed",
    )
    parser.add_argument(
        "--clustering-dir", type=Path, default=ROOT / "artifacts/topic_clustering/semantic/models"
    )
    parser.add_argument("--clustering-encoder-dir", type=Path)
    parser.add_argument("--clustering-encoder-revision")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("output-dir must be new")
    if args.clustering_encoder_dir and not args.clustering_encoder_revision:
        parser.error("--clustering-encoder-dir requires --clustering-encoder-revision")
    import joblib
    import torch

    from discussion_intelligence.runtime import Encoder, _encoder_path
    from utils.quality.cga_cmv import load_quality_dataset, run_quality_leakage_checks
    from utils.quality.embeddings import SentenceTransformerEmbedder
    from utils.quality.scorers import EmbeddingScorer

    model_id, dimensions = MODELS[args.model_choice]
    record = encoder_record(args.encoder_dir, model_id, args.encoder_revision)
    _encoder_path(Path.cwd(), Encoder.model_validate(record))
    data = load_quality_dataset(args.corpus_dir)
    checks = run_quality_leakage_checks(data.splits)
    if not checks.ok:
        raise ValueError(checks.format())
    torch.set_num_threads(4)
    embedder = SentenceTransformerEmbedder(
        str(args.encoder_dir.resolve()), cache_dir=None, device="cpu"
    )
    if embedder.dimension != dimensions:
        raise ValueError("Encoder dimensions do not match the explicit model choice")
    print(
        f"Fitting existing {model_id} civility scorer on {len(data.comments('train'))} official train conversations",
        flush=True,
    )
    scorer = EmbeddingScorer(embedder, C=0.0003).fit(data.comments("train"), data.civil("train"))
    # Persist stable model identity, not this machine's encoder path. Runtime
    # replaces it with the verified local encoder specified by the manifest.
    embedder.model_name = model_id
    args.output_dir.mkdir(parents=True)
    bundle = args.output_dir / "civility.joblib"
    joblib.dump(
        {
            "civility_model": scorer,
            "civility_model_name": f"CGA-CMV {args.model_choice} + LR, C=0.0003 (explicit candidate)",
        },
        bundle,
    )
    provenance = {
        "civility_owner": "Gia Khanh",
        "clustering_owner": "Franceli Gonzalez",
        "model_choice": args.model_choice,
        "choice_status": "provisional_pending_owner_confirmation",
        "C": 0.0003,
        "target": "conversation-level P(civil)",
        "training_split": "official train; final outcome excluded by owner loader",
        "split_counts": {s: len(data.comments(s)) for s in ("train", "dev", "test")},
        "corpus_sha256": {
            n: sha256(args.corpus_dir / n) for n in ("utterances.jsonl", "conversations.json")
        },
        "python": platform.python_version(),
        "device": "cpu",
        "torch_threads": 4,
        "preparation_script_sha256": sha256(Path(__file__)),
        "lockfile_sha256": sha256(ROOT / "uv.lock"),
        "preparation_packages": {"convokit": importlib.metadata.version("convokit")},
        "owner_source_sha256": {
            n: sha256(ROOT / n)
            for n in (
                "utils/quality/scorers.py",
                "utils/quality/embeddings.py",
                "utils/quality/cga_cmv.py",
            )
        },
    }
    try:
        provenance["preparation_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        provenance["preparation_commit"] = None
    manifest = {
        "manifest_version": "1",
        "bundle": {"path": bundle.name, "sha256": sha256(bundle)},
        "encoder": record,
        "versions": {
            n: importlib.metadata.version(n)
            for n in (
                "numpy",
                "scipy",
                "scikit-learn",
                "sentence-transformers",
                "transformers",
                "torch",
                "joblib",
                "huggingface-hub",
            )
        },
        "provenance": provenance,
    }
    model_file = args.clustering_dir / "semantic_kmeans.joblib"
    metadata_file = args.clustering_dir / "model_metadata.json"
    if model_file.exists() and metadata_file.exists():
        for p in (model_file, metadata_file):
            shutil.copy2(p, args.output_dir / p.name)
        cluster = {
            "artifact": {"path": model_file.name, "sha256": sha256(model_file)},
            "metadata": {"path": metadata_file.name, "sha256": sha256(metadata_file)},
        }
        names_file = args.clustering_dir / "topic_names.json"
        if names_file.exists():
            shutil.copy2(names_file, args.output_dir / names_file.name)
            cluster["topic_names"] = {"path": names_file.name, "sha256": sha256(names_file)}
        if args.clustering_encoder_dir:
            cluster["encoder"] = encoder_record(
                args.clustering_encoder_dir,
                "sentence-transformers/all-MiniLM-L6-v2",
                args.clustering_encoder_revision or "",
            )
        manifest["clustering"] = cluster
    else:
        provenance["clustering_preparation"] = "No local fitted clustering artifact supplied"
    from discussion_intelligence.runtime import ModelManifest

    ModelManifest.model_validate(manifest)
    output = args.output_dir / "models.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Trusted local manifest: {output}\nBundle SHA-256: {sha256(bundle)}")


if __name__ == "__main__":
    main()

"""Assemble optional owner components; keep fitting and downloads outside analysis."""

import hashlib
import importlib.metadata
import json
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .bundles import load_trusted_bundle
from .reports import ComponentStatus
from .topic_clustering import SemanticTopicClusterer


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment_receipt():
    versions = {}
    for name in (
        "discussion-intelligence-toolkit",
        "numpy",
        "scipy",
        "scikit-learn",
        "joblib",
        "sentence-transformers",
        "transformers",
        "torch",
        "google-genai",
        "openai",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "packages": versions}


class ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Artifact(ManifestModel):
    path: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class Encoder(ManifestModel):
    path: str
    model_id: str
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    files: dict[str, str] = Field(min_length=1)


class Clustering(ManifestModel):
    artifact: Artifact
    metadata: Artifact
    encoder: Encoder | None = None
    topic_names: Artifact | None = None


class ModelManifest(ManifestModel):
    manifest_version: Literal["1"] = "1"
    bundle: Artifact | None = None
    encoder: Encoder | None = None
    clustering: Clustering | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    provenance: dict = Field(default_factory=dict)


@dataclass
class Runtime:
    components: dict = field(default_factory=dict)
    statuses: dict[str, ComponentStatus] = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def unavailable(self, names, exc):
        state = "unavailable" if isinstance(exc, (FileNotFoundError, ImportError)) else "failed"
        detail = f"Requested component {state}: {type(exc).__name__}: {exc}"
        for name in names:
            self.statuses[name] = ComponentStatus(state=state, detail=detail)

    def apply(self, report):
        report.components.update(self.statuses)
        if self.statuses:
            report.limitations.append(
                "Some requested components could not be provisioned; see component availability."
            )
        return report


def _artifact(root, ref):
    path = (root / ref.path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact paths must stay inside the manifest directory")
    if sha256(path) != ref.sha256:
        raise ValueError("Artifact SHA-256 mismatch; no deserialization performed")
    return path


def _encoder_path(root, spec):
    path = (root / spec.path).resolve()
    if not path.is_dir():
        raise FileNotFoundError("Verified local encoder directory is missing")
    required = {"modules.json", "config.json", "model.safetensors"}
    if not required.issubset(spec.files):
        raise ValueError("Encoder manifest must include configuration and safetensors weights")
    # All existing files must be covered, including nested pooling/tokenizer config.
    actual = {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}
    if actual != set(spec.files):
        raise ValueError("Encoder file inventory differs from the manifest")
    for name, digest in spec.files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or sha256(path / relative) != digest:
            raise ValueError("Encoder file path or SHA-256 mismatch")
    return str(path)


def prepare_runtime(
    *, trusted_bundle=None, trusted_models=None, retrieval=None, llm="none", llm_model=None
):
    """No implicit model selection. A manifest is an explicit trust opt-in.

    Missing/failed optional artifacts are reported while extraction continues.
    Invalid manifest structure raises before any executable artifact is loaded.
    Checksums establish identity, not trust in the artifact's author.
    """
    result = Runtime()
    if trusted_bundle and trusted_models:
        raise ValueError("Choose --trusted-bundle or --trusted-models")
    if trusted_bundle:
        # Preserve the existing explicit trusted-bundle API and behavior.
        result.components.update(load_trusted_bundle(trusted_bundle))
        result.provenance["legacy_bundle_sha256"] = sha256(Path(trusted_bundle))
    encoder = None
    manifest = None
    if trusted_models:
        path = Path(trusted_models)
        try:
            with path.open("rb") as stream:
                raw = stream.read(1024 * 1024 + 1)
        except FileNotFoundError as exc:
            result.unavailable(("discourse", "quality", "clustering", "embeddings"), exc)
        else:
            if len(raw) > 1024 * 1024:
                raise ValueError("Model manifest exceeds the 1 MiB limit")
            manifest = ModelManifest.model_validate_json(raw)
            root = path.parent
            result.provenance = {
                **manifest.provenance,
                "required_versions": manifest.versions,
                "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            }
            version_error = None
            try:
                for package, expected in manifest.versions.items():
                    if importlib.metadata.version(package) != expected:
                        raise ValueError(
                            f"Version mismatch for {package}; use the preparation environment"
                        )
            except (ValueError, importlib.metadata.PackageNotFoundError) as exc:
                version_error = exc
            if manifest.bundle:
                try:
                    if version_error:
                        raise version_error
                    result.components.update(load_trusted_bundle(_artifact(root, manifest.bundle)))
                    # Manifest mode uses only the separately verified local encoder.
                    # Legacy --trusted-bundle behavior remains unchanged above.
                    result.components.pop("embedder", None)
                except (OSError, ValueError, ImportError) as exc:
                    result.unavailable(("discourse", "quality"), exc)
            if manifest.encoder:
                try:
                    if version_error:
                        raise version_error
                    from utils.quality.embeddings import SentenceTransformerEmbedder

                    local = _encoder_path(root, manifest.encoder)
                    quality = result.components.get("quality_scorer")
                    encoder = getattr(getattr(quality, "model", None), "embedder", None)
                    if encoder is None:
                        encoder = SentenceTransformerEmbedder(local, cache_dir=None, device="cpu")
                    else:
                        encoder.model_name = local
                    if retrieval == "semantic":
                        result.components["embedder"] = encoder
                except (OSError, ValueError, ImportError) as exc:
                    result.unavailable(("embeddings",), exc)
            quality = result.components.get("quality_scorer")
            if getattr(getattr(quality, "model", None), "embedder", None) and encoder is None:
                result.components.pop("quality_scorer", None)
                result.unavailable(
                    ("quality",), FileNotFoundError("Civility requires its verified local encoder")
                )
            if manifest.clustering:
                try:
                    if version_error:
                        raise version_error
                    spec = manifest.clustering
                    model_path = _artifact(root, spec.artifact)
                    metadata = json.loads(
                        _artifact(root, spec.metadata).read_text(encoding="utf-8")
                    )
                    topic_names = (
                        json.loads(_artifact(root, spec.topic_names).read_text(encoding="utf-8"))
                        if spec.topic_names
                        else None
                    )
                    if not isinstance(metadata.get("normalize_embeddings"), bool):
                        raise ValueError("Clustering normalization metadata must be boolean")
                    if spec.encoder:
                        from utils.quality.embeddings import SentenceTransformerEmbedder

                        cluster_encoder = SentenceTransformerEmbedder(
                            _encoder_path(root, spec.encoder), cache_dir=None, device="cpu"
                        )
                        encoder_id = spec.encoder.model_id
                    else:
                        cluster_encoder = encoder
                        encoder_id = manifest.encoder.model_id if manifest.encoder else None
                    if cluster_encoder is None or encoder_id != metadata["embedding_model"]:
                        raise FileNotFoundError("A matching local clustering encoder is required")
                    import joblib

                    model = joblib.load(model_path)
                    if (
                        model.n_clusters != metadata["selected_k"]
                        or model.n_features_in_ != metadata["embedding_dimensions"]
                    ):
                        raise ValueError(
                            "Clustering artifact dimensions/count differ from metadata"
                        )
                    result.components["clusterer"] = SemanticTopicClusterer(
                        cluster_encoder.model,
                        model,
                        normalize_embeddings=metadata["normalize_embeddings"],
                        topic_names=topic_names,
                    )
                except Exception as exc:
                    result.unavailable(("clustering",), exc)
    if retrieval == "tfidf":
        result.components.pop("embedder", None)
        result.statuses.pop("embeddings", None)
    elif retrieval == "semantic" and result.components.get("embedder") is None:
        if encoder is not None:
            result.components["embedder"] = encoder
        elif "embeddings" not in result.statuses:
            result.unavailable(
                ("embeddings",), FileNotFoundError("No semantic embedder supplied; TF-IDF fallback")
            )
    if llm != "none":
        try:
            from .llm_synthesis import create_gemini_provider, create_openai_provider

            factory = {"gemini": create_gemini_provider, "openai": create_openai_provider}[llm]
            result.components["synthesis_provider"] = factory(
                **({"model": llm_model} if llm_model else {})
            )
        except Exception as exc:
            # Never persist SDK exception text, which can include request secrets.
            result.statuses["synthesis"] = ComponentStatus(
                state="failed",
                detail=f"{llm} initialization failed ({type(exc).__name__}); extractive fallback used.",
            )
    return result

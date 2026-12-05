"""Inference adapter for Franceli's trained semantic clustering model."""

from collections.abc import Mapping, Sequence

from .adapters import InferenceUtterance


class SemanticTopicClusterer:
    """Assign existing clusters without retraining, optionally by readable name."""

    def __init__(
        self,
        encoder,
        model,
        *,
        normalize_embeddings=True,
        topic_names: Mapping[int | str, str] | None = None,
    ):
        self.encoder = encoder
        self.model = model
        self.normalize_embeddings = normalize_embeddings
        self.topic_names = None
        if topic_names is not None:
            names = {int(key): str(value).strip() for key, value in topic_names.items()}
            if set(names) != set(range(model.n_clusters)):
                raise ValueError("Topic names must cover every cluster exactly")
            if not all(names.values()) or len(set(names.values())) != len(names):
                raise ValueError("Topic names must be non-empty and unique")
            self.topic_names = names

    def assign(self, utterances: Sequence[InferenceUtterance]) -> dict[str, str]:
        if not utterances:
            return {}

        embeddings = self.encoder.encode(
            [u.text for u in utterances],
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        predictions = self.model.predict(embeddings)

        if len(predictions) != len(utterances):
            raise ValueError("Topic prediction count mismatch")

        return {
            utterance.id: (
                self.topic_names[int(topic_id)] if self.topic_names else str(int(topic_id))
            )
            for utterance, topic_id in zip(utterances, predictions, strict=True)
        }

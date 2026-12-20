"""Load the saved model once and answer messages.

Loading a ``joblib`` file can run code, so only the files in ``MODEL_DIR`` are
ever loaded, and they are checked first. No caller passes a path.
"""

import hashlib
import io
import json
from dataclasses import dataclass

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from triage.teams import TeamAssignment, load_team_map, team_scores
from triage.train import METADATA_FILE, MODEL_DIR, PIPELINE_FILE

MAX_CHARACTERS = 1000
RETRAIN = "Run `python -m triage.train`, then start again."


class ModelLoadError(Exception):
    """The saved model is missing or must not be loaded."""


class InvalidMessageError(ValueError):
    """The message cannot be processed."""


@dataclass(frozen=True)
class Prediction:
    """What the model says about one message. Scores are not probabilities."""

    predicted_intent: str
    top_3_intents: list[tuple[str, float]]
    suggested_team: str
    team_score: float
    model_version: str
    intent_scores: dict[str, float]  # all intents, for the security check
    known_words: int  # distinct words of the message that the model knows


class Predictor:
    """A loaded pipeline plus the team map."""

    def __init__(
        self,
        pipeline: Pipeline,
        model_version: str,
        team_map: dict[str, TeamAssignment],
    ) -> None:
        self.pipeline = pipeline
        self.model_version = model_version
        self.team_map = team_map

    def predict(self, message: str) -> Prediction:
        """Score one message, on the same code path as a batch."""
        return self.predict_many([message])[0]

    def predict_many(self, messages: list[str]) -> list[Prediction]:
        """Score messages with one call to the model, which is far faster than
        one call each.

        The length is checked after trimming, but the model gets each message as
        typed: all text changes belong to the pipeline.
        """
        for message in messages:
            _check_length(message)
        if not messages:
            return []
        rows = self.pipeline.predict_proba(messages)
        counts = self.pipeline.named_steps["vectorizer"].transform(messages)
        return [
            self._prediction(row, int(known))
            for row, known in zip(rows, counts.getnnz(axis=1))
        ]

    def _prediction(self, row, known_words: int) -> Prediction:
        scores = {
            str(intent): float(score)
            for intent, score in zip(self.pipeline.classes_, row)
        }
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        teams = team_scores(scores, self.team_map)
        team = max(teams, key=teams.get)
        return Prediction(
            predicted_intent=ranked[0][0],
            top_3_intents=ranked[:3],
            suggested_team=team,
            team_score=teams[team],
            model_version=self.model_version,
            intent_scores=scores,
            known_words=known_words,
        )


def _check_length(message: str) -> None:
    length = len(message.strip())
    if length == 0:
        raise InvalidMessageError("Type a message first.")
    if length > MAX_CHARACTERS:
        raise InvalidMessageError(
            f"The message has {length} characters; "
            f"the limit is {MAX_CHARACTERS}."
        )


def load_predictor() -> Predictor:
    """Check the saved files, then load them.

    Both checks come before ``joblib.load``, the step that can run code. The
    hash catches a damaged or swapped model file. It cannot stop someone who
    can rewrite the metadata too.
    """
    # MODEL_DIR is read here, not as a default argument, so tests can patch it.
    metadata_path = MODEL_DIR / METADATA_FILE
    pipeline_path = MODEL_DIR / PIPELINE_FILE
    if not metadata_path.is_file() or not pipeline_path.is_file():
        raise ModelLoadError(f"No saved model found. {RETRAIN}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        saved_with = metadata["sklearn_version"]
        expected_hash = metadata["pipeline_sha256"]
        model_version = metadata["model_version"]
    except (ValueError, KeyError, TypeError) as error:
        raise ModelLoadError(f"The model metadata is damaged. {RETRAIN}") from error

    if saved_with != sklearn.__version__:
        raise ModelLoadError(
            f"The model was saved with scikit-learn {saved_with}, but "
            f"{sklearn.__version__} is installed. {RETRAIN}"
        )
    # Hash and load the same bytes, so the file cannot change in between.
    content = pipeline_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ModelLoadError(f"The model file does not match its record. {RETRAIN}")

    return Predictor(joblib.load(io.BytesIO(content)), model_version, load_team_map())

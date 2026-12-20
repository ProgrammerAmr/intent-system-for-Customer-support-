"""One message in, every field of the contract's output table out.

The app uses this today; a CSV screen or an API can reuse it unchanged.
Message text is never logged.
"""

from dataclasses import dataclass

from triage.policy import (
    INVALID,
    DecisionPolicy,
    invalid_reason,
    load_decision_policy,
)
from triage.predictor import Predictor, load_predictor


@dataclass(frozen=True)
class TriageResult:
    """The model fields are None for an Invalid message."""

    predicted_intent: str | None
    top_3_intents: list[tuple[str, float]] | None
    suggested_team: str | None
    team_score: float | None
    status: str
    reason: str
    final_team: str | None
    model_version: str


class TriageService:
    def __init__(self, predictor: Predictor, policy: DecisionPolicy) -> None:
        self.predictor = predictor
        self.policy = policy

    def triage(self, message: str) -> TriageResult:
        """Bad input becomes a row, not an exception, so a batch can keep it."""
        problem = invalid_reason(message)
        if problem:
            return TriageResult(
                None,
                None,
                None,
                None,
                INVALID,
                problem,
                None,
                self.predictor.model_version,
            )
        found = self.predictor.predict(message)
        decision = self.policy.decide(
            message, found.intent_scores, found.team_score, found.known_words
        )
        return TriageResult(
            predicted_intent=found.predicted_intent,
            top_3_intents=found.top_3_intents,
            suggested_team=found.suggested_team,
            team_score=found.team_score,
            status=decision.status,
            reason=decision.reason,
            final_team=found.suggested_team,
            model_version=found.model_version,
        )


def load_triage_service() -> TriageService:
    return TriageService(load_predictor(), load_decision_policy())

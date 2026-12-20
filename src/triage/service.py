"""A message in, every field of the contract's output table out.

The app and its CSV screen use this; an API could reuse it unchanged.
Message text is never logged.
"""

from dataclasses import dataclass

from triage.policy import (
    INVALID,
    DecisionPolicy,
    invalid_reason,
    load_decision_policy,
)
from triage.predictor import Prediction, Predictor, load_predictor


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
        return self.triage_many([message])[0]

    def triage_many(self, messages: list[str]) -> list[TriageResult]:
        """One result per message, in the same order.

        Bad input becomes a row, not an exception, so a batch can keep it. Only
        the valid messages reach the model, all in one call.
        """
        problems = [invalid_reason(message) for message in messages]
        valid = [m for m, problem in zip(messages, problems) if not problem]
        predictions = iter(self.predictor.predict_many(valid))
        return [
            self._invalid(problem)
            if problem
            else self._decided(message, next(predictions))
            for message, problem in zip(messages, problems)
        ]

    def _invalid(self, problem: str) -> TriageResult:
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

    def _decided(self, message: str, found: Prediction) -> TriageResult:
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

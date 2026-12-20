"""Which support team handles each intent.

The map is our own business rule, not part of Banking77, so it lives in
``teams.csv`` and can change without retraining. It was frozen in S9, before any threshold was
chosen: the thresholds depend on it.
"""

import csv
from pathlib import Path
from typing import NamedTuple

TEAMS_PATH = Path(__file__).with_name("teams.csv")


class TeamAssignment(NamedTuple):
    """One row of the map."""

    team: str
    security: bool
    status: str


def load_team_map(path: Path = TEAMS_PATH) -> dict[str, TeamAssignment]:
    """Read the map, keyed by intent.

    A repeated intent is an error: the later row would otherwise replace the
    earlier one without anyone noticing.
    """
    team_map: dict[str, TeamAssignment] = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            intent = row["intent"]
            if intent in team_map:
                raise ValueError(f"{path.name}: intent {intent!r} appears twice")
            team_map[intent] = TeamAssignment(
                row["team"], row["security"] == "yes", row["status"]
            )
    return team_map


def team_scores(
    intent_scores: dict[str, float], team_map: dict[str, TeamAssignment]
) -> dict[str, float]:
    """Add up intent scores by team.

    Two close intents of one team may each score low, while their team is
    still a clear choice.
    """
    totals: dict[str, float] = {}
    for intent, score in intent_scores.items():
        team = team_map[intent].team
        totals[team] = totals.get(team, 0.0) + score
    return totals

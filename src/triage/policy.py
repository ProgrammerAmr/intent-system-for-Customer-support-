"""Decide whether a person must read a message, and say why in one sentence.

The five steps and their order are the contract's flowchart: the first check
that applies sets the status. A security sign is checked before the team score
so that a confident score can never send a stolen card straight to a queue.

Nothing here needs a model, so every branch can be tested with made-up scores.
Rules and targets are in ``policy.toml``; the chosen thresholds are generated
into ``results/thresholds.json`` by ``python -m triage.thresholds``.
"""

import hashlib
import json
import re
import tomllib
import unicodedata
from dataclasses import asdict, dataclass
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

from banking_data.prepare import PREPARED_DIR
from triage.predictor import MAX_CHARACTERS
from triage.teams import TEAMS_PATH, TeamAssignment, load_team_map
from triage.text import PORTER_MODE
from triage.train import FINAL_SETTINGS

POLICY_PATH = Path(__file__).with_name("policy.toml")
THRESHOLDS_PATH = Path(__file__).resolve().parents[2] / "results" / "thresholds.json"
DATA_PATH = PREPARED_DIR / "train_prepared.csv"
RERUN = "Run `python -m triage.thresholds`, then start again."

URGENT = "Urgent review"
REVIEW = "Review"
AUTO_ROUTE = "Auto-route eligible"
INVALID = "Invalid"

LANGUAGE_REASON = "Language not supported: most letters are not in the Latin alphabet."
UNKNOWN_REASON = "Not enough recognisable text: the model knows none of these words."

WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


class PolicyError(Exception):
    """The saved thresholds are missing or belong to other rules or data."""


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str


def words(text: str) -> list[str]:
    """Whole words, so "blocked" never matches "block"."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    return WORD.findall(text)


def _has_phrase(message: list[str], phrase: str) -> bool:
    wanted = words(phrase)
    size = len(wanted)
    return any(message[i : i + size] == wanted for i in range(len(message)))


def _has_pair(message: list[str], first: str, second: str, within: int) -> bool:
    """So that "lost my debit card" matches without listing every wording."""
    return any(
        word == first and second in message[i + 1 : i + 1 + within]
        for i, word in enumerate(message)
    )


def latin_share(text: str) -> float | None:
    """Share of the letters that are Latin, or None when there are no letters."""
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return None
    latin = sum(unicodedata.name(c, "").startswith("LATIN") for c in letters)
    return latin / len(letters)


@dataclass(frozen=True)
class Rules:
    """The contents of ``policy.toml``."""

    security: list[dict]
    unsupported: list[dict]
    min_latin_share: float
    security_caught: float
    max_wrong_team: float

    def security_reason(self, message: str) -> str | None:
        """The reason of the first security wording found."""
        found = words(message)
        for rule in self.security:
            if any(_has_phrase(found, p) for p in rule.get("phrases", [])) or any(
                _has_pair(found, first, second, rule["within"])
                for first, second in rule.get("near", [])
            ):
                return rule["reason"]
        return None

    def review_reason(self, message: str, known_words: int) -> str | None:
        """Step 4: a reason to distrust the scores, whatever they say.

        Language comes first and "no known word" last, because the more precise
        reason is the more useful one.
        """
        share = latin_share(message)
        if share is not None and share < self.min_latin_share:
            return LANGUAGE_REASON
        found = words(message)
        for rule in self.unsupported:
            if any(_has_phrase(found, phrase) for phrase in rule["phrases"]):
                return f"Asks about {rule['topic']}, which no team here handles."
        if known_words == 0:
            return UNKNOWN_REASON
        return None


def load_rules(path: Path = POLICY_PATH) -> Rules:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    return Rules(
        security=config["security"],
        unsupported=config["unsupported"],
        min_latin_share=config["language"]["min_latin_share"],
        security_caught=config["targets"]["security_caught"],
        max_wrong_team=config["targets"]["max_wrong_team"],
    )


def invalid_reason(message: str) -> str | None:
    """Step 1, checked before the model is asked anything."""
    length = len(message.strip())
    if length == 0:
        return "The message is empty."
    if length > MAX_CHARACTERS:
        return (
            f"The message has {length:,} characters; the limit is {MAX_CHARACTERS:,}."
        )
    return None


def shown(score: float, decimals: int) -> str:
    """Cut, never round up, so a score below a threshold cannot look equal to it."""
    step = Decimal(1).scaleb(-decimals)
    return str(Decimal(f"{score:.6f}").quantize(step, rounding=ROUND_DOWN))


@dataclass(frozen=True)
class DecisionPolicy:
    """Rules plus the two chosen thresholds."""

    rules: Rules
    security_intents: frozenset[str]
    security_threshold: float
    routing_threshold: float

    def security_score(self, intent_scores: dict[str, float]) -> float:
        return round(sum(intent_scores[i] for i in self.security_intents), 6)

    def decide(
        self,
        message: str,
        intent_scores: dict[str, float],
        team_score: float,
        known_words: int,
    ) -> Decision:
        """Steps 3 to 5 for a message that passed step 1."""
        wording = self.rules.security_reason(message)
        if wording:
            return Decision(URGENT, wording)
        security = self.security_score(intent_scores)
        if security >= self.security_threshold:
            return Decision(
                URGENT,
                f"Security score {shown(security, 2)} reaches the security "
                f"threshold {self.security_threshold:.2f}.",
            )
        doubt = self.rules.review_reason(message, known_words)
        if doubt:
            return Decision(REVIEW, doubt)
        score = f"Team score {shown(team_score, 3)}"
        threshold = f"the routing threshold {self.routing_threshold:.3f}."
        if round(team_score, 6) < self.routing_threshold:
            return Decision(REVIEW, f"{score} is below {threshold}")
        return Decision(AUTO_ROUTE, f"{score} reaches {threshold}")


def text_sha256(path: Path) -> str:
    """Fingerprint a text file so that a Windows line ending changes nothing."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint() -> dict:
    """Everything the thresholds were computed from. If any of it changes, they
    must be chosen again."""
    return {
        "settings": asdict(FINAL_SETTINGS) | {"porter_mode": PORTER_MODE},
        "teams_csv_sha256": text_sha256(TEAMS_PATH),
        "policy_toml_sha256": text_sha256(POLICY_PATH),
        "train_data_sha256": text_sha256(DATA_PATH),
    }


def security_intents(team_map: dict[str, TeamAssignment]) -> frozenset[str]:
    return frozenset(i for i, row in team_map.items() if row.security)


def load_decision_policy() -> DecisionPolicy:
    """Refuse thresholds that were chosen for other rules, teams or data."""
    if not THRESHOLDS_PATH.is_file():
        raise PolicyError(f"No thresholds found. {RERUN}")
    try:
        saved = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
        same = saved["computed_from"] == fingerprint()
        security = saved["security_threshold"]
        routing = saved["routing_threshold"]
    except (ValueError, KeyError, TypeError) as error:
        raise PolicyError(f"The thresholds file is damaged. {RERUN}") from error
    if not same:
        raise PolicyError(f"The thresholds are out of date. {RERUN}")
    return DecisionPolicy(
        load_rules(), security_intents(load_team_map()), security, routing
    )

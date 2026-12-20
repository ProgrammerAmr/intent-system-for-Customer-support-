"""The one frozen test run (S11). Every rule here was committed before it ran.

The test set is used once, after the pipeline, team map, rules and thresholds
are frozen and tagged ``s11-frozen``. So this command refuses to run unless the
working tree is clean, HEAD is exactly the tagged commit, the thresholds are
current and no test results exist yet. Definitions are in docs/evaluation.md.

Rates are measured by ``triage.thresholds.measure`` and ``summary``, the code
that chose the thresholds, and every status comes from ``TriageService``, the
app's own path. A check stops the run if the two disagree on any message.

Nothing is written until everything is computed, and a stopped run prints no
message text.

Run ``python -m triage.evaluate``.
"""

import json
import math
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support

from banking_data.prepare import PREPARED_DIR, load_prepared
from banking_data.source import (
    EXPECTED_SHA256,
    RawDataError,
    load_raw,
    message_ids,
    verify_sha256,
)
from triage import insights, train
from triage.policy import (
    AUTO_ROUTE,
    DATA_PATH,
    INVALID,
    REVIEW,
    THRESHOLDS_PATH,
    URGENT,
    DecisionPolicy,
    fingerprint,
    load_decision_policy,
    text_sha256,
)
from triage.predictor import Predictor, load_predictor
from triage.service import TriageResult, TriageService
from triage.teams import TeamAssignment, load_team_map
from triage.thresholds import Scored, measure, routing_pool, summary, urgent

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "test"
CLINC_PATH = ROOT / "data" / "external" / "clinc150" / "oos_test.csv"
# The single source of truth; data/external/clinc150/SOURCE.md repeats it and a
# test keeps the two equal.
CLINC_SHA256 = "b9c3a71d3ccfbed2feedac10ed838567ba6d232b839dc2a69b32ca0c7d17d777"
REMOVED_PATH = PREPARED_DIR / "removed_rows.csv"
TAG = "s11-frozen"

# Fixed before the run (docs/evaluation.md).
Z_95 = 1.96
BOOTSTRAP_RESAMPLES = 1000
SEED = train.SEED
CALIBRATION_BINS = 10
CONFUSED_PAIRS = 10
FAILURE_ROWS = 10

STATUSES = [URGENT, REVIEW, AUTO_ROUTE, INVALID]


@dataclass(frozen=True)
class Expectation:
    """One row of 01's "Evaluation and provisional expectations" table.

    ``label`` is 01's wording, so a test can tie the bound to the contract.
    """

    key: str
    label: str
    direction: str  # ">=" or "<="
    bound: float
    contract_training: float


EXPECTATIONS = [
    Expectation("macro_f1", "Intent macro-F1", ">=", 0.87, 0.893),
    Expectation("team_accuracy", "Team accuracy, before any review", ">=", 0.95, 0.965),
    Expectation("coverage", "Auto-route eligible share", ">=", 0.75, 0.829),
    Expectation(
        "wrong_team_rate", "Wrong team among auto-route eligible", "<=", 0.015, 0.010
    ),
    Expectation(
        "security_caught", "Security messages marked Urgent", ">=", 0.93, 0.969
    ),
    Expectation(
        "security_auto_routed",
        "Security messages marked auto-route eligible",
        "<=",
        0.02,
        0.008,
    ),
    Expectation(
        "oos_auto_routed",
        "Out-of-scope messages marked auto-route eligible",
        "<=",
        0.10,
        0.07,
    ),
]

EXPECTATION_COLUMNS = [
    "measure",
    "direction",
    "bound",
    "training_ours",
    "training_contract",
    "test_value",
    "ci_low",
    "ci_high",
    "n",
    "met",
]
PER_INTENT_COLUMNS = ["intent", "precision", "recall", "f1", "support"]
PAIR_COLUMNS = ["intent_a", "intent_b", "a_as_b", "b_as_a", "total"]
CALIBRATION_COLUMNS = ["bin_low", "bin_high", "count", "mean_score", "accuracy"]
FAILURE_COLUMNS = [
    "rule",
    "message_id",
    "text",
    "true_intent",
    "predicted_intent",
    "true_team",
    "suggested_team",
    "top_intent_score",
    "team_score",
    "security_score",
    "status",
    "reason",
]
OOS_COLUMNS = ["status", "reason", "count"]


class EvaluationError(Exception):
    """The run must stop. The message never holds message text."""


# --- The guard -----------------------------------------------------------------


def guard_problems(
    head: str, tagged: str | None, porcelain: str, results_dir: Path
) -> list[str]:
    """Every reason not to run, as plain sentences.

    Git's answers are passed in, so tests need no repository and no tag (CI
    clones have neither).
    """
    problems = []
    if porcelain.strip():
        problems.append("The working tree is not clean: commit or remove changes.")
    if tagged is None:
        problems.append(f"The tag {TAG} does not exist.")
    elif head != tagged:
        problems.append(
            f"HEAD is {head[:12]}, not the commit tagged {TAG} ({tagged[:12]})."
        )
    if results_dir.exists():
        problems.append(
            f"{results_dir.name}/ results already exist: the test set has been "
            "used. Delete them only on purpose (docs/evaluation.md)."
        )
    return problems


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )


def git_state() -> tuple[str, str | None, str]:
    """HEAD, the commit the tag points to (None if missing), and the status.

    ``^{commit}`` matters: for an annotated tag, plain ``rev-parse`` returns the
    tag object, which never equals HEAD.
    """
    head = _git("rev-parse", "HEAD").stdout.strip()
    tag = _git("rev-parse", "--verify", "--quiet", f"refs/tags/{TAG}^{{commit}}")
    tagged = tag.stdout.strip() if tag.returncode == 0 else None
    porcelain = _git("status", "--porcelain").stdout
    return head, tagged, porcelain


# --- Data ----------------------------------------------------------------------


def load_clinc(path: Path = CLINC_PATH) -> pd.DataFrame:
    """CLINC150's 1,000 out-of-scope test messages, hash-checked like Banking77.

    Used only to test out-of-scope behaviour, never for training (01).
    """
    verify_sha256(path, CLINC_SHA256)
    frame = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    if list(frame.columns) != ["text"]:
        raise RawDataError(f"{path.name}: expected one column, text.")
    return frame


def with_overlap_rows(
    prepared: pd.DataFrame, raw_train: pd.DataFrame, removed: pd.DataFrame
) -> pd.DataFrame:
    """The prepared rows plus the training rows removed for matching a test
    message, for the sensitivity run (01).

    Their text is blank in ``removed_rows.csv`` (test text is never written), so
    it comes from the raw file by position. None of them repeats another row, so
    appending them equals preparing without step 1; a test checks this.
    """
    overlap = removed[removed["step"].astype(str) == "1"]
    positions = [
        int(message_id.split("-")[1]) - 1 for message_id in overlap["message_id"]
    ]
    rows = raw_train.iloc[positions]
    if list(rows["category"]) != list(overlap["intent"]):
        raise EvaluationError("removed_rows.csv does not match the raw training file.")
    added = pd.DataFrame(
        {
            "message_id": overlap["message_id"].to_list(),
            "text_raw": rows["text"].to_list(),
            "intent": rows["category"].to_list(),
        }
    )
    columns = ["message_id", "text_raw", "intent"]
    return pd.concat([prepared[columns], added], ignore_index=True)


# --- Scoring -------------------------------------------------------------------


@dataclass(frozen=True)
class Scoring:
    """One entry per message, in input order. Model fields are "" or NaN for an
    Invalid message."""

    results: list[TriageResult]
    scored: Scored
    predicted: np.ndarray
    suggested: np.ndarray
    top_score: np.ndarray


def score_messages(
    service: TriageService,
    texts: list[str],
    true_intents: list[str] | None,
    team_map: dict[str, TeamAssignment],
) -> Scoring:
    """Statuses from the app's path, and the same messages as a ``Scored`` so
    that ``triage.thresholds`` can measure them.

    An Invalid message gets the review reason "Invalid": it is never urgent or
    routed, but it stays in every denominator.
    """
    results = service.triage_many(texts)
    policy = service.policy
    valid = [i for i, result in enumerate(results) if result.status != INVALID]
    predictions = service.predictor.predict_many([texts[i] for i in valid])

    size = len(texts)
    security_score, team_score = np.zeros(size), np.zeros(size)
    top_score = np.full(size, np.nan)
    rule_fired = np.zeros(size, dtype=bool)
    review_reason = [INVALID] * size
    predicted, suggested = [""] * size, [""] * size
    for i, found in zip(valid, predictions):
        security_score[i] = policy.security_score(found.intent_scores)
        team_score[i] = round(found.team_score, 6)
        top_score[i] = found.top_3_intents[0][1]
        rule_fired[i] = policy.rules.security_reason(texts[i]) is not None
        review_reason[i] = policy.rules.review_reason(texts[i], found.known_words) or ""
        predicted[i], suggested[i] = found.predicted_intent, found.suggested_team

    if true_intents is None:
        wrong_team = np.zeros(size, dtype=bool)
        is_security = np.zeros(size, dtype=bool)
    else:
        wrong_team = np.array(
            [
                bool(suggested[i]) and team_map[intent].team != suggested[i]
                for i, intent in enumerate(true_intents)
            ]
        )
        is_security = np.array([team_map[intent].security for intent in true_intents])

    scored = Scored(
        fold=np.zeros(size, dtype=int),
        security_score=security_score,
        team_score=team_score,
        wrong_team=wrong_team,
        is_security=is_security,
        rule_fired=rule_fired,
        review_reason=np.array(review_reason, dtype=object),
    )
    return Scoring(results, scored, np.array(predicted), np.array(suggested), top_score)


def statuses_from_scored(scored: Scored, security: float, routing: float) -> np.ndarray:
    """The status ``triage.thresholds`` implies for each message."""
    is_urgent = urgent(scored, security)
    routed = routing_pool(scored, security) & (scored.team_score >= routing)
    invalid = scored.review_reason == INVALID
    return np.where(
        is_urgent,
        URGENT,
        np.where(routed, AUTO_ROUTE, np.where(invalid, INVALID, REVIEW)),
    )


def check_agreement(scoring: Scoring, policy: DecisionPolicy, name: str) -> None:
    """Stop if the measuring code and the app disagree on any status.

    Then the measures would describe another system than the one that ships.
    The message gives a count only, never a message.
    """
    implied = statuses_from_scored(
        scoring.scored, policy.security_threshold, policy.routing_threshold
    )
    given = np.array([result.status for result in scoring.results])
    disagree = int((implied != given).sum())
    if disagree:
        raise EvaluationError(
            f"{name}: the measuring code and the app give different statuses for "
            f"{disagree} messages. Nothing was written. Report this as a problem; "
            "do not fix and rerun quietly (docs/evaluation.md)."
        )


# --- Statistics ----------------------------------------------------------------


def wilson(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wilson score interval for a share.

    Unlike "share ± 1.96 standard errors", it stays inside 0 to 1 and still
    works when the share is 0 or 1, which matters for small error rates.
    """
    if total == 0:
        return math.nan, math.nan
    share = successes / total
    denominator = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / denominator
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total**2))
    half /= denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(successes: int, total: int) -> dict:
    low, high = wilson(int(successes), int(total))
    value = successes / total if total else math.nan
    return {
        "value": _round(value),
        "ci_low": _round(low),
        "ci_high": _round(high),
        "successes": int(successes),
        "n": int(total),
    }


def macro_f1(true, predicted, labels) -> float:
    return float(
        f1_score(true, predicted, labels=labels, average="macro", zero_division=0)
    )


def bootstrap_macro_f1(
    true, predicted, labels, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = SEED
) -> tuple[float, float]:
    """Percentile interval for macro-F1, which is not a simple share.

    Messages are resampled within each true intent, so every resample keeps the
    test set's equal class sizes.
    """
    true, predicted = np.asarray(true), np.asarray(predicted)
    generator = np.random.default_rng(seed)
    groups = [np.flatnonzero(true == label) for label in labels]
    groups = [group for group in groups if len(group)]
    scores = []
    for _ in range(resamples):
        rows = np.concatenate(
            [generator.choice(group, size=len(group), replace=True) for group in groups]
        )
        scores.append(macro_f1(true[rows], predicted[rows], labels))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def _round(value: float) -> float:
    """Six decimals, so the files are the same on Linux and Windows."""
    return value if value is None or math.isnan(value) else round(float(value), 6)


# --- Tables --------------------------------------------------------------------


def per_intent(true, predicted, labels) -> pd.DataFrame:
    """Precision is 0 for an intent that is never predicted."""
    precision, recall, f1, support = precision_recall_fscore_support(
        true, predicted, labels=labels, average=None, zero_division=0
    )
    return pd.DataFrame(
        {
            "intent": labels,
            "precision": np.round(precision, 6),
            "recall": np.round(recall, 6),
            "f1": np.round(f1, 6),
            "support": support,
        }
    )


def team_confusion(true_teams, suggested_teams, teams: list[str]) -> pd.DataFrame:
    """Rows: the true team. Columns: the suggested team, before any review.

    An Invalid message has no suggested team, so it is left out here.
    """
    pairs = [(t, s) for t, s in zip(true_teams, suggested_teams) if s in teams]
    counts = {(t, s): 0 for t in teams for s in teams}
    for pair in pairs:
        counts[pair] += 1
    table = pd.DataFrame(
        [[counts[(t, s)] for s in teams] for t in teams], index=teams, columns=teams
    )
    table.index.name = "true_team"
    table.columns.name = None
    return table.reset_index()


def confused_pairs(true, predicted, count: int = CONFUSED_PAIRS) -> pd.DataFrame:
    """The intent pairs mixed up most, in either direction. Ties: by names."""
    mistakes: dict[tuple[str, str], list[int]] = {}
    for actual, guess in zip(true, predicted):
        if actual == guess or not guess:
            continue
        first, second = sorted((actual, guess))
        counts = mistakes.setdefault((first, second), [0, 0])
        counts[0 if actual == first else 1] += 1
    rows = [
        {"intent_a": a, "intent_b": b, "a_as_b": ab, "b_as_a": ba, "total": ab + ba}
        for (a, b), (ab, ba) in mistakes.items()
    ]
    table = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    table = table.sort_values(
        ["total", "intent_a", "intent_b"], ascending=[False, True, True]
    )
    return table.head(count).reset_index(drop=True)


def calibration(top_score, correct, bins: int = CALIBRATION_BINS) -> pd.DataFrame:
    """Equal-width bins of the top-intent score: does a score of 0.8 mean the
    top intent is right about 80% of the time? 1.0 falls in the last bin."""
    top_score, correct = np.asarray(top_score, dtype=float), np.asarray(correct)
    keep = ~np.isnan(top_score)
    top_score, correct = top_score[keep], correct[keep]
    edges = [i / bins for i in range(bins + 1)]
    which = np.digitize(top_score, edges[1:-1])
    rows = []
    for number in range(bins):
        inside = which == number
        size = int(inside.sum())
        rows.append(
            {
                "bin_low": edges[number],
                "bin_high": edges[number + 1],
                "count": size,
                "mean_score": _round(top_score[inside].mean()) if size else math.nan,
                "accuracy": _round(correct[inside].mean()) if size else math.nan,
            }
        )
    return pd.DataFrame(rows, columns=CALIBRATION_COLUMNS)


def failures(frame: pd.DataFrame, limit: int = FAILURE_ROWS) -> pd.DataFrame:
    """The three fixed failure rules of docs/evaluation.md.

    ``frame`` has one row per message with the columns of ``FAILURE_COLUMNS``
    except ``rule``, plus ``is_security``.
    """
    routed = frame["status"] == AUTO_ROUTE
    valid = frame["status"] != INVALID
    wrong_team = frame[routed & (frame["suggested_team"] != frame["true_team"])]
    security = frame[routed & frame["is_security"]]
    wrong_intent = frame[valid & (frame["predicted_intent"] != frame["true_intent"])]
    parts = [
        wrong_team.sort_values(["team_score", "message_id"], ascending=[False, True])
        .head(limit)
        .assign(rule="wrong_team_auto_routed"),
        security.sort_values("message_id").assign(rule="security_auto_routed"),
        wrong_intent.sort_values(
            ["top_intent_score", "message_id"], ascending=[False, True]
        )
        .head(limit)
        .assign(rule="confident_wrong_intent"),
    ]
    table = pd.concat(parts, ignore_index=True)
    return table.reindex(columns=FAILURE_COLUMNS)


def reason_group(reason: str) -> str:
    """Reasons that hold a score or a length, without the number, so they can
    be counted."""
    if reason.startswith("Security score"):
        return "Security score reaches the security threshold"
    if reason.startswith("Team score"):
        if "below" in reason:
            return "Team score below the routing threshold"
        return "Team score reaches the routing threshold"
    if reason.startswith("The message has"):
        return "Message over the length limit"
    return reason


def status_reasons(results: list[TriageResult]) -> pd.DataFrame:
    counts: dict[tuple[str, str], int] = {}
    for result in results:
        key = (result.status, reason_group(result.reason))
        counts[key] = counts.get(key, 0) + 1
    rows = [
        {"status": status, "reason": reason, "count": count}
        for (status, reason), count in counts.items()
    ]
    table = pd.DataFrame(rows, columns=OOS_COLUMNS)
    table["order"] = table["status"].map(STATUSES.index)
    table = table.sort_values(
        ["order", "count", "reason"], ascending=[True, False, True]
    )
    return table.drop(columns="order").reset_index(drop=True)


def status_counts(results: list[TriageResult]) -> dict[str, int]:
    found = [result.status for result in results]
    return {status: found.count(status) for status in STATUSES}


def is_met(value: float, direction: str, bound: float) -> bool:
    """Judged on the point value; the interval is shown beside it, not used."""
    if value is None or math.isnan(value):
        return False
    return value >= bound if direction == ">=" else value <= bound


def expectations(test_values: dict[str, dict], training_ours: dict) -> pd.DataFrame:
    rows = []
    for expected in EXPECTATIONS:
        found = test_values[expected.key]
        rows.append(
            {
                "measure": expected.key,
                "direction": expected.direction,
                "bound": expected.bound,
                "training_ours": training_ours.get(expected.key, math.nan),
                "training_contract": expected.contract_training,
                "test_value": found["value"],
                "ci_low": found["ci_low"],
                "ci_high": found["ci_high"],
                "n": found["n"],
                "met": is_met(found["value"], expected.direction, expected.bound),
            }
        )
    return pd.DataFrame(rows, columns=EXPECTATION_COLUMNS)


def training_values() -> dict:
    """Our own training results, read from results/, never typed."""
    table = insights.model_comparison()
    final = table[table["final"]].iloc[0]
    saved = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))["summary"]
    keys = ("coverage", "wrong_team_rate", "security_caught", "security_auto_routed")
    return {
        "macro_f1": float(final["macro_f1_mean"]),
        "team_accuracy": float(final["team_accuracy"]),
    } | {key: saved[key] for key in keys}


# --- The run -------------------------------------------------------------------


def labelled_measures(
    scoring: Scoring, true_intents: list[str], policy: DecisionPolicy, team_map
) -> dict:
    """Accuracy, team accuracy and the policy measures, each with an interval."""
    scored = scoring.scored
    measured = measure(scored, policy.security_threshold, policy.routing_threshold)
    statuses = np.array([result.status for result in scoring.results])
    routed = statuses == AUTO_ROUTE
    true_teams = np.array([team_map[intent].team for intent in true_intents])
    total = len(true_intents)
    security = int(scored.is_security.sum())
    values = {
        "accuracy": rate((scoring.predicted == np.array(true_intents)).sum(), total),
        "team_accuracy": rate((scoring.suggested == true_teams).sum(), total),
        "coverage": rate(routed.sum(), total),
        "wrong_team_rate": rate(scored.wrong_team[routed].sum(), routed.sum()),
        "security_caught": rate(
            (urgent(scored, policy.security_threshold) & scored.is_security).sum(),
            security,
        ),
        "urgent_share": rate((statuses == URGENT).sum(), total),
        "security_auto_routed": rate((routed & scored.is_security).sum(), security),
    }
    # The shares must be the ones triage.thresholds measures.
    for key in ("coverage", "wrong_team_rate", "security_caught", "urgent_share"):
        if values[key]["n"] and values[key]["value"] != measured[key]:
            raise EvaluationError(f"{key} differs from triage.thresholds.measure.")
    return values


def evaluate(
    service: TriageService,
    test: pd.DataFrame,
    clinc: pd.DataFrame,
    sensitivity_service: TriageService,
    train_intents: pd.Series,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Score the test set, CLINC150 and the sensitivity model, then build every
    output. Nothing is written here.

    ``test`` has the raw columns ``text`` and ``category``.
    """
    policy = service.policy
    team_map = load_team_map()
    labels = sorted(team_map)
    teams = list(dict.fromkeys(row.team for row in team_map.values()))
    texts = test["text"].to_list()
    true = test["category"].to_list()
    ids = message_ids("test", len(test))

    main = score_messages(service, texts, true, team_map)
    check_agreement(main, policy, "test set")
    oos = score_messages(service, clinc["text"].to_list(), None, team_map)
    check_agreement(oos, policy, "CLINC150")
    other = score_messages(sensitivity_service, texts, true, team_map)
    check_agreement(other, policy, "sensitivity run")

    values = labelled_measures(main, true, policy, team_map)
    point = macro_f1(true, main.predicted, labels)
    low, high = bootstrap_macro_f1(true, main.predicted, labels)
    values["macro_f1"] = {
        "value": _round(point),
        "ci_low": _round(low),
        "ci_high": _round(high),
        "n": len(true),
        "method": f"percentile bootstrap within intents, {BOOTSTRAP_RESAMPLES} "
        f"resamples, seed {SEED}",
    }
    oos_routed = sum(result.status == AUTO_ROUTE for result in oos.results)
    oos_measured = measure(
        oos.scored, policy.security_threshold, policy.routing_threshold
    )
    oos_rate = rate(oos_routed, len(clinc))
    if oos_rate["value"] != oos_measured["coverage"]:
        raise EvaluationError("CLINC150 share differs from triage.thresholds.measure.")
    values["oos_auto_routed"] = oos_rate

    sensitivity = labelled_measures(other, true, policy, team_map)
    sensitivity["macro_f1"] = {"value": _round(macro_f1(true, other.predicted, labels))}

    dummy = DummyClassifier(strategy="most_frequent").fit(
        np.zeros((len(train_intents), 1)), train_intents
    )
    guess = str(dummy.predict(np.zeros((1, 1)))[0])
    true_teams = [team_map[intent].team for intent in true]

    test_summary = summary(
        main.scored,
        pd.Series(true),
        policy.security_threshold,
        policy.routing_threshold,
    )
    metrics = {
        "test": {
            "messages": len(true),
            **values,
            "status_counts": status_counts(main.results),
            "review_reasons": test_summary["review_reasons"],
            "wording_rule_fired": test_summary["wording_rule_fired"],
            "wording_rule_top_intents": test_summary["wording_rule_top_intents"],
        },
        "dummy": {
            "predicts": guess,
            "accuracy": rate(sum(intent == guess for intent in true), len(true)),
            "macro_f1": _round(macro_f1(true, [guess] * len(true), labels)),
            "team_accuracy": rate(
                sum(team == team_map[guess].team for team in true_teams), len(true)
            ),
        },
        "oos": {
            "messages": len(clinc),
            "auto_routed": oos_rate,
            "status_counts": status_counts(oos.results),
        },
        "sensitivity": {
            "training_messages": None,  # set by main()
            "note": "Trained with the 25 test-overlap rows kept in; thresholds "
            "unchanged; reported beside the main run, never used to choose.",
            **sensitivity,
            "status_counts": status_counts(other.results),
        },
    }

    frame = pd.DataFrame(
        {
            "message_id": ids,
            "text": texts,
            "true_intent": true,
            "predicted_intent": main.predicted,
            "true_team": true_teams,
            "suggested_team": main.suggested,
            "top_intent_score": np.round(main.top_score, 6),
            "team_score": main.scored.team_score,
            "security_score": main.scored.security_score,
            "status": [result.status for result in main.results],
            "reason": [result.reason for result in main.results],
            "is_security": main.scored.is_security,
        }
    )
    tables = {
        "expectations.csv": expectations(values, training_values()),
        "per_intent.csv": per_intent(true, main.predicted, labels),
        "team_confusion.csv": team_confusion(true_teams, main.suggested, teams),
        "confused_pairs.csv": confused_pairs(true, main.predicted),
        "calibration.csv": calibration(
            main.top_score, main.predicted == np.array(true)
        ),
        "failures.csv": failures(frame),
        "oos.csv": status_reasons(oos.results),
    }
    return metrics, tables


def write_results(metrics: dict, tables: dict[str, pd.DataFrame], folder: Path) -> None:
    """Write the tables, then ``metrics.json`` last: its presence marks a
    finished run."""
    folder.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(folder / name, index=False, encoding="utf-8", lineterminator="\n")
    text = json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    (folder / "metrics.json").write_text(text, encoding="utf-8", newline="\n")


def _clean(value):
    """JSON has no NaN: an undefined share becomes null."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.generic):
        return _clean(value.item())
    return value


def main() -> None:
    began = time.perf_counter()
    head, tagged, porcelain = git_state()
    problems = guard_problems(head, tagged, porcelain, RESULTS_DIR)
    if problems:
        raise SystemExit("Refusing to run:\n- " + "\n- ".join(problems))
    policy = load_decision_policy()  # refuses stale thresholds, as the app does

    data = load_prepared(DATA_PATH)
    trained = train.train_and_save(data, train.MODEL_DIR, DATA_PATH)
    service = TriageService(load_predictor(), policy)

    raw_train = load_raw("train")
    removed = pd.read_csv(REMOVED_PATH, dtype=str, keep_default_na=False)
    wider = with_overlap_rows(data, raw_train, removed)
    # The sensitivity model stays in memory and is never written to models/.
    sensitivity_pipeline = train.build_pipeline().fit(
        wider["text_raw"], wider["intent"]
    )
    sensitivity = TriageService(
        Predictor(sensitivity_pipeline, "sensitivity", load_team_map()), policy
    )

    test = load_raw("test")
    clinc = load_clinc()
    metrics, tables = evaluate(service, test, clinc, sensitivity, data["intent"])
    metrics["sensitivity"]["training_messages"] = len(wider)
    metrics = {
        "frozen": {
            "tag": TAG,
            "commit": head,
            "run_date": datetime.now(UTC).date().isoformat(),
            "sklearn_version": sklearn.__version__,
            "nltk_version": nltk.__version__,
            "model_version": trained["model_version"],
            "model_sha256": trained["pipeline_sha256"],
            "model_cv_macro_f1": trained["cv_macro_f1"],
            "security_threshold": policy.security_threshold,
            "routing_threshold": policy.routing_threshold,
            "data_sha256": {
                "raw_train": EXPECTED_SHA256["train"],
                "raw_test": EXPECTED_SHA256["test"],
                "prepared_train": text_sha256(DATA_PATH),
                "clinc150_oos_test": CLINC_SHA256,
            },
            "computed_from": fingerprint(),
        },
        **metrics,
    }
    write_results(_clean(metrics), tables, RESULTS_DIR)

    print(tables["expectations.csv"].to_string(index=False))
    print(f"\nsaved to {RESULTS_DIR}")
    print(f"took {time.perf_counter() - began:.0f} seconds")


if __name__ == "__main__":
    main()

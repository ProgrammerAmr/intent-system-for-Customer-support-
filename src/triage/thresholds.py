"""Choose the security and routing thresholds on training data.

Every message is scored by a model that never saw it (out-of-fold), with the
final settings and the same folds as the experiments. The wording, language and
unsupported checks are the ones the app runs, so the two cannot drift apart.
The test set is never read, and no message text is printed or saved.

Run ``python -m triage.thresholds``.
"""

import csv
import json
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from banking_data.prepare import load_prepared
from triage.experiments import FOLDS, team_matrix
from triage.policy import (
    DATA_PATH,
    THRESHOLDS_PATH,
    Rules,
    fingerprint,
    load_rules,
    security_intents,
)
from triage.teams import load_team_map
from triage.train import SEED, build_pipeline

CURVE_PATH = THRESHOLDS_PATH.with_name("threshold_curve.csv")
STABILITY_PATH = THRESHOLDS_PATH.with_name("threshold_stability.csv")

# The candidate values, written before any run. Built from integers so that no
# value carries float noise.
SECURITY_GRID = [i / 100 for i in range(101)]
ROUTING_GRID = [i / 1000 for i in range(1001)]


@dataclass(frozen=True)
class Scored:
    """One entry per training message, in the data's order."""

    fold: np.ndarray
    security_score: np.ndarray
    team_score: np.ndarray
    wrong_team: np.ndarray
    is_security: np.ndarray
    rule_fired: np.ndarray
    review_reason: np.ndarray  # "" when step 4 does not apply

    def take(self, mask: np.ndarray) -> "Scored":
        return Scored(*(getattr(self, f.name)[mask] for f in fields(self)))


def urgent(scored: Scored, security: float) -> np.ndarray:
    return scored.rule_fired | (scored.security_score >= security)


def routing_pool(scored: Scored, security: float) -> np.ndarray:
    """Messages still undecided when the routing threshold is applied."""
    return ~urgent(scored, security) & (scored.review_reason == "")


def choose_security_threshold(scored: Scored, target: float) -> float:
    """The highest value that still catches the target share, so that as few
    messages as possible are marked urgent for nothing."""
    total = scored.is_security.sum()
    for value in reversed(SECURITY_GRID):
        if (urgent(scored, value) & scored.is_security).sum() / total >= target:
            return value
    raise ValueError(f"no security threshold catches {target:.0%}")


def choose_routing_threshold(
    scored: Scored, security: float, max_wrong: float
) -> float:
    """The value that routes the most messages within the wrong-team limit.

    The wrong-team rate does not fall steadily, so every value is tried. Equal
    coverage goes to the highest value: the same messages pass, and it is the
    more careful one on new messages.
    """
    pool = routing_pool(scored, security)
    best_count, best_value = 0, None
    for value in ROUTING_GRID:
        routed = pool & (scored.team_score >= value)
        count = int(routed.sum())
        if count and scored.wrong_team[routed].sum() / count <= max_wrong:
            if count >= best_count:
                best_count, best_value = count, value
    if best_value is None:
        raise ValueError(f"no routing threshold keeps wrong teams to {max_wrong:.0%}")
    return best_value


def measure(scored: Scored, security: float, routing: float) -> dict:
    """The contract's measures for one pair of thresholds."""
    is_urgent = urgent(scored, security)
    routed = routing_pool(scored, security) & (scored.team_score >= routing)
    security_messages = scored.is_security.sum()
    return {
        "messages": len(scored.fold),
        "coverage": _share(routed.sum(), len(scored.fold)),
        "wrong_team_rate": _share(scored.wrong_team[routed].sum(), routed.sum()),
        "security_caught": _share(
            (is_urgent & scored.is_security).sum(), security_messages
        ),
        "urgent_share": _share(is_urgent.sum(), len(scored.fold)),
        "security_auto_routed": _share(
            (routed & scored.is_security).sum(), security_messages
        ),
    }


def _share(part, whole) -> float:
    return round(float(part) / float(whole), 6) if whole else 0.0


def curve(scored: Scored, security: float) -> list[dict]:
    """Coverage against wrong teams for every routing value, for Model Insights."""
    pool = routing_pool(scored, security)
    rows = []
    for value in ROUTING_GRID:
        routed = pool & (scored.team_score >= value)
        count, wrong = int(routed.sum()), int(scored.wrong_team[routed].sum())
        rows.append(
            {
                "routing_threshold": value,
                "auto_routed": count,
                "wrong_team": wrong,
                "coverage": _share(count, len(scored.fold)),
                "wrong_team_rate": _share(wrong, count),
            }
        )
    return rows


def stability(scored: Scored, rules: Rules) -> list[dict]:
    """Choose on four folds, measure on the fifth: does the choice carry over?"""
    rows = []
    for fold in range(FOLDS):
        rest = scored.take(scored.fold != fold)
        security = choose_security_threshold(rest, rules.security_caught)
        routing = choose_routing_threshold(rest, security, rules.max_wrong_team)
        rows.append(
            {
                "fold": fold + 1,
                "security_threshold": security,
                "routing_threshold": routing,
                **measure(scored.take(scored.fold == fold), security, routing),
            }
        )
    return rows


def _fit_fold(texts, intents, train, valid):
    """Runs in a worker process. The empty message shows what the model says
    when it knows no word at all."""
    pipeline = build_pipeline().fit(texts[train], intents[train])
    held_out = texts[valid]
    known = np.diff(pipeline.named_steps["vectorizer"].transform(held_out).indptr)
    return (
        pipeline.classes_,
        pipeline.predict_proba(held_out),
        known,
        pipeline.predict_proba([""])[0],
    )


def score_training_data(data: pd.DataFrame, rules: Rules) -> tuple[Scored, float]:
    """Out-of-fold scores, plus the highest security score of an empty row."""
    texts = data["text_raw"].to_numpy()
    intents = data["intent"].to_numpy()
    team_map = load_team_map()
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(texts, intents))
    results = Parallel(n_jobs=-1)(
        delayed(_fit_fold)(texts, intents, train, valid) for train, valid in folds
    )

    size = len(data)
    fold_of = np.zeros(size, dtype=int)
    security_score, team_score = np.zeros(size), np.zeros(size)
    wrong_team = np.zeros(size, dtype=bool)
    known_words = np.zeros(size, dtype=int)
    empty_score = 0.0
    watched = security_intents(team_map)
    team_of = {intent: row.team for intent, row in team_map.items()}
    true_team = np.array([team_of[intent] for intent in intents])

    for number, ((_, valid), result) in enumerate(zip(folds, results)):
        classes, scores, known, empty = result
        is_watched = np.array([intent in watched for intent in classes])
        teams, matrix = team_matrix(classes, team_of)
        by_team = scores @ matrix
        fold_of[valid] = number
        known_words[valid] = known
        security_score[valid] = np.round(scores[:, is_watched].sum(axis=1), 6)
        team_score[valid] = np.round(by_team.max(axis=1), 6)
        wrong_team[valid] = teams[by_team.argmax(axis=1)] != true_team[valid]
        empty_score = max(empty_score, round(float(empty[is_watched].sum()), 6))

    scored = Scored(
        fold=fold_of,
        security_score=security_score,
        team_score=team_score,
        wrong_team=wrong_team,
        is_security=np.array([intent in watched for intent in intents]),
        rule_fired=np.array([rules.security_reason(t) is not None for t in texts]),
        review_reason=np.array(
            [rules.review_reason(t, k) or "" for t, k in zip(texts, known_words)]
        ),
    )
    return scored, empty_score


def summary(
    scored: Scored, intents: pd.Series, security: float, routing: float
) -> dict:
    """Counts and shares only: no message is ever written."""
    is_urgent = urgent(scored, security)
    pool = routing_pool(scored, security)
    routed = pool & (scored.team_score >= routing)
    step_four = pd.Series(scored.review_reason[~is_urgent & ~pool])
    reasons = {str(k): int(v) for k, v in step_four.value_counts().items()}
    reasons["Team score below the routing threshold"] = int((pool & ~routed).sum())
    fired = intents[scored.rule_fired].value_counts()
    top = sorted(fired.items(), key=lambda item: (-item[1], item[0]))[:10]
    return measure(scored, security, routing) | {
        "status_counts": {
            "Urgent review": int(is_urgent.sum()),
            "Review": int((~is_urgent & ~routed).sum()),
            "Auto-route eligible": int(routed.sum()),
        },
        "review_reasons": reasons,
        "wording_rule_fired": int(scored.rule_fired.sum()),
        "wording_rule_top_intents": [
            {
                "intent": intent,
                "fired": int(count),
                "messages": int((intents == intent).sum()),
            }
            for intent, count in top
        ],
    }


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    began = time.perf_counter()
    rules = load_rules()
    data = load_prepared(DATA_PATH)
    scored, empty_score = score_training_data(data, rules)
    security = choose_security_threshold(scored, rules.security_caught)
    routing = choose_routing_threshold(scored, security, rules.max_wrong_team)
    report = {
        "security_threshold": security,
        "routing_threshold": routing,
        "targets": {
            "security_caught": rules.security_caught,
            "max_wrong_team": rules.max_wrong_team,
        },
        "computed_from": fingerprint(),
        "folds": FOLDS,
        "seed": SEED,
        "summary": summary(scored, data["intent"], security, routing)
        | {"empty_row_security_score": empty_score},
    }

    rows = stability(scored, rules)
    THRESHOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_csv(curve(scored, security), CURVE_PATH)
    write_csv(rows, STABILITY_PATH)
    text = json.dumps(report, indent=2) + "\n"
    THRESHOLDS_PATH.write_text(text, encoding="utf-8", newline="\n")

    print(text)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nsaved to {THRESHOLDS_PATH.parent}")
    print(f"took {time.perf_counter() - began:.0f} seconds")


if __name__ == "__main__":
    main()

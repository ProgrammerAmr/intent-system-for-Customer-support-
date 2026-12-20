"""The frozen evaluation code, checked before the one test run.

No test here reads the test set: the metrics run on tiny made-up tables with
answers worked out by hand, or on training messages standing in for test ones.
"""

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from banking_data.source import RawDataError, load_raw
from banking_data.text import matching_key
from triage import evaluate
from triage.evaluate import EvaluationError
from triage.policy import AUTO_ROUTE, INVALID, REVIEW, URGENT, DecisionPolicy

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "docs" / "contract" / "01-product-contract.md"


# --- Wilson intervals ------------------------------------------------------------


@pytest.mark.parametrize(
    "successes, total, low, high",
    [
        # Published values for z = 1.96 (for example Newcombe 1998, table I).
        (0, 10, 0.0, 0.2775),
        (5, 10, 0.2366, 0.7634),
        (10, 10, 0.7225, 1.0),
        (81, 263, 0.2553, 0.3662),
    ],
)
def test_wilson_matches_known_values(successes, total, low, high):
    found = evaluate.wilson(successes, total)
    assert found == pytest.approx((low, high), abs=1e-4)


def test_wilson_with_no_messages_is_undefined():
    assert all(math.isnan(value) for value in evaluate.wilson(0, 0))


def test_rate_keeps_counts_beside_the_share():
    assert evaluate.rate(1, 4) == {
        "value": 0.25,
        "ci_low": pytest.approx(0.0456, abs=1e-4),
        "ci_high": pytest.approx(0.6994, abs=1e-4),
        "successes": 1,
        "n": 4,
    }


# --- Metrics on tiny tables ------------------------------------------------------


def test_per_intent_by_hand():
    table = evaluate.per_intent(
        ["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b", "c"]
    )
    assert list(table.columns) == evaluate.PER_INTENT_COLUMNS
    assert table["precision"].to_list() == [1.0, 0.666667, 0.0]
    assert table["recall"].to_list() == [0.5, 1.0, 0.0]
    assert table["f1"].to_list() == [0.666667, 0.8, 0.0]
    assert table["support"].to_list() == [2, 2, 0]


def test_macro_f1_by_hand():
    # The mean of 2/3 and 0.8 over the two intents.
    found = evaluate.macro_f1(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert found == pytest.approx((2 / 3 + 0.8) / 2)


def test_team_confusion_by_hand():
    table = evaluate.team_confusion(["X", "X", "Y"], ["X", "Y", "Y"], ["X", "Y", "Z"])
    assert list(table.columns) == ["true_team", "X", "Y", "Z"]
    assert table.values.tolist() == [["X", 1, 1, 0], ["Y", 0, 1, 0], ["Z", 0, 0, 0]]


def test_confused_pairs_by_hand():
    true = ["a", "a", "b", "c", "c", "d"]
    predicted = ["b", "b", "a", "b", "a", "d"]
    table = evaluate.confused_pairs(true, predicted)
    assert list(table.columns) == evaluate.PAIR_COLUMNS
    assert table.values.tolist() == [
        ["a", "b", 2, 1, 3],
        ["a", "c", 0, 1, 1],  # a tie with (b, c), broken by names
        ["b", "c", 0, 1, 1],
    ]
    assert len(evaluate.confused_pairs(true, predicted, count=2)) == 2


def test_calibration_by_hand():
    scores = [0.05, 0.1, 0.95, 1.0, 0.55, math.nan]
    correct = [False, True, True, False, True, False]
    table = evaluate.calibration(scores, correct)
    assert list(table.columns) == evaluate.CALIBRATION_COLUMNS
    assert table["count"].to_list() == [1, 1, 0, 0, 0, 1, 0, 0, 0, 2]
    assert table["bin_low"].to_list() == [i / 10 for i in range(10)]
    assert table.loc[9, "mean_score"] == pytest.approx(0.975)
    assert table.loc[9, "accuracy"] == 0.5
    assert table.loc[1, "accuracy"] == 1.0
    assert math.isnan(table.loc[2, "accuracy"])  # an empty bin


def test_bootstrap_is_repeatable_and_holds_the_point_value():
    generator = np.random.default_rng(0)
    labels = ["a", "b", "c"]
    true = np.repeat(labels, 40)
    predicted = np.where(generator.random(120) < 0.8, true, "a")
    first = evaluate.bootstrap_macro_f1(true, predicted, labels, resamples=200)
    assert first == evaluate.bootstrap_macro_f1(true, predicted, labels, resamples=200)
    low, high = first
    assert 0 <= low <= evaluate.macro_f1(true, predicted, labels) <= high <= 1


@pytest.mark.parametrize(
    "value, direction, bound, met",
    [
        (0.87, ">=", 0.87, True),
        (0.869, ">=", 0.87, False),
        (0.015, "<=", 0.015, True),
        (0.016, "<=", 0.015, False),
        (math.nan, "<=", 0.015, False),
    ],
)
def test_met_is_judged_on_the_point_value(value, direction, bound, met):
    assert evaluate.is_met(value, direction, bound) is met


def test_expectations_table():
    values = {
        e.key: {"value": e.bound, "ci_low": 0.0, "ci_high": 1.0, "n": 9}
        for e in evaluate.EXPECTATIONS
    }
    table = evaluate.expectations(values, {"macro_f1": 0.888})
    assert list(table.columns) == evaluate.EXPECTATION_COLUMNS
    assert table["met"].all()
    assert table.loc[0, "training_ours"] == 0.888
    assert math.isnan(table.loc[6, "training_ours"])


def _contract_number(text: str) -> float:
    number = float(re.search(r"\d+(\.\d+)?", text).group())
    return number / 100 if "%" in text.split("(")[0] else number


def test_expectations_equal_the_contract_table():
    lines = CONTRACT.read_text(encoding="utf-8").splitlines()
    assert len(evaluate.EXPECTATIONS) == 7
    for expected in evaluate.EXPECTATIONS:
        rows = [line for line in lines if line.startswith(f"| {expected.label} |")]
        assert len(rows) == 1, expected.label
        _, training, wanted = [cell.strip() for cell in rows[0].strip("|").split("|")]
        words = {"at least": ">=", "at most": "<="}
        assert words[" ".join(wanted.split()[:2])] == expected.direction
        assert _contract_number(wanted) == pytest.approx(expected.bound)
        assert _contract_number(training) == pytest.approx(expected.contract_training)


def test_training_values_are_read_from_results():
    values = evaluate.training_values()
    saved = json.loads(evaluate.THRESHOLDS_PATH.read_text(encoding="utf-8"))["summary"]
    assert values["coverage"] == saved["coverage"]
    assert values["security_auto_routed"] == saved["security_auto_routed"]
    assert 0.8 < values["macro_f1"] < 1
    assert "oos_auto_routed" not in values


# --- Failure rules and reasons ---------------------------------------------------


def _row(
    message_id, status, true_team, team, true_intent, intent, top, score, security
):
    return {
        "message_id": message_id,
        "text": f"text {message_id}",
        "true_intent": true_intent,
        "predicted_intent": intent,
        "true_team": true_team,
        "suggested_team": team,
        "top_intent_score": top,
        "team_score": score,
        "security_score": 0.0,
        "status": status,
        "reason": "",
        "is_security": security,
    }


def test_failure_rules_pick_and_order_rows():
    frame = pd.DataFrame(
        [
            _row("t1", AUTO_ROUTE, "Cards", "Fees", "a", "b", 0.7, 0.70, False),
            _row("t2", AUTO_ROUTE, "Cards", "Fees", "a", "b", 0.9, 0.90, False),
            _row("t3", AUTO_ROUTE, "Cards", "Fees", "a", "b", 0.9, 0.90, False),
            _row("t4", AUTO_ROUTE, "Cards", "Cards", "s", "s", 0.8, 0.95, True),
            _row("t5", REVIEW, "Cards", "Fees", "a", "b", 0.99, 0.40, False),
            _row("t6", URGENT, "Cards", "Cards", "s", "s", 0.5, 0.50, True),
            _row("t7", INVALID, "Cards", "", "a", "", math.nan, 0.0, False),
        ]
    )
    table = evaluate.failures(frame, limit=2)
    assert list(table.columns) == evaluate.FAILURE_COLUMNS
    picked = list(zip(table["rule"], table["message_id"]))
    assert picked == [
        ("wrong_team_auto_routed", "t2"),  # 0.90 tie broken by id
        ("wrong_team_auto_routed", "t3"),
        ("security_auto_routed", "t4"),  # every row, not limited
        ("confident_wrong_intent", "t5"),  # Review rows count; Invalid never
        ("confident_wrong_intent", "t2"),
    ]


def test_reasons_without_numbers_are_counted_together():
    def result(status, reason):
        return evaluate.TriageResult(None, None, None, None, status, reason, None, "v")

    results = [
        result(AUTO_ROUTE, "Team score 0.951 reaches the routing threshold 0.652."),
        result(AUTO_ROUTE, "Team score 0.700 reaches the routing threshold 0.652."),
        result(REVIEW, "Team score 0.400 is below the routing threshold 0.652."),
        result(URGENT, "Security score 0.33 reaches the security threshold 0.18."),
        result(URGENT, "Mentions fraud."),
        result(INVALID, "The message has 1,200 characters; the limit is 1,000."),
    ]
    table = evaluate.status_reasons(results)
    assert list(table.columns) == evaluate.OOS_COLUMNS
    assert table.values.tolist() == [
        [URGENT, "Mentions fraud.", 1],
        [URGENT, "Security score reaches the security threshold", 1],
        [REVIEW, "Team score below the routing threshold", 1],
        [AUTO_ROUTE, "Team score reaches the routing threshold", 2],
        [INVALID, "Message over the length limit", 1],
    ]
    assert evaluate.status_counts(results) == {
        URGENT: 2,
        REVIEW: 1,
        AUTO_ROUTE: 2,
        INVALID: 1,
    }


# --- The guard -------------------------------------------------------------------

HEAD = "a" * 40


def test_guard_passes_at_the_tagged_commit(tmp_path):
    assert evaluate.guard_problems(HEAD, HEAD, "", tmp_path / "test") == []


@pytest.mark.parametrize(
    "tagged, porcelain, exists, words",
    [
        (HEAD, " M src/triage/policy.toml\n", False, "not clean"),
        (HEAD, "?? notes.txt\n", False, "not clean"),
        ("b" * 40, "", False, "not the commit tagged"),
        (None, "", False, "does not exist"),
        (HEAD, "", True, "already exist"),
    ],
)
def test_guard_refuses(tmp_path, tagged, porcelain, exists, words):
    folder = tmp_path / "test"
    if exists:
        folder.mkdir()
    problems = evaluate.guard_problems(HEAD, tagged, porcelain, folder)
    assert len(problems) == 1
    assert words in problems[0]


def test_the_one_run_left_its_results():
    """Before the run (S11a) this checked that no results existed. After it
    (S11b) the frozen results must be complete and name the tagged commit.
    Tags are not checked here: CI clones have none."""
    names = sorted(path.name for path in evaluate.RESULTS_DIR.iterdir())
    assert names == sorted(
        [
            "metrics.json",
            "expectations.csv",
            "per_intent.csv",
            "team_confusion.csv",
            "confused_pairs.csv",
            "calibration.csv",
            "failures.csv",
            "oos.csv",
        ]
    )
    metrics = json.loads(
        (evaluate.RESULTS_DIR / "metrics.json").read_text(encoding="utf-8")
    )
    frozen = metrics["frozen"]
    assert frozen["tag"] == evaluate.TAG
    assert re.fullmatch(r"[0-9a-f]{40}", frozen["commit"])
    assert frozen["data_sha256"]["clinc150_oos_test"] == evaluate.CLINC_SHA256
    rows = pd.read_csv(evaluate.RESULTS_DIR / "expectations.csv")
    assert rows["measure"].to_list() == [e.key for e in evaluate.EXPECTATIONS]


def test_the_results_belong_to_the_current_rules_and_data():
    """Results describe the frozen system; a later change to the settings,
    team map, rules or data would make them describe another one."""
    metrics = json.loads(
        (evaluate.RESULTS_DIR / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["frozen"]["computed_from"] == evaluate.fingerprint()


# --- CLINC150 --------------------------------------------------------------------


def test_clinc_file_passes_its_hash_check():
    frame = evaluate.load_clinc()
    assert frame.shape == (1000, 1)


def test_a_changed_clinc_file_is_refused(tmp_path):
    copy = tmp_path / "oos_test.csv"
    copy.write_bytes(evaluate.CLINC_PATH.read_bytes() + b"extra\n")
    with pytest.raises(RawDataError, match="wrong SHA-256"):
        evaluate.load_clinc(copy)


def test_clinc_source_notes_repeat_the_hash():
    notes = (evaluate.CLINC_PATH.parent / "SOURCE.md").read_text(encoding="utf-8")
    assert evaluate.CLINC_SHA256 in notes
    assert "828f8093932c8fe6ca7936c3d2e52903b1c523de" in notes
    assert "CC BY 3.0" in notes


# --- Sensitivity rows ------------------------------------------------------------


def test_overlap_rows_are_added_back_without_repeats(data):
    removed = pd.read_csv(evaluate.REMOVED_PATH, dtype=str, keep_default_na=False)
    overlap = removed[removed["step"] == "1"]
    wider = evaluate.with_overlap_rows(data, load_raw("train"), removed)

    assert len(overlap) == 25
    assert len(wider) == len(data) + 25
    added = wider.tail(25)
    assert added["message_id"].to_list() == overlap["message_id"].to_list()
    assert added["intent"].to_list() == overlap["intent"].to_list()
    # Appending equals preparing without step 1: no key appears twice.
    assert not wider["text_raw"].map(matching_key).duplicated().any()


# --- Scoring agrees with the app -------------------------------------------------


@pytest.fixture(scope="module")
def stand_in(data):
    """Training messages in the raw test layout, plus odd ones, so every
    status appears. Never test messages."""
    rows = data.groupby("intent").head(3)
    extra = pd.DataFrame(
        {
            "text": ["", "   ", "Привет, как дела у моей карты сегодня", "x" * 1001],
            "category": ["card_arrival"] * 4,
        }
    )
    frame = pd.DataFrame({"text": rows["text_raw"], "category": rows["intent"]})
    return pd.concat([frame, extra], ignore_index=True)


def test_measuring_code_and_app_agree(service, stand_in):
    team_map = evaluate.load_team_map()
    texts, intents = stand_in["text"].to_list(), stand_in["category"].to_list()
    scoring = evaluate.score_messages(service, texts, intents, team_map)
    policy = service.policy
    implied = evaluate.statuses_from_scored(
        scoring.scored, policy.security_threshold, policy.routing_threshold
    )
    given = [result.status for result in scoring.results]
    assert list(implied) == given
    assert {URGENT, REVIEW, AUTO_ROUTE, INVALID} <= set(given)
    evaluate.check_agreement(scoring, policy, "stand-in")


def test_disagreement_stops_without_message_text(service, stand_in):
    team_map = evaluate.load_team_map()
    texts, intents = stand_in["text"].to_list(), stand_in["category"].to_list()
    scoring = evaluate.score_messages(service, texts, intents, team_map)
    other = DecisionPolicy(
        service.policy.rules, service.policy.security_intents, 0.18, 0.0
    )
    with pytest.raises(EvaluationError, match="Nothing was written") as error:
        evaluate.check_agreement(scoring, other, "stand-in")
    assert not any(text and text in str(error.value) for text in texts)


def test_outputs_have_the_expected_columns(service, stand_in, data, tmp_path):
    clinc = pd.DataFrame({"text": ["What's the weather like?", "Play some music"]})
    metrics, tables = evaluate.evaluate(
        service, stand_in, clinc, service, data["intent"]
    )
    assert set(tables) == {
        "expectations.csv",
        "per_intent.csv",
        "team_confusion.csv",
        "confused_pairs.csv",
        "calibration.csv",
        "failures.csv",
        "oos.csv",
    }
    assert list(tables["expectations.csv"].columns) == evaluate.EXPECTATION_COLUMNS
    assert len(tables["expectations.csv"]) == 7
    assert len(tables["per_intent.csv"]) == 77
    assert tables["team_confusion.csv"].shape == (6, 7)
    assert len(tables["confused_pairs.csv"]) <= evaluate.CONFUSED_PAIRS
    assert len(tables["calibration.csv"]) == evaluate.CALIBRATION_BINS
    assert list(tables["failures.csv"].columns) == evaluate.FAILURE_COLUMNS
    assert list(tables["oos.csv"].columns) == evaluate.OOS_COLUMNS
    assert tables["oos.csv"]["count"].sum() == 2

    test = metrics["test"]
    assert test["messages"] == len(stand_in)
    assert sum(test["status_counts"].values()) == len(stand_in)
    assert test["review_reasons"][INVALID] == 3  # empty, blank, too long
    assert test["macro_f1"]["ci_low"] <= test["macro_f1"]["value"]
    assert {"dummy", "oos", "sensitivity"} <= set(metrics)

    evaluate.write_results(evaluate._clean(metrics), tables, tmp_path / "test")
    written = sorted(path.name for path in (tmp_path / "test").iterdir())
    assert written == sorted([*tables, "metrics.json"])
    json.loads((tmp_path / "test" / "metrics.json").read_text(encoding="utf-8"))

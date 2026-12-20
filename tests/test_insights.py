"""The numbers Model Insights shows are the numbers in ``results/``, and the
Try a Message examples keep their statuses.
"""

import csv
import json
from dataclasses import asdict

import pytest

from triage import insights
from triage.examples import EXAMPLES
from triage.insights import InsightsError
from triage.policy import AUTO_ROUTE, REVIEW, URGENT
from triage.train import FINAL_SETTINGS


def file_rows(path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def assert_same_values(table, rows):
    assert len(table) == len(rows)
    for name in table.columns:
        assert table[name].to_list() == [float(row[name]) for row in rows]


def test_comparison_has_the_four_classifiers_and_the_chosen_pipeline():
    table = insights.model_comparison()
    assert list(table["final"]) == [False] * 4 + [True]
    assert sorted(table["model"][:4]) == sorted(insights.CLASSIFIERS)
    assert table["settings"].iloc[4] == asdict(FINAL_SETTINGS)


def test_comparison_values_equal_the_file():
    saved = file_rows(insights.EXPERIMENTS_PATH)
    wanted = [r for r in saved if r["step"] == "2" and r["question"] == "classifier"]
    wanted += [r for r in saved if r["step"] == "3" and r["chosen"] == "True"]
    table = insights.model_comparison()
    for name in ("macro_f1_mean", "macro_f1_std"):
        assert table[name].to_list() == [float(row[name]) for row in wanted]
    accuracy = table["team_accuracy"].astype(object).fillna("").to_list()
    assert accuracy == [
        float(row["team_accuracy"]) if row["team_accuracy"] else "" for row in wanted
    ]
    assert table["note"].to_list() == [row["note"] for row in wanted]


def test_starting_point_is_read_from_the_file():
    start = insights.starting_point()
    assert {"ngram_max", "stemmer", "alpha"} <= set(start)
    assert start != asdict(FINAL_SETTINGS)


def test_curve_holds_every_row_that_routes_something():
    curve = insights.routing_curve()
    saved = [
        row for row in file_rows(insights.CURVE_PATH) if int(row["auto_routed"]) > 0
    ]
    assert list(curve.columns) == insights.CURVE_COLUMNS
    assert_same_values(curve, saved)


def test_stability_equals_the_file():
    table = insights.stability()
    assert list(table.columns) == insights.STABILITY_COLUMNS
    assert len(table) == 5
    assert_same_values(table, file_rows(insights.STABILITY_PATH))


def test_summary_and_chosen_point():
    saved = json.loads(insights.THRESHOLDS_PATH.read_text(encoding="utf-8"))
    summary = insights.thresholds_summary()
    assert summary["routing_threshold"] == saved["routing_threshold"]
    assert summary["security_target"] == saved["targets"]["security_caught"]
    for key in insights.SUMMARY_KEYS:
        assert summary[key] == saved["summary"][key]

    point = insights.chosen_point(insights.routing_curve(), summary)
    assert point["coverage"] == summary["coverage"]
    assert point["wrong_team_rate"] == summary["wrong_team_rate"]


READERS = {
    "EXPERIMENTS_PATH": insights.model_comparison,
    "CURVE_PATH": insights.routing_curve,
    "STABILITY_PATH": insights.stability,
    "THRESHOLDS_PATH": insights.thresholds_summary,
}


@pytest.mark.parametrize("name", READERS)
def test_a_missing_file_gives_a_clear_message(name, tmp_path, monkeypatch):
    monkeypatch.setattr(insights, name, tmp_path / "gone.csv")
    with pytest.raises(InsightsError, match=r"results/gone.csv is missing\. Run "):
        READERS[name]()


@pytest.mark.parametrize(
    "name, content, message",
    [
        ("EXPERIMENTS_PATH", b"a\n1\n", "wrong columns"),
        ("CURVE_PATH", b"a\n1\n", "wrong columns"),
        ("STABILITY_PATH", b"", "could not be read"),
        ("THRESHOLDS_PATH", b"{", "damaged"),
        ("THRESHOLDS_PATH", b"{}", "damaged"),
    ],
)
def test_a_broken_file_gives_a_clear_message(
    name, content, message, tmp_path, monkeypatch
):
    path = tmp_path / "broken"
    path.write_bytes(content)
    monkeypatch.setattr(insights, name, path)
    with pytest.raises(InsightsError, match=message):
        READERS[name]()


STATUSES = [AUTO_ROUTE, URGENT, URGENT, REVIEW, REVIEW, URGENT]


@pytest.mark.parametrize("example, status", list(zip(EXAMPLES, STATUSES, strict=True)))
def test_example_status_with_the_full_model(service, example, status):
    assert service.triage(example).status == status


def test_withdrawal_example_is_urgent_from_the_score_not_a_word(service):
    assert service.triage(EXAMPLES[-1]).reason.startswith("Security score")

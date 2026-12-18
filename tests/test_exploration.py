"""Protect the checks and verdicts of the six questions.

The pass and fail edges use invented numbers. Only the report test reads the
committed results.
"""

import pandas as pd
import pytest

from analysis.build import OUTPUTS_DIR
from analysis.effects import difference
from analysis.exploration import (
    ALL_OTHERS,
    APPROVED,
    DROPPED,
    FAIL,
    NOT_APPLICABLE,
    NOT_DONE,
    PASS,
    REWORDED,
    _judge_q3,
    _judge_q4,
    _judge_q5,
    compare,
    disappears,
    holds_under_variant,
    q5_pairs,
    second_checks,
    two_thirds,
    verdict,
)
from analysis.samples import ROOT
from banking_data.prepare import load_prepared


@pytest.mark.parametrize(
    "passing, total, expected",
    [
        (2, 3, True),
        (16, 23, True),
        (15, 23, False),
        (8, 12, True),
        (7, 12, False),
        (0, 0, False),
    ],
)
def test_two_thirds(passing, total, expected):
    assert two_thirds(passing, total) is expected


@pytest.mark.parametrize(
    "check_2, check_3, check_4, lost, expected",
    [
        (PASS, True, True, False, APPROVED),
        (NOT_APPLICABLE, True, True, None, APPROVED),
        (NOT_DONE, True, True, False, REWORDED),
        (PASS, False, True, False, REWORDED),
        (PASS, True, True, True, REWORDED),
        (PASS, True, False, False, DROPPED),
        (FAIL, True, True, False, DROPPED),
        (NOT_DONE, False, False, True, DROPPED),
    ],
)
def test_verdict(check_2, check_3, check_4, lost, expected):
    assert verdict(check_2, check_3, check_4, lost) == expected


def test_check_4_needs_the_sign_the_interval_and_a_similar_size():
    main = difference(400, 1000, 200, 1000)

    assert holds_under_variant(main, difference(300, 1000, 200, 1000))  # half
    assert holds_under_variant(main, difference(600, 1000, 200, 1000))  # double
    assert not holds_under_variant(main, difference(290, 1000, 200, 1000))
    assert not holds_under_variant(main, difference(610, 1000, 200, 1000))
    assert not holds_under_variant(main, difference(200, 1000, 400, 1000))  # sign
    # Same size, but too few messages to stay clear of 0.
    assert not holds_under_variant(main, difference(4, 10, 2, 10))


def toy_comparison(higher_hits: list[int], lower_hits: int):
    """Intents of 100 messages each: some in "high", one in "low"."""
    intents = [(f"h{number}", "high", hits) for number, hits in enumerate(higher_hits)]
    intents.append(("l", "low", lower_hits))
    records = [
        (intent, category, message < hits)
        for intent, category, hits in intents
        for message in range(100)
    ]
    rows = pd.DataFrame(records, columns=["intent", "category", "flag"])
    return compare(rows, rows["flag"], "high", "low")


def test_compare_counts_intents_above_the_lower_share():
    found = toy_comparison([50, 40, 5], lower_hits=10)

    assert found.counts == (95, 300, 10, 100)
    assert (found.intents_above, found.intents, found.check_3) == (2, 3, True)
    assert not toy_comparison([80, 10, 5], lower_hits=10).check_3


def test_compare_against_all_other_messages():
    rows = pd.DataFrame(
        {
            "intent": list("abc"),
            "category": ["x", "y", "z"],
            "flag": [True, True, False],
        }
    )

    assert compare(rows, rows["flag"], "x", ALL_OTHERS).counts == (1, 1, 1, 2)


def test_a_finding_disappears_when_it_needs_the_check_intents():
    main = toy_comparison([50, 40, 30], lower_hits=10)

    assert not disappears(main, toy_comparison([20, 20, 20], lower_hits=10))
    assert disappears(main, toy_comparison([11, 11, 11], lower_hits=10))  # near 0
    assert disappears(main, toy_comparison([2, 2, 2], lower_hits=10))  # sign
    assert disappears(main, toy_comparison([90, 5, 5], lower_hits=10))  # check 3


def half_table(main: list[bool], removed: list[bool], reduced: list[bool]):
    scopes = ["All messages", "a", "b"]
    return pd.DataFrame(
        [
            (variant, scope, holds)
            for variant, values in (
                ("main", main),
                ("hidden_words_removed", removed),
                ("without_check_intents", reduced),
            )
            for scope, holds in zip(scopes, values)
        ],
        columns=["variant", "scope", "holds"],
    )


def test_q3_judges():
    yes = [True, True, True]

    assert _judge_q3(half_table(yes, yes, yes))[:3] == (True, True, False)
    assert not _judge_q3(half_table([True, False, True], yes, yes)).check_3
    # Check 4 includes the statement over all messages.
    assert not _judge_q3(half_table(yes, [False, True, True], yes)).check_4
    assert _judge_q3(half_table(yes, yes, [True, False, True])).lost_without_check


def test_q4_check_4_judges_only_the_compared_intents():
    table = pd.DataFrame(
        {
            "own_words": [3, 3, 2],
            "shared_by_rankings": [6, 6, 0],
            "compared": [True, True, False],
        }
    )
    found = _judge_q4(table)

    assert (found.check_3, found.check_4) == (True, True)
    assert not _judge_q4(table.assign(own_words=[3, 2, 2])).check_3
    assert not _judge_q4(table.assign(shared_by_rankings=[6, 5, 9])).check_4


def closest_from(pairs: list[tuple[str, str]], score: float = 0.95) -> pd.DataFrame:
    """One closest-message row per pair, with ids made up for it."""
    return pd.DataFrame(
        [
            (f"m-{number:02}a", first, f"m-{number:02}b", second, score)
            for number, (first, second) in enumerate(pairs)
        ],
        columns=["message_id", "intent", "closest_id", "closest_intent", "score"],
    )


def test_q5_joins_both_orders_and_breaks_ties_by_name():
    table = q5_pairs({"words": closest_from([("b", "a"), ("a", "b"), ("c", "d")])})
    at_main = table[table["threshold"] == 0.85]

    assert at_main[["rank", "intent_a", "intent_b", "pairs"]].values.tolist() == [
        [1, "a", "b", 2],
        [2, "c", "d", 1],
    ]
    tied = q5_pairs({"words": closest_from([("y", "z"), ("c", "d")])})
    assert tied[tied["threshold"] == 0.85]["intent_a"].tolist() == ["c", "y"]


def test_q5_check_3_fails_above_one_third():
    def table(pairs):
        return q5_pairs({"words": closest_from(pairs)})

    others = [("c", "d"), ("e", "f"), ("g", "h"), ("i", "j")]
    assert _judge_q5(table([("a", "b")] * 2 + others)).check_3  # 2 of 6
    assert not _judge_q5(table([("a", "b")] * 3 + others)).check_3  # 3 of 7


def test_missing_label_files_mean_not_done(tmp_path):
    checks = second_checks(load_prepared(), tmp_path)

    assert checks == {
        "Q1": NOT_DONE,
        "Q2": NOT_DONE,
        "Q3": NOT_APPLICABLE,
        "Q4": NOT_APPLICABLE,
        "Q5": NOT_DONE,
        "Q6": NOT_DONE,
    }


def test_the_report_table_matches_the_check_results():
    checks = pd.read_csv(OUTPUTS_DIR / "q_checks.csv", encoding="utf-8", dtype=str)
    report = (ROOT / "analysis" / "report.md").read_text(encoding="utf-8")
    section = report.split("## Questions tested")[1]
    table = {
        cells[0].split()[0]: (cells[1], cells[2])
        for line in section.splitlines()
        if line.startswith("| Q")
        for cells in [[cell.strip() for cell in line.strip("|").split("|")]]
        if cells[0] != "Question"
    }

    expected = {}
    for row in checks.itertuples():
        results = [row.check_1, row.check_2, row.check_3, row.check_4, row.check_5]
        applying = [result for result in results if result != NOT_APPLICABLE]
        passed = f"{applying.count(PASS)} of {len(applying)}"
        expected[row.question] = (row.verdict, passed)
    assert table == expected

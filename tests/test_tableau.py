"""Prove the grain, keys and counts of the Tableau tables."""

import re

import pandas as pd
import pytest

from analysis.build import OUTPUTS_DIR
from analysis.categories import load_categories
from analysis.log_odds import intent_terms
from analysis.samples import ROOT
from analysis.similarity import closest_table
from analysis.tableau import MESSAGE_COLUMNS, PAIR_COLUMNS, TABLEAU_DIR, write_tableau
from banking_data.prepare import load_prepared

NAMES = (
    "messages.csv",
    "intents.csv",
    "intent_terms.csv",
    "overlap_pairs.csv",
    "preparation_steps.csv",
    "vocabulary_coverage.csv",
)
KEYS = {
    "messages.csv": ["message_id"],
    "intents.csv": ["intent"],
    "intent_terms.csv": ["intent", "term"],
    "overlap_pairs.csv": ["pair_id"],
    "preparation_steps.csv": ["step"],
    "vocabulary_coverage.csv": ["scope", "k"],
}
BOOLEANS = {
    "messages.csv": MESSAGE_COLUMNS[MESSAGE_COLUMNS.index("has_negation") :],
    "intents.csv": ["negation_in_name"],
    "intent_terms.csv": ["hidden", "own_word"],
}


def read(path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def output(name: str) -> pd.DataFrame:
    return read(OUTPUTS_DIR / name)


def build(prepared, categories, folder) -> None:
    write_tableau(
        prepared,
        categories,
        closest_table(prepared, "words"),
        intent_terms(prepared),
        folder,
    )


@pytest.fixture(scope="module")
def prepared():
    return load_prepared()


@pytest.fixture(scope="module")
def builds(prepared, tmp_path_factory):
    """Build twice, the second time from reversed input rows."""
    categories = load_categories()
    folders = tmp_path_factory.mktemp("first"), tmp_path_factory.mktemp("second")
    build(prepared, categories, folders[0])
    build(prepared.iloc[::-1], categories.iloc[::-1], folders[1])
    return folders


@pytest.fixture(scope="module")
def tables(builds):
    return {name: read(builds[0] / name) for name in NAMES}


def test_builds_are_identical_and_committed(builds):
    assert {path.name for path in TABLEAU_DIR.glob("*.csv")} == set(NAMES)
    for name in NAMES:
        content = (builds[0] / name).read_bytes()
        assert content == (builds[1] / name).read_bytes(), name
        assert content == (TABLEAU_DIR / name).read_bytes(), (
            f"{name} is stale: run python -m analysis.build"
        )
        assert content.startswith(b"\xef\xbb\xbf"), name
        assert b"\r" not in content, name


def test_row_counts(tables):
    assert len(tables["messages.csv"]) == 9948
    assert len(tables["intents.csv"]) == 77
    assert tables["intents.csv"]["category"].nunique() == 4
    assert len(tables["preparation_steps.csv"]) == 4

    pairs = tables["overlap_pairs.csv"]
    counts = output("similarity_counts.csv")
    counts = counts[(counts["setting"] == "words") & (counts["unit"] == "pairs")]
    assert pairs["score"].min() >= counts["threshold"].min()
    for row in counts.itertuples():
        assert (pairs["score"] >= row.threshold).sum() == row.count


@pytest.mark.parametrize("name", NAMES)
def test_keys_are_unique(name, tables):
    assert not tables[name].duplicated(KEYS[name]).any()


def test_every_intent_is_in_intents(tables):
    known = set(tables["intents.csv"]["intent"])
    pairs = tables["overlap_pairs.csv"]

    assert set(tables["messages.csv"]["intent"]) == known
    assert set(tables["intent_terms.csv"]["intent"]) <= known
    assert set(pairs["intent_a"]) | set(pairs["intent_b"]) <= known


def test_pairs_are_unordered_and_between_two_intents(tables):
    pairs = tables["overlap_pairs.csv"]

    assert list(pairs.columns) == PAIR_COLUMNS
    assert (pairs["intent_a"] != pairs["intent_b"]).all()
    assert (pairs["message_id_a"] < pairs["message_id_b"]).all()
    assert not pairs.duplicated(["message_id_a", "message_id_b"]).any()


def test_only_training_messages(prepared, tables):
    messages, pairs = tables["messages.csv"], tables["overlap_pairs.csv"]
    ids = set(prepared["message_id"])
    paired = set(pairs["message_id_a"]) | set(pairs["message_id_b"])

    assert set(messages["message_id"]) == ids
    assert paired <= ids
    assert not any(value.startswith("test-") for value in ids)
    assert list(messages.columns) == MESSAGE_COLUMNS


def test_booleans_and_shares(tables):
    for name, columns in BOOLEANS.items():
        for column in columns:
            assert tables[name][column].dtype == bool, column
    for name, table in tables.items():
        for column in table.filter(like="share"):
            if column.startswith("share"):
                assert table[column].between(0, 1).all(), column
                assert (table[column].round(6) == table[column]).all(), column


def test_intent_totals_agree_with_messages(tables):
    messages = tables["messages.csv"]
    intents = tables["intents.csv"].set_index("intent")
    by_intent = messages.groupby("intent")

    assert (intents["messages"] == by_intent.size()).all()
    for total, flag in (
        ("negation", "has_negation"),
        ("states_time", "states_time"),
        ("stated_duration", "stated_duration"),
        ("time_point", "time_point"),
        ("timing_question", "timing_question"),
        ("question_mark", "has_question_mark"),
        ("two_or_more_sentences", "two_or_more_sentences"),
        ("money", "has_money_amount"),
    ):
        assert (intents[total] == by_intent[flag].sum()).all(), total


@pytest.mark.parametrize(
    "name, theirs, ours",
    [
        ("q1_negation_intent.csv", "share_negation", "share_negation"),
        ("q2_time_intent.csv", "share_time", "share_states_time"),
        ("q6_money_intent.csv", "share_money", "share_money"),
    ],
)
def test_intent_shares_equal_the_question_outputs(name, theirs, ours, tables):
    expected = output(name).set_index("intent")[theirs].sort_index()
    found = tables["intents.csv"].set_index("intent")[ours].sort_index()

    assert found.tolist() == expected.tolist()


@pytest.mark.parametrize(
    "name, theirs, ours",
    [
        ("q1_negation_category.csv", "share_negation", "negation"),
        ("q2_time_group.csv", "share_time", "states_time"),
    ],
)
def test_category_ratio_of_sums(name, theirs, ours, tables):
    """The dashboard's SUM(count) / SUM(messages) gives the reported shares."""
    sums = tables["intents.csv"].groupby("category")[[ours, "messages"]].sum()
    expected = output(name).set_index("category")[theirs]

    for category, row in sums.iterrows():
        assert round(row[ours] / row["messages"], 6) == expected[category]


def test_negation_name_filter_gives_the_reported_gap(tables):
    intents = tables["intents.csv"]
    sums = intents[~intents["negation_in_name"]].groupby("category")[
        ["negation", "messages"]
    ].sum()
    shares = sums["negation"] / sums["messages"]
    gap = 100 * (shares["Failure or delay"] - shares["Information & requests"])
    found = output("q_differences.csv")
    row = found[
        (found["question"] == "Q1") & (found["variant"] == "without_negation_in_name")
    ]

    assert gap == pytest.approx(row["diff_pp"].item(), abs=1e-5)


def test_intent_pairs_equal_q5(tables):
    pairs = tables["overlap_pairs.csv"]
    found = pairs[pairs["score"] >= 0.85]["intent_pair"].value_counts()
    q5 = output("q5_intent_pairs.csv")
    q5 = q5[(q5["setting"] == "words") & (q5["threshold"] == 0.85)]
    expected = dict(zip(q5["intent_a"] + " + " + q5["intent_b"], q5["pairs"]))

    assert found.to_dict() == expected


def test_shown_words_equal_q4(tables):
    terms = tables["intent_terms.csv"]
    shown = terms[terms["rank_shown"] <= 10].sort_values(["intent", "rank_shown"])
    q4 = output("q4_top_words.csv")
    q4 = q4[q4["ranking"] == "standardised"].sort_values(["intent", "position"])

    columns = ["intent", "term", "own_word"]
    assert shown[columns].values.tolist() == (
        q4[["intent", "word", "only_here"]].values.tolist()
    )


def test_coverage_curve_reaches_half_at_the_q3_word_count(tables):
    curve = tables["vocabulary_coverage.csv"]
    half = curve[curve["share_of_uses"] >= 0.5].groupby("scope")["k"].min()
    q3 = output("q3_half_coverage.csv")
    expected = q3[q3["variant"] == "main"].set_index("scope")["k"]

    assert half.to_dict() == expected.to_dict()


def test_specification_quotes_the_report():
    """A dashboard caption must not drift from the approved wording."""
    report = (ROOT / "analysis" / "report.md").read_text(encoding="utf-8")
    spec = (TABLEAU_DIR / "README.md").read_text(encoding="utf-8")
    spec = " ".join(spec.split())
    quoted = re.findall(r"^\*\*(?:Finding|Caveat):\*\* (.+)$", report, re.MULTILINE)

    assert len(quoted) == 12
    for sentence in quoted:
        assert sentence in spec, sentence

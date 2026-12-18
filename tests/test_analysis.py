"""Protect the category mapping, the time rules, the samples and the scorer.

Every message here is written by hand. None comes from the test set.
"""

import re
from pathlib import Path

import pandas as pd
import pytest

from analysis.build import label_report, main
from analysis.categories import (
    CATEGORIES_PATH,
    CategoryError,
    load_categories,
)
from analysis.contractions import contraction_counts
from analysis.labels import (
    LabelError,
    read_labels,
    read_mapping_labels,
    score_mapping,
    score_time,
)
from analysis.samples import (
    MAPPING_FILE,
    SAMPLES_DIR,
    TIME_FILE,
    mapping_sample,
    time_sample,
    write_samples,
)
from analysis.time_rules import time_kinds
from banking_data.prepare import load_prepared
from banking_data.text import text_analysis

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def prepared():
    return load_prepared()


@pytest.fixture(scope="module")
def categories():
    return load_categories()


# Categories.


def test_mapping_covers_every_prepared_intent_once(prepared, categories):
    assert len(categories) == 77
    assert categories["intent"].is_unique
    assert set(categories["intent"]) == set(prepared["intent"])


def test_mapping_counts(categories):
    assert categories["category"].value_counts().to_dict() == {
        "Information & requests": 36,
        "Failure or delay": 23,
        "Fees & amounts": 12,
        "Security": 6,
    }
    assert (categories["status"] == "Check").sum() == 16


def test_mapping_equals_the_contract(categories):
    text = (ROOT / "docs" / "contract" / "03-category-mapping.md").read_text(
        encoding="utf-8"
    )
    rows, category = set(), None
    for line in text.splitlines():
        if heading := re.match(r"## (.+) \(\d+\)$", line):
            category = heading.group(1)
        elif row := re.match(r"\| `([^`]+)` \| (.+?) \| (\*\*Check\*\*|Draft) \|$", line):
            intent, reason, status = row.groups()
            rows.add((intent, category, reason, status.strip("*")))

    assert set(categories.itertuples(index=False, name=None)) == rows


def test_unknown_category_is_rejected(tmp_path):
    path = tmp_path / "categories.csv"
    text = CATEGORIES_PATH.read_text(encoding="utf-8")
    path.write_text(text.replace("Security", "Safety", 1), encoding="utf-8")

    with pytest.raises(CategoryError, match="Safety"):
        load_categories(path)


# Text for word counts.


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Don't stop", "don't stop"),
        ("don\u2019t", "don't"),
        ("My card's gone.", "my card's gone"),
        ("'hello' customers' 'cards", "hello customers cards"),
        ("top-up of £5", "top up of pound 5"),
        ("the 90's", "the 90 s"),
    ],
)
def test_text_analysis_keeps_apostrophes_inside_words(text, expected):
    assert text_analysis(text) == expected


def test_contraction_counts():
    counts = contraction_counts(["i dont know", "don't don't", "its fine"])

    assert counts["dont"] == (1, 2)
    assert "its" not in counts


# Time rules.


@pytest.mark.parametrize(
    "text, expected",
    [
        ("It was a few days ago", ("stated_duration",)),
        ("I sent it last Friday", ("time_point",)),
        ("How much can I top up in a day?", ()),
        ("How long does it take?", ("timing_question",)),
        ("Still waiting after 24hrs", ("stated_duration",)),
        ("It takes 3 business days", ("stated_duration",)),
        ("I paid a week ago", ("stated_duration",)),
        ("Is there a monthly limit today?", ("time_point",)),
        ("Today's payment, when will it show? It's been 2 weeks",
         ("stated_duration", "time_point", "timing_question")),
        ("I holiday in Sundayville", ()),
    ],
)
def test_time_rules(text, expected):
    assert time_kinds(text_analysis(text)) == expected


# Samples.


def test_two_builds_give_identical_files(prepared, categories, tmp_path):
    write_samples(prepared, categories, tmp_path / "first")
    # A different row order must not change the draw.
    write_samples(prepared.iloc[::-1], categories.iloc[::-1], tmp_path / "second")

    for name in (MAPPING_FILE, TIME_FILE):
        first = (tmp_path / "first" / name).read_bytes()
        assert first == (tmp_path / "second" / name).read_bytes(), name
        assert first.startswith(b"\xef\xbb\xbf"), name
        assert b"\r" not in first, name
        committed = (SAMPLES_DIR / name).read_bytes()
        assert first == committed, f"{name} is stale: run python -m analysis.build"


def test_sample_sizes(prepared, categories, tmp_path):
    check = int((categories["status"] == "Check").sum())
    samples = write_samples(prepared, categories, tmp_path)
    mapping, time = samples[MAPPING_FILE], samples[TIME_FILE]

    sizes = mapping.groupby(["status", "intent"]).size()
    assert set(sizes["Draft"]) == {10}
    assert set(sizes["Check"]) == {20}
    assert len(mapping) == 10 * len(categories) + 10 * check
    assert time["group"].value_counts().to_dict() == {"matched": 100, "unmatched": 100}
    assert ((time["kinds"] != "") == (time["group"] == "matched")).all()
    assert (mapping["label"] == "").all() and (time["label"] == "").all()


# Labels.


def tiny_time_sample() -> pd.DataFrame:
    messages = ["2 days", "today", "how long", "hello", "soon", "the other day"]
    frame = pd.DataFrame(
        {
            "message_id": [f"train-{number}" for number in range(len(messages))],
            "text_display": messages,
            "text_analysis": messages,
        }
    )
    return time_sample(frame)


def fill(sample: pd.DataFrame, path: Path, answers: list[str], **options) -> Path:
    sample.assign(label=answers).to_csv(path, index=False, **options)
    return path


def test_missing_and_empty_labels_are_not_labelled_yet(tmp_path):
    sample = tiny_time_sample()

    _, missing = read_labels(tmp_path / "none.csv", sample, "kinds")
    empty_path = fill(sample, tmp_path / "empty.csv", [""] * 6, encoding="utf-8-sig")
    _, empty = read_labels(empty_path, sample, "kinds")

    assert str(missing) == str(empty) == "not labelled yet"
    assert not empty.complete


def test_partly_labelled_is_not_complete(tmp_path):
    sample = tiny_time_sample()
    path = fill(sample, tmp_path / "part.csv", ["yes"] + [""] * 5)

    _, progress = read_labels(path, sample, "kinds")

    assert str(progress) == "partly labelled: 1 of 6"
    assert not progress.complete


@pytest.mark.parametrize("separator", [",", ";"])
def test_time_score_from_an_excel_file(separator, tmp_path):
    sample = tiny_time_sample()
    answers = ["Yes", "yes ", "no", "no", "no", "yes"]
    # What Excel on Windows writes: a byte order mark, CRLF, maybe ";".
    path = fill(
        sample,
        tmp_path / "time.csv",
        answers,
        encoding="utf-8-sig",
        lineterminator="\r\n",
        sep=separator,
    )

    labelled, progress = read_labels(path, sample.iloc[:], "kinds")
    score = score_time(labelled)

    assert progress.complete
    assert (score.correct, score.matched) == (2, 3)
    assert not score.accepted
    assert (len(score.missed), score.unmatched) == (1, 3)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda frame: frame.assign(label="maybe"), "yes or no"),
        (lambda frame: frame.iloc[1:], "same messages"),
        (lambda frame: frame.assign(kinds="time_point"), "old question"),
        (lambda frame: frame.drop(columns="note"), "no column"),
    ],
)
def test_untrustworthy_label_files_are_rejected(change, message, tmp_path):
    sample = tiny_time_sample()
    path = tmp_path / "bad.csv"
    change(sample).to_csv(path, index=False)

    with pytest.raises(LabelError, match=message):
        read_labels(path, sample, "kinds")


def test_non_utf8_label_file_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_bytes("message_id,label,note,kinds\nx,yes,£,y\n".encode("cp1252"))

    with pytest.raises(LabelError, match="CSV UTF-8"):
        read_labels(path, tiny_time_sample(), "kinds")


def test_mapping_score_flags_intents_below_70_percent():
    labelled = pd.DataFrame(
        {
            "category": "Security",
            "intent": ["a"] * 10 + ["b"] * 10,
            "status": "Draft",
            "label": ["yes"] * 7 + ["no"] * 3 + ["yes"] * 6 + ["no"] * 4,
        }
    )

    scores = score_mapping(labelled).set_index("intent")

    assert scores["share"].to_dict() == {"a": 0.7, "b": 0.6}
    assert scores["below_target"].to_dict() == {"a": False, "b": True}


# Mapping labels after the mapping is edited. Everything is made by hand: 77
# invented intents with 25 invented messages each.


@pytest.fixture
def toy(tmp_path):
    intents = [f"intent-{number:02}" for number in range(77)]
    prepared = pd.DataFrame(
        [
            {
                "message_id": f"{intent}-{number:02}",
                "text_display": f"message {number}",
                "text_analysis": f"message {number}",
                "intent": intent,
            }
            for intent in intents
            for number in range(25)
        ]
    )
    table = pd.DataFrame(
        {
            "intent": intents,
            "category": "Security",
            "reason": "made up",
            "status": ["Check"] + ["Draft"] * 76,
        }
    )
    table.to_csv(tmp_path / "categories.csv", index=False)
    return prepared, load_categories(tmp_path / "categories.csv")


def labelled_mapping(toy) -> pd.DataFrame:
    """A fully labelled file: intent-01 fits 6 of 10, every other one fits."""
    filled = mapping_sample(*toy).assign(label="yes")
    misses = filled.index[filled["intent"] == "intent-01"][:4]
    filled.loc[misses, "label"] = "no"
    return filled


def edited(categories, tmp_path, intent, column, value) -> pd.DataFrame:
    table = categories.copy()
    table.loc[table["intent"] == intent, column] = value
    table.to_csv(tmp_path / "edited.csv", index=False)
    return load_categories(tmp_path / "edited.csv")


def report(toy, categories, tmp_path) -> tuple[str, bool]:
    prepared = toy[0]
    samples = {
        MAPPING_FILE: mapping_sample(prepared, categories),
        TIME_FILE: time_sample(prepared),
    }
    lines, trusted = label_report(samples, prepared, categories, tmp_path)
    return "\n".join(lines), trusted


def test_category_change_keeps_the_old_score(toy, tmp_path):
    labelled_mapping(toy).to_csv(tmp_path / MAPPING_FILE, index=False)
    changed = edited(toy[1], tmp_path, "intent-01", "category", "Fees & amounts")

    text, trusted = report(toy, changed, tmp_path)

    assert trusted
    assert "intent-01 (Security): 6 of 10" in text
    assert "intent-01: category Security -> Fees & amounts" in text


@pytest.mark.parametrize(
    "intent, old, new", [("intent-00", "Check", "Draft"), ("intent-01", "Draft", "Check")]
)
def test_status_change_keeps_the_score(intent, old, new, toy, tmp_path):
    labelled_mapping(toy).to_csv(tmp_path / MAPPING_FILE, index=False)
    changed = edited(toy[1], tmp_path, intent, "status", new)
    before = set(mapping_sample(*toy)["message_id"])
    after = set(mapping_sample(toy[0], changed)["message_id"])

    text, trusted = report(toy, changed, tmp_path)

    assert before != after  # the reason the current sample cannot be the check
    assert trusted
    assert "intents below 70%: 1" in text
    assert f"{intent}: status {old} -> {new}" in text


def test_renamed_intent_is_listed_not_a_crash(toy, tmp_path):
    labelled_mapping(toy).to_csv(tmp_path / MAPPING_FILE, index=False)
    changed = edited(toy[1], tmp_path, "intent-02", "intent", "intent-typo")

    text, trusted = report(toy, changed, tmp_path)

    assert trusted
    assert "intent-02: no longer in categories.csv" in text


def test_mapping_file_from_excel(toy, tmp_path):
    path = tmp_path / MAPPING_FILE
    labelled_mapping(toy).to_csv(
        path, index=False, encoding="utf-8-sig", lineterminator="\r\n", sep=";"
    )

    labelled, progress = read_mapping_labels(path, toy[0])

    assert progress.complete
    assert int((labelled["label"] == "no").sum()) == 4


def replace_first(frame, column, value):
    frame = frame.copy()
    frame.loc[frame.index[0], column] = value
    return frame


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda f: replace_first(f, "message_id", "nobody"), "unknown message_id"),
        (lambda f: replace_first(f, "intent", "intent-05"), "intent differs"),
        (lambda f: replace_first(f, "label", "maybe"), "yes or no"),
        (lambda f: replace_first(f, "category", "Securty"), "unknown category"),
        (lambda f: replace_first(f, "category", "Fees & amounts"), "two categories"),
        (lambda f: f.iloc[1:], "expected 20"),
        (lambda f: f[f["intent"] != "intent-03"], "no rows for 1 intents"),
        (lambda f: pd.concat([f, f.iloc[:1]]), "appears twice"),
    ],
)
def test_broken_mapping_files_are_rejected(change, message, toy, tmp_path):
    path = tmp_path / MAPPING_FILE
    change(labelled_mapping(toy)).to_csv(path, index=False)

    with pytest.raises(LabelError, match=message):
        read_mapping_labels(path, toy[0])


def test_broken_mapping_file_does_not_hide_the_time_report(tmp_path, capsys):
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / MAPPING_FILE).write_text("", encoding="utf-8")

    with pytest.raises(SystemExit) as stop:
        main(labels_dir=labels, samples_dir=tmp_path / "samples")

    printed = capsys.readouterr().out
    assert stop.value.code == 1
    assert "mapping review: ERROR" in printed
    assert "time rules: not labelled yet" in printed

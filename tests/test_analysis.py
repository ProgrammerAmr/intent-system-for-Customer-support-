"""Protect the category mapping, the time rules, the samples and the scorer.

Every message here is written by hand. None comes from the test set.
"""

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.build import OUTPUTS_DIR, label_report, main, write_outputs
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
    score_rule,
    score_time,
)
from analysis.log_odds import (
    HIDDEN_WORDS,
    intent_terms,
    log_odds,
    settings_intents,
    top_words,
)
from analysis.samples import (
    MAPPING_FILE,
    PAIRS_FILE,
    RULE_FILES,
    SAMPLES_DIR,
    TIME_FILE,
    band,
    mapping_sample,
    rule_sample,
    time_sample,
    write_samples,
)
from analysis.similarity import (
    closest_messages,
    different_intent_counts,
    overlap_pairs,
    vectors,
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

    for name in (MAPPING_FILE, TIME_FILE, *RULE_FILES):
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

    assert set(mapping["status"]) == {"Check"}
    assert mapping["intent"].nunique() == check
    assert set(mapping.groupby("intent").size()) == {10}
    assert len(mapping) == 160
    assert time["group"].value_counts().to_dict() == {"matched": 50, "unmatched": 50}
    assert ((time["kinds"] != "") == (time["group"] == "matched")).all()
    assert (mapping["label"] == "").all() and (time["label"] == "").all()
    for file, name in RULE_FILES.items():
        sample = samples[file]
        assert len(sample) == 20 and sample["message_id"].is_unique
        assert set(sample["group"]) == {name}
        assert sample["found"].str.fullmatch(r"\[.+\]").all()
        assert sample["question"].str.startswith("Yes = ").all()
        assert (sample["label"] == "").all()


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


@pytest.mark.parametrize("correct, accepted", [(45, True), (44, False)])
def test_time_target_on_50_matches(correct, accepted):
    labelled = pd.DataFrame(
        {
            "message_id": [f"m-{number}" for number in range(50)],
            "group": "matched",
            "kinds": "time_point",
            "label": ["yes"] * correct + ["no"] * (50 - correct),
            "note": "",
        }
    )

    assert score_time(labelled).accepted is accepted


@pytest.mark.parametrize("correct, accepted", [(18, True), (17, False)])
def test_rule_labels_are_scored_and_stale_ones_rejected(correct, accepted, tmp_path):
    frame = pd.DataFrame(
        {
            "message_id": [f"m-{number:02}" for number in range(25)],
            "text_display": "It cost 12.50",
            "text_analysis": "it cost 12 50",
        }
    )
    sample = rule_sample(frame, "money")
    path = fill(
        sample, tmp_path / "money.csv", ["yes"] * correct + ["no"] * (20 - correct)
    )

    labelled, progress = read_labels(path, sample, "found")
    score = score_rule(labelled)

    assert progress.complete
    assert set(sample["found"]) == {"[12.50]"}
    assert (score.correct, score.total, score.accepted) == (correct, 20, accepted)
    assert len(score.wrong) == 20 - correct
    # A spreadsheet that rewrote the matched text answers another question.
    with pytest.raises(LabelError, match="old question"):
        read_labels(path, sample.assign(found="[12.5]"), "found")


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
            "status": ["Check"] * 16 + ["Draft"] * 61,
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


def test_full_mapping_file_is_complete(toy, tmp_path):
    path = tmp_path / MAPPING_FILE
    labelled_mapping(toy).to_csv(path, index=False)

    _, progress = read_mapping_labels(path, toy[0])

    assert str(progress) == "labelled: 160 of 160"
    assert progress.complete


@pytest.mark.parametrize("intent", ["intent-00", "intent-01"])
def test_status_change_keeps_the_score(intent, toy, tmp_path):
    labelled_mapping(toy).to_csv(tmp_path / MAPPING_FILE, index=False)
    changed = edited(toy[1], tmp_path, intent, "status", "Draft")
    before = set(mapping_sample(*toy)["message_id"])
    after = set(mapping_sample(toy[0], changed)["message_id"])

    text, trusted = report(toy, changed, tmp_path)

    assert before != after  # the reason the current sample cannot be the check
    assert trusted
    assert "intents below 70%: 1" in text
    assert f"{intent}: status Check -> Draft" in text


def test_intent_marked_check_after_labelling_is_listed(toy, tmp_path):
    labelled_mapping(toy).to_csv(tmp_path / MAPPING_FILE, index=False)
    changed = edited(toy[1], tmp_path, "intent-20", "status", "Check")

    text, trusted = report(toy, changed, tmp_path)

    assert trusted
    assert "intent-20: Check now, not labelled" in text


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


DRAFT_ROW = pd.DataFrame(
    [
        {
            "message_id": "intent-20-00",
            "intent": "intent-20",
            "category": "Security",
            "status": "Draft",
            "label": "yes",
        }
    ]
)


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
        (lambda f: f.iloc[1:], "expected 10"),
        (lambda f: pd.concat([f, DRAFT_ROW]), "expected 0"),
        (lambda f: f.iloc[:0], "no rows"),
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
        main(
            labels_dir=labels,
            samples_dir=tmp_path / "samples",
            outputs_dir=tmp_path / "outputs",
            tableau_dir=tmp_path / "tableau",
        )

    printed = capsys.readouterr().out
    assert stop.value.code == 1
    assert "mapping review: ERROR" in printed
    assert "time rules: not labelled yet" in printed
    assert "negation rule: not labelled yet" in printed
    assert "money rule: not labelled yet" in printed


# Log-odds.


def test_log_odds_hand_example():
    delta, se, z = log_odds(x1=3, n1=4, x2=1, n2=4, s=0.5)

    assert delta == pytest.approx(2 * math.log(7 / 3))
    assert delta == pytest.approx(1.6946, abs=1e-4)
    assert se == pytest.approx(math.sqrt(2 / 3.5 + 2 / 1.5))
    assert z == pytest.approx(delta / se)


@pytest.mark.parametrize("x1", [0, 4])
def test_log_odds_stays_finite_at_the_ends(x1):
    assert all(math.isfinite(value) for value in log_odds(x1, 4, 0, 4, s=0.5))


def toy_messages(counts: dict[str, dict[str, int]]) -> pd.DataFrame:
    """Build messages from {intent: {text: how many}}."""
    rows = [
        (text, intent)
        for intent, texts in counts.items()
        for text, number in texts.items()
        for _ in range(number)
    ]
    frame = pd.DataFrame(rows, columns=["text_analysis", "intent"])
    frame.insert(0, "message_id", [f"m-{number:03d}" for number in range(len(rows))])
    return frame


def test_minimum_frequency_and_once_per_message():
    # "card card" counts once. "rare" is below 10 overall; "other" is in
    # enough messages overall but in only 4 of intent a.
    messages = toy_messages(
        {
            "a": {"card card": 8, "rare": 5, "other": 4},
            "b": {"card": 2, "rare": 4, "other": 6},
        }
    )

    terms = intent_terms(messages)

    assert terms[["intent", "term"]].values.tolist() == [["a", "card"], ["b", "other"]]
    card = terms.iloc[0]
    assert (card["x1"], card["n1"], card["x2"], card["n2"]) == (8, 17, 2, 12)


def test_hidden_words_keep_questions_and_negations():
    kept = {"not", "no", "never", "from", "how", "why", "when", "where", "don't"}

    assert not kept & HIDDEN_WORDS
    assert not any(word.endswith("n't") for word in HIDDEN_WORDS)


def test_top_words_hides_only_in_the_list():
    messages = toy_messages({"a": {"the card not": 10}, "b": {"money": 10}})

    terms = intent_terms(messages)

    assert "the" in set(terms["term"])
    assert top_words(terms, "a") == ["card", "not"]


def test_settings_intents_break_ties_alphabetically():
    categories = pd.DataFrame(
        {"intent": ["e", "d", "c", "b", "a"], "category": ["One"] * 5}
    )
    messages = toy_messages(
        {name: {"x": size} for name, size in zip("abcde", [3, 3, 2, 1, 1])}
    )

    # Most: a (ties with b). Median: c. Fewest: d (ties with e).
    assert settings_intents(messages, categories) == ["a", "c", "card_arrival", "d"]


# Word-overlap similarity.


def test_identical_messages_score_1_and_no_shared_word_scores_0():
    matrix = vectors(["my card", "my card", "top up"])

    scores = (matrix @ matrix.T).toarray()

    assert scores[0, 1] == pytest.approx(1)
    assert scores[0, 2] == 0


def test_ties_go_to_the_smallest_id_whatever_the_order():
    matrix = vectors(["my card", "my card", "my card"])

    found = closest_messages(matrix, ["m-3", "m-1", "m-2"])

    assert found == [("m-1", "m-2", 1.0), ("m-2", "m-1", 1.0), ("m-3", "m-1", 1.0)]


def test_blocks_give_the_same_result_as_a_dense_table():
    texts = [
        "my card has not arrived", "my transfer has not arrived",
        "where is my card", "top up failed", "why did my top up fail",
    ]
    ids = [f"m-{number}" for number in range(len(texts))]
    matrix = vectors(texts, (1, 2))
    dense = np.round(matrix.toarray() @ matrix.toarray().T, 6)
    np.fill_diagonal(dense, -1)

    found = closest_messages(matrix, ids, block_rows=2)

    assert found == [
        (ids[row], ids[dense[row].argmax()], dense[row].max()) for row in range(5)
    ]


def test_each_pair_is_stored_once_smaller_id_first():
    closest = pd.DataFrame(
        [
            ("m-2", "b", "m-1", "a", 0.9),
            ("m-1", "a", "m-2", "b", 0.9),
            ("m-3", "a", "m-1", "a", 0.95),
        ],
        columns=["message_id", "intent", "closest_id", "closest_intent", "score"],
    )

    pairs = overlap_pairs(closest)
    counts = different_intent_counts({"words": closest})

    assert pairs.values.tolist() == [["m-1", "m-2", "a", "b", 0.9]]
    at_090 = counts[counts["threshold"] == 0.90]
    assert at_090[["unit", "count"]].values.tolist() == [["messages", 2], ["pairs", 1]]


@pytest.mark.parametrize(
    "score, expected",
    [(0.8, "0.80-0.85"), (0.85, "0.85-0.90"), (0.9, "0.90+")],
)
def test_threshold_bands(score, expected):
    assert band(score) == expected


# Outputs.


def test_two_output_builds_are_identical_and_committed(
    prepared, categories, tmp_path
):
    first = write_outputs(prepared, categories, tmp_path / "a", tmp_path / "a-s")
    write_outputs(
        prepared.iloc[::-1], categories.iloc[::-1], tmp_path / "b", tmp_path / "b-s"
    )

    assert {path.name for path in first} >= {"q_checks.csv", "q_differences.csv"}
    # Every committed result is still made by the code.
    assert {path.name for path in OUTPUTS_DIR.glob("*.csv")} == {
        path.name for path in first if path.name != PAIRS_FILE
    }

    for path in first:
        is_sample = path.name == PAIRS_FILE
        content = path.read_bytes()
        again = tmp_path / ("b-s" if is_sample else "b") / path.name
        committed = (SAMPLES_DIR if is_sample else OUTPUTS_DIR) / path.name
        assert content == again.read_bytes(), path.name
        assert content == committed.read_bytes(), (
            f"{path.name} is stale: run python -m analysis.build"
        )
        assert b"\r" not in content, path.name
        assert content.startswith(b"\xef\xbb\xbf") == is_sample, path.name


def test_scikit_learn_is_pinned():
    pins = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()

    assert "scikit-learn==1.10.0" in pins

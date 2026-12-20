"""Protect the raw data and preparation rules.

Assertions use counts, intent names, ids and hand-written strings only. A
failing assertion prints its values, so none of them may hold a test message.
"""

import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import pytest

from banking_data.audit import SUMMARY_PATH, run_audit, write_summary
from banking_data.prepare import PREPARED_DIR, prepare, write_outputs
from banking_data.source import (
    EXPECTED_SHA256,
    RAW_DIR,
    RawDataError,
    check_columns,
    load_raw,
)
from banking_data.text import matching_key, text_display

ROOT = Path(__file__).resolve().parents[1]
CSV_NAMES = ["train_prepared.csv", "change_log.csv", "removed_rows.csv"]


def test_wrong_hash_stops_loading(tmp_path):
    copy = tmp_path / "train.csv"
    shutil.copyfile(RAW_DIR / "train.csv", copy)
    with copy.open("ab") as file:
        file.write(b"\n")

    with pytest.raises(RawDataError) as error:
        load_raw("train", raw_dir=tmp_path)

    assert "train.csv" in str(error.value)
    assert EXPECTED_SHA256["train"] in str(error.value)


def test_missing_column_is_rejected():
    frame = load_raw("train").drop(columns="category")

    with pytest.raises(RawDataError, match=r"missing \['category'\]"):
        check_columns(frame)


@pytest.mark.parametrize("split, rows", [("train", 10_003), ("test", 3_080)])
def test_real_files_load(split, rows):
    frame = load_raw(split)

    assert len(frame) == rows
    assert frame["category"].nunique() == 77


def test_both_files_have_the_same_intents():
    train = set(load_raw("train")["category"])
    test = set(load_raw("test")["category"])

    assert train == test


def test_source_md_matches_code_hashes():
    text = (RAW_DIR / "SOURCE.md").read_text(encoding="utf-8")
    documented = re.findall(r"\b[0-9a-f]{64}\b", text)

    assert sorted(documented) == sorted(EXPECTED_SHA256.values())


# Text rules, with hand-written strings only.


@pytest.mark.parametrize(
    "text, key",
    [
        ("Has my top-up gone through?", "has my top up gone through"),
        ("I see an extra £1 charge", "i see an extra pound 1 charge"),
        ("an EXTRA €1 charge!", "an extra euro 1 charge"),
        ("A $1\xa0fee\u2026 why?", "a dollar 1 fee why"),
        ("\nDon't_stop\n.\n", "don t stop"),
    ],
)
def test_matching_key_is_frozen(text, key):
    """A changed key would silently change which rows are removed."""
    assert matching_key(text) == key


def test_key_joins_spellings_but_keeps_currencies_apart():
    assert matching_key("top-up") == matching_key("top up")
    money = ["a £1 fee", "a €1 fee", "a $1 fee", "a 1 fee"]
    assert len({matching_key(text) for text in money}) == len(money)


def test_text_display_only_changes_whitespace():
    assert text_display("\n  Where   is my\xa0card?\n.\n") == "Where is my card? ."


# Preparation on a tiny hand-made table.


def table(*rows: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["text", "category"])


def test_each_step_removes_the_right_rows():
    train = table(
        ("Where is my card?", "a"),  # 1: matches the test row
        ("My top-up failed", "b"),  # 2: conflicts with 3
        ("my top up failed", "c"),  # 3
        ("Hello there", "d"),  # 4: kept
        ("hello, there!", "d"),  # 5: repeat of 4
    )
    test = table(("where is my card", "a"))

    result = prepare(train, test)
    removed = result.removed
    log = result.change_log

    assert list(result.prepared["message_id"]) == ["train-00004"]
    assert list(removed["message_id"]) == [
        f"train-0000{number}" for number in (1, 2, 3, 5)
    ]
    assert list(removed["step"]) == [1, 2, 2, 3]
    assert list(removed["matched_row"]) == [
        "test-00001",
        "train-00003",
        "train-00002",
        "train-00004",
    ]
    assert removed.loc[0, "text"] == ""
    assert (log["rows_before"] - log["rows_removed"] == log["rows_after"]).all()


# Preparation on the real files.


@pytest.fixture(scope="module")
def raw():
    return load_raw("train"), load_raw("test")


@pytest.fixture(scope="module")
def result(raw):
    return prepare(*raw)


@pytest.fixture(scope="module")
def test_keys(raw):
    return set(raw[1]["text"].map(matching_key))


@pytest.fixture(scope="module")
def rebuilt(result, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("prepared")
    write_outputs(result, out_dir)
    return out_dir


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)


def test_row_counts_add_up_at_every_step(result):
    log = result.change_log

    assert (log["rows_before"] - log["rows_removed"] == log["rows_after"]).all()
    assert list(log["rows_before"])[1:] == list(log["rows_after"])[:-1]
    assert list(log["rows_removed"]) == [0, 25, 2, 28]
    assert len(result.prepared) == log["rows_after"].iloc[-1] == 9_948
    assert len(result.prepared) + len(result.removed) == 10_003


def test_prepared_rows_are_clean(result, test_keys):
    keys = result.prepared["text_raw"].map(matching_key)

    in_test = int(keys.isin(test_keys).sum())
    repeated = int(keys.duplicated().sum())

    assert in_test == 0
    assert repeated == 0
    assert result.prepared["intent"].nunique() == 77
    assert result.prepared["message_id"].is_unique


def test_text_raw_survives_the_csv_file(raw, result, rebuilt):
    saved = read_csv(rebuilt / "train_prepared.csv")
    positions = [int(name.split("-")[1]) - 1 for name in saved["message_id"]]
    original = raw[0]["text"].iloc[positions]

    changed = int((saved["text_raw"].to_numpy() != original.to_numpy()).sum())

    assert changed == 0


def test_two_runs_give_identical_files(raw, rebuilt, tmp_path):
    write_outputs(prepare(*raw), tmp_path)

    for name in CSV_NAMES:
        first = (rebuilt / name).read_bytes()
        assert first == (tmp_path / name).read_bytes(), name
        assert b"\r" not in first, name


def test_committed_csv_files_match_the_code(rebuilt):
    for name in CSV_NAMES:
        same = (rebuilt / name).read_bytes() == (PREPARED_DIR / name).read_bytes()
        assert same, f"{name} is stale: run python -m banking_data.prepare"


def test_committed_audit_summary_matches_the_code(raw, tmp_path):
    committed = SUMMARY_PATH.read_bytes()
    run_date = json.loads(committed)["run_date"]
    path = tmp_path / "summary.json"

    write_summary(run_audit(*raw), run_date, path)

    assert path.read_bytes() == committed, "run python -m banking_data.audit"


# No test message may appear in anything the project writes.


class TableCells(HTMLParser):
    """Collect the text of every table cell in a notebook's HTML output."""

    def __init__(self):
        super().__init__()
        self.cells: list[str] = []
        self.inside = False

    def handle_starttag(self, tag, attrs):
        if tag in ("td", "th"):
            self.inside = True
            self.cells.append("")

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.cells[-1] += data


def json_strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from json_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from json_strings(item)
    elif isinstance(value, str):
        yield value


@pytest.fixture(scope="module")
def labels(raw):
    return set(raw[0]["category"])


def count_leaks(cells, test_keys, labels) -> int:
    """Count cells equal to a test message. Only the count is ever shown.

    A cell that is exactly an intent label is skipped: a label written as words
    can have the same key as a short message, and it is not copied from one.
    """
    # A pandas table shows a line break as the two characters "\\n".
    return sum(
        matching_key(cell.replace("\\n", " ")) in test_keys
        for cell in cells
        if cell not in labels
    )


@pytest.mark.parametrize("name", CSV_NAMES)
def test_no_test_text_in_csv_files(name, test_keys, labels):
    frame = read_csv(PREPARED_DIR / name)
    cells = [cell for column in frame for cell in frame[column]]

    leaks = count_leaks(cells, test_keys, labels)

    assert leaks == 0


def test_no_test_text_in_audit_summary(test_keys, labels):
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    leaks = count_leaks(json_strings(summary), test_keys, labels)

    assert leaks == 0


NOTEBOOKS = sorted((ROOT / "analysis" / "notebooks").glob("*.ipynb"))
ANALYSIS_CSV = sorted(
    path
    for folder in ("samples", "outputs", "tableau")
    for path in (ROOT / "analysis" / folder).glob("*.csv")
)


@pytest.mark.parametrize("path", ANALYSIS_CSV, ids=lambda path: path.name)
def test_no_test_text_in_analysis_csv(path, test_keys, labels):
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    cells = [cell for column in frame for cell in frame[column]]

    leaks = count_leaks(cells, test_keys, labels)

    assert leaks == 0


@pytest.mark.parametrize(
    "path",
    [
        *NOTEBOOKS,
        ROOT / "analysis" / "report.md",
        ROOT / "analysis" / "README.md",
        ROOT / "docs" / "dataset-card.md",
    ],
    ids=lambda path: path.relative_to(ROOT).as_posix(),
)
def test_no_test_text_in_notebook_or_report(path, test_keys, labels):
    cells: list[str] = []
    if path.suffix == ".ipynb":
        prose = []
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            prose.append("".join(cell["source"]))
            for output in cell.get("outputs", []):
                data = output.get("data", {})
                html = TableCells()
                html.feed("".join(data.get("text/html", [])))
                cells.extend(html.cells)
                plain = "".join(output.get("text", data.get("text/plain", [])))
                cells.extend(plain.splitlines())
    else:
        prose = [path.read_text(encoding="utf-8")]
    for text in prose:
        cells.extend(re.findall(r'"([^"\n]+)"', text))
        cells.extend(text.splitlines())

    leaks = count_leaks(cells, test_keys, labels)

    assert leaks == 0

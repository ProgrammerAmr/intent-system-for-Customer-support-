"""Protect the raw data rules.

Assertions use counts, intent names and error messages only. A failing
assertion prints its values, so none of them may hold a test message.
"""

import re
import shutil

import pytest

from banking_data.source import (
    EXPECTED_SHA256,
    RAW_DIR,
    RawDataError,
    check_columns,
    load_raw,
)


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

"""CSV in, the batch itself, CSV out and the sample data.

The only use of the test set is the overlap check of the sample: a count.
"""

import io
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from banking_data.source import load_raw
from banking_data.text import matching_key
from triage import batch, policy
from triage.batch import CsvError, read_upload

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "app" / "sample_messages.csv"


def read(text: str) -> batch.Upload:
    return read_upload(text.encode("utf-8"))


def rejected(content: bytes) -> str:
    with pytest.raises(CsvError) as error:
        read_upload(content)
    return str(error.value)


@pytest.fixture(scope="module")
def sample():
    return read_upload(SAMPLE.read_bytes())


# CSV in.


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_utf8_with_or_without_a_byte_order_mark(encoding):
    upload = read_upload("message\nI paid £5\n".encode(encoding))
    assert upload.messages == ["I paid £5"]


@pytest.mark.parametrize(
    "content",
    [
        "message\nI paid £5\n".encode("cp1252"),
        "message\nhello\n".encode("utf-16"),
        b"PK\x03\x04\x14\x00\x06\x00\x08\x00",  # the start of an .xlsx file
    ],
)
def test_not_utf8_is_rejected(content):
    assert rejected(content) == batch.NOT_UTF8


@pytest.mark.parametrize("content", [b"", b"  \n \n", "\ufeff".encode("utf-8")])
def test_empty_file(content):
    assert rejected(content) == "The file is empty."


def test_header_only():
    assert rejected(b"message\n") == "The file has a header but no rows."


def test_missing_message_column_lists_the_columns():
    reason = rejected(b"text,date\nhello,today\n")
    assert reason == "No 'message' column found. Columns in the file: text, date."


def test_semicolons_are_named():
    assert "semicolons" in rejected(b"message_id;message\n1;hello\n")


def test_a_long_first_line_is_shortened():
    """A file without a header must not echo a whole message."""
    reason = rejected(("x" * 200 + "\ny\n").encode())
    assert "x" * 31 not in reason


def test_header_ignores_case_and_outer_spaces():
    upload = read(" Message_ID , MESSAGE \n7,hello\n")
    assert (upload.ids, upload.messages, upload.notices) == (["7"], ["hello"], [])
    assert "No 'message'" in rejected(b"mess age\nhello\n")


@pytest.mark.parametrize("name", ["message", "message_id"])
def test_duplicate_header_is_rejected(name):
    content = f"message,{name},{name.upper()}\na,b,c\n".encode()
    assert f"both named '{name}'" in rejected(content)


@pytest.mark.parametrize(
    "content, line",
    [
        (b"message\nfine\nhello, there\n", 3),
        # Two quoted lines come first, so the row number is not the line number.
        (b'message\n"one\ntwo\nthree"\nhello, there\n', 5),
        (b'message\r\n"one\r\ntwo"\r\nhello, there\r\n', 4),
    ],
)
def test_a_row_with_too_many_values_names_the_line(content, line):
    assert rejected(content).startswith(f"Line {line} has more values")


def test_unclosed_quote():
    assert rejected(b'message\n"hello\n') == batch.UNREADABLE


def test_row_limit():
    assert len(read("message\n" + "hi\n" * 5000).messages) == 5000
    reason = rejected(("message\n" + "hi\n" * 5001).encode())
    assert reason.startswith("The file has 5,001 rows; the limit is 5,000.")


def test_size_limit():
    big = b"message\n" + b"a" * (batch.MAX_UPLOAD_MB * 1024 * 1024)
    assert rejected(big) == "The file is larger than 10 MB."


def test_the_server_limit_matches():
    path = ROOT / ".streamlit" / "config.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    assert config["server"]["maxUploadSize"] == batch.MAX_UPLOAD_MB


@pytest.mark.parametrize(
    "content",
    [
        b"message_id,message\r\n1,first\r\n2,second\r\n",  # Excel on Windows
        b"message_id,message\n1,first\n2,second\n",
        b"message_id,message\n1,first\n2,second",
    ],
)
def test_line_endings_add_no_row(content):
    upload = read_upload(content)
    assert (upload.ids, upload.messages) == (["1", "2"], ["first", "second"])


def test_blank_lines_are_rows():
    assert read("message\na\n\nb\n").messages == ["a", "", "b"]
    assert read("message\r\na\r\n\r\nb\r\n").messages == ["a", "", "b"]


def test_words_that_look_like_missing_values_are_kept():
    assert read("message\nNA\nnull\nN/A\n").messages == ["NA", "null", "N/A"]


def test_short_row_becomes_an_empty_message():
    assert read("message_id,message\n1\n").messages == [""]


def test_without_an_id_column():
    upload = read("message\na\nb\n")
    assert upload.ids == ["row-0001", "row-0002"]
    assert upload.notices == [
        ("info", "No message_id column: ids were made from the row number.")
    ]


def test_blank_and_duplicate_ids():
    upload = read("message_id,message\nx,a\n ,b\nx,c\n")
    assert upload.ids == ["x", "row-0002", "x"]
    assert upload.notices == [
        ("info", "1 row had no message_id; it was given a row-number id."),
        (
            "warning",
            "1 message_id value appears more than once. Each row is still kept "
            "and corrected on its own.",
        ),
    ]


def test_notices_for_several_blank_and_repeated_ids():
    upload = read("message_id,message\nx,a\n,b\nx,c\ny,d\n,e\ny,f\n")
    (_, blank), (_, repeat) = upload.notices
    assert blank.startswith("2 rows had no message_id; they were")
    assert repeat.startswith("2 message_id values appear more than once.")


def test_extra_columns_are_ignored_and_named():
    upload = read("message,date,\nhello,today,x\n")
    assert upload.messages == ["hello"]
    assert ("info", "Ignored columns: date, (no name).") in upload.notices


# The batch.


def test_batch_equals_one_message_at_a_time(service, data, sample):
    messages = sample.messages + list(data["text_raw"].head(300)) + ["x" * 1001]
    assert service.triage_many(messages) == [service.triage(m) for m in messages]


def test_batch_of_only_invalid_rows(service):
    results = service.triage_many(["", "x" * 1001])
    assert [r.status for r in results] == [policy.INVALID] * 2
    assert results[1].reason == "The message has 1,001 characters; the limit is 1,000."


@pytest.fixture(scope="module")
def table(service):
    upload = read(
        "message_id,message\n"
        "1,Why is my transfer still pending?\n"
        "2,\n"
        "3,My card was stolen.\n"
        "4,-£20 was taken twice\n"
    )
    return batch.triage_table(service, upload)


def test_filters(table):
    assert list(batch.filter_table(table, "Urgent")["row"]) == [3]
    assert list(batch.filter_table(table, "Invalid")["row"]) == [2]
    everything = batch.filter_table(table, "All")
    assert len(everything) == 4
    assert everything["status"].iloc[0] == policy.URGENT
    assert everything["status"].iloc[-1] == policy.INVALID


def test_corrections(table):
    corrections = {}
    edited = table.copy()
    edited.loc[edited["row"] == 1, "final_team"] = "Cards"
    batch.update_corrections(corrections, table, edited)
    assert corrections == {1: "Cards"}
    assert batch.apply_corrections(table, corrections)["final_team"].iloc[0] == "Cards"
    assert table["final_team"].iloc[0] == "Payments & Transfers"

    batch.update_corrections(corrections, table, table)  # changed back
    assert corrections == {}


# CSV out.


@pytest.mark.parametrize("start", ["=", "+", "-", "@", "\t", "\r"])
def test_formulas_are_escaped(start):
    assert batch.escape_cell(f"{start}1+1") == f"'{start}1+1"


@pytest.mark.parametrize("value", ["hello = 1", "", -1.5, None])
def test_other_cells_are_untouched(value):
    assert batch.escape_cell(value) == value


def test_export_reads_back(table):
    corrected = batch.apply_corrections(table, {1: "Cards"})
    content = batch.export_csv(corrected)
    assert content.startswith(b"\xef\xbb\xbf")

    back = pd.read_csv(
        io.BytesIO(content), encoding="utf-8-sig", dtype=str, keep_default_na=False
    )
    assert list(back.columns) == list(batch.EXPORT_COLUMNS)
    expected = batch.export_frame(corrected)
    expected["team_score"] = expected["team_score"].map(
        lambda score: "" if pd.isna(score) else str(score)
    )
    assert back.to_dict("records") == expected.fillna("").to_dict("records")

    assert back["message"].iloc[3] == "'-£20 was taken twice"
    assert back["final_team"].iloc[0] == "Cards"
    invalid = back.iloc[1]
    assert invalid["status"] == policy.INVALID and invalid["suggested_team"] == ""


def test_the_table_has_no_export_of_its_own():
    """Streamlit's built-in CSV button would skip the escaping."""
    path = ROOT / ".streamlit" / "config.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    assert config["client"]["disableDataExport"] is True


def test_a_hostile_id_is_escaped(service):
    table = batch.triage_table(service, read("message_id,message\n=1+1,hello\n"))
    assert batch.export_frame(table)["message_id"].iloc[0] == "'=1+1"


# Sample data.


def test_sample_overlaps_no_dataset_message(sample):
    keys = {matching_key(text) for text in sample.messages} - {""}
    seen = {
        matching_key(text)
        for split in ("train", "test")
        for text in load_raw(split)["text"]
    }
    # A count only: a failing assert on the set would print test messages.
    count = len(keys & seen)
    assert count == 0


def test_sample_shows_every_status(service, sample):
    results = service.triage_many(sample.messages)
    assert {r.status for r in results} == set(batch.STATUSES)
    assert results[0].status == policy.URGENT  # 01's card-and-address example

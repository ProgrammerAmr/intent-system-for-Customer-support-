"""A CSV of messages in, a triaged table and a safe CSV out.

The screens only draw; everything that can go wrong with a file is handled
here, so tests reach it without a browser. A bad file raises ``CsvError`` with
a sentence for the user. A bad row never does: it stays in the table as
Invalid. The file is read from memory, and message text is never logged.
"""

import csv
import io
from collections import Counter
from dataclasses import dataclass

import pandas as pd

from triage.policy import AUTO_ROUTE, INVALID, REVIEW, URGENT, shown
from triage.service import TriageService

MAX_ROWS = 5000
# .streamlit/config.toml refuses a bigger upload; a test keeps the two equal.
MAX_UPLOAD_MB = 10
# A spreadsheet may run a cell that starts with one of these as a formula.
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")
STATUSES = (URGENT, REVIEW, AUTO_ROUTE, INVALID)
FILTERS = {
    "Urgent": URGENT,
    "Review": REVIEW,
    "Ready": AUTO_ROUTE,
    "Invalid": INVALID,
    "All": None,
}
EXPORT_COLUMNS = (
    "message_id",
    "message",
    "predicted_intent",
    "top_3_intents",
    "suggested_team",
    "team_score",
    "status",
    "reason",
    "final_team",
    "model_version",
)
NOT_UTF8 = (
    "The file is not UTF-8 text. In Excel, use Save As and choose "
    "'CSV UTF-8 (Comma delimited)'."
)
UNREADABLE = "The file could not be read as a CSV."


class CsvError(Exception):
    """The whole file is rejected. The message is written for the user and never
    holds text from a data row."""


@dataclass(frozen=True)
class Upload:
    ids: list[str]
    messages: list[str]
    notices: list[tuple[str, str]]  # ("info" or "warning", sentence)


def read_upload(content: bytes) -> Upload:
    """Check a file and return its ids and messages, one pair per row."""
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise CsvError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    try:
        # "utf-8-sig" removes the byte order mark that Excel writes.
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CsvError(NOT_UTF8) from None
    if "\x00" in text:  # a binary file that happens to decode
        raise CsvError(NOT_UTF8)
    if not text.strip():
        raise CsvError("The file is empty.")

    rows = _parse(text)
    header = rows[0]
    names = [name.strip().casefold() for name in header]
    for wanted in ("message", "message_id"):
        if names.count(wanted) > 1:
            raise CsvError(f"Two columns are both named '{wanted}'. Keep only one.")
    if "message" not in names:
        raise CsvError(_no_message_column(header))

    data = rows[1:]
    if not data:
        raise CsvError("The file has a header but no rows.")
    if len(data) > MAX_ROWS:
        raise CsvError(
            f"The file has {len(data):,} rows; the limit is {MAX_ROWS:,}. "
            "Split it into smaller files."
        )

    messages = [row[names.index("message")] for row in data]
    ids, notices = _ids(data, names)
    ignored = [
        _short(name)
        for name, key in zip(header, names)
        if key not in ("message", "message_id")
    ]
    if ignored:
        notices.append(("info", f"Ignored columns: {', '.join(ignored)}."))
    return Upload(ids, messages, notices)


def _parse(text: str) -> list[list[str]]:
    """Every row as strings, the header included.

    The header is read as a row because pandas would rename a second "message"
    column to "message.1". Blank lines are kept: in a one-column file they are
    empty messages, and dropping them would lose rows silently.
    """
    try:
        frame = pd.read_csv(
            io.StringIO(text),
            header=None,
            dtype=str,
            keep_default_na=False,
            skip_blank_lines=False,
        )
    except pd.errors.ParserError:
        line = _first_long_line(text)
        if line is None:
            raise CsvError(UNREADABLE) from None
        raise CsvError(
            f"Line {line} has more values than the header. Put quotes around "
            "messages that contain commas."
        ) from None
    return frame.fillna("").values.tolist()


def _first_long_line(text: str) -> int | None:
    """The file line where the first row with too many values starts.

    pandas counts rows, not lines, so its number is wrong after a quoted message
    with a line break.
    """
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        width = len(next(reader))
        start = reader.line_num + 1
        for row in reader:
            if len(row) > width:
                return start
            start = reader.line_num + 1
    except (csv.Error, StopIteration):
        return None
    return None


def _short(name: str) -> str:
    """A file without a header shows its first message as a column name, so keep
    only the start of it."""
    name = " ".join(name.split())
    if not name:
        return "(no name)"
    return name if len(name) <= 30 else name[:30] + "..."


def _no_message_column(header: list[str]) -> str:
    found = ", ".join(_short(name) for name in header)
    reason = f"No 'message' column found. Columns in the file: {found}."
    if len(header) == 1 and ";" in header[0]:
        reason += " The file seems to use semicolons; save it with commas."
    return reason


def _ids(
    data: list[list[str]], names: list[str]
) -> tuple[list[str], list[tuple[str, str]]]:
    """Keep the user's ids, fill the gaps from the row number, and say so."""
    numbered = [f"row-{number:04d}" for number in range(1, len(data) + 1)]
    if "message_id" not in names:
        note = "No message_id column: ids were made from the row number."
        return numbered, [("info", note)]

    column = names.index("message_id")
    ids = [row[column] if row[column].strip() else numbered[i] for i, row in enumerate(data)]
    notices = []
    blank = sum(not row[column].strip() for row in data)
    if blank:
        had = (
            "row had no message_id; it was given a row-number id."
            if blank == 1
            else "rows had no message_id; they were given row-number ids."
        )
        notices.append(("info", f"{blank} {had}"))
    repeated = sum(count > 1 for count in Counter(ids).values())
    if repeated:
        appear = "value appears" if repeated == 1 else "values appear"
        notices.append(
            (
                "warning",
                f"{repeated} message_id {appear} more than once. Each row is "
                "still kept and corrected on its own.",
            )
        )
    return ids, notices


def triage_table(service: TriageService, upload: Upload) -> pd.DataFrame:
    """One table row per input row. ``row`` is what corrections are tied to,
    because ids may repeat."""
    results = service.triage_many(upload.messages)
    rows = [
        {
            "row": number,
            "message_id": message_id,
            "message": message,
            "predicted_intent": result.predicted_intent,
            "top_3_intents": format_top_3(result.top_3_intents),
            "suggested_team": result.suggested_team,
            "team_score": None
            if result.team_score is None
            else round(result.team_score, 6),
            "status": result.status,
            "reason": result.reason,
            "final_team": result.final_team,
            "model_version": result.model_version,
        }
        for number, (message_id, message, result) in enumerate(
            zip(upload.ids, upload.messages, results), start=1
        )
    ]
    return pd.DataFrame(rows)


def format_top_3(top_3: list[tuple[str, float]] | None) -> str | None:
    """One readable cell, with scores cut like everywhere else."""
    if top_3 is None:
        return None
    return "; ".join(f"{intent} {shown(score, 3)}" for intent, score in top_3)


def apply_corrections(table: pd.DataFrame, corrections: dict[int, str]) -> pd.DataFrame:
    """A copy whose final team holds what the user picked."""
    table = table.copy()
    for row, team in corrections.items():
        table.loc[table["row"] == row, "final_team"] = team
    return table


def update_corrections(
    corrections: dict[int, str], table: pd.DataFrame, edited: pd.DataFrame
) -> None:
    """Record every final team in ``edited`` that differs from the suggestion,
    and forget a correction that was changed back."""
    original = dict(zip(table["row"], table["final_team"]))
    for row, team in zip(edited["row"], edited["final_team"]):
        if pd.notna(team) and team != original[row]:
            corrections[int(row)] = team
        else:
            corrections.pop(int(row), None)


def filter_table(table: pd.DataFrame, choice: str) -> pd.DataFrame:
    """One status, or everything with the most pressing first."""
    status = FILTERS[choice]
    if status is not None:
        return table[table["status"] == status]
    return table.sort_values(
        "status", key=lambda column: column.map(STATUSES.index), kind="stable"
    )


def escape_cell(value):
    """A leading apostrophe makes a spreadsheet show text instead of running it.
    Numbers and empty cells are returned as they are."""
    if isinstance(value, str) and value.startswith(FORMULA_STARTS):
        return "'" + value
    return value


def export_frame(table: pd.DataFrame) -> pd.DataFrame:
    """The downloaded columns, escaped."""
    frame = table[list(EXPORT_COLUMNS)].copy()
    for column in frame.columns.drop("team_score"):
        frame[column] = frame[column].map(escape_cell)
    return frame


def export_csv(table: pd.DataFrame) -> bytes:
    """UTF-8 with a byte order mark, so Excel on Windows reads £ and € correctly."""
    text = export_frame(table).to_csv(index=False, lineterminator="\n")
    return text.encode("utf-8-sig")

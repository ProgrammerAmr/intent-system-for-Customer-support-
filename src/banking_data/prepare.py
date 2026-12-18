"""Build the prepared training set and record every removed row.

The order is fixed: rows that match a test message go first, because they would
leak the test set into training. Conflicting labels go next, before first copies
are kept, so that neither copy of a conflicting pair survives.

Run ``python -m banking_data.prepare``.
"""

from pathlib import Path
from typing import NamedTuple

import pandas as pd

from banking_data.source import load_raw, message_ids
from banking_data.text import matching_key, text_analysis, text_display

PREPARED_DIR = Path(__file__).resolve().parents[2] / "data" / "prepared"

PREPARED_COLUMNS = ["message_id", "text_raw", "text_display", "text_analysis", "intent"]
REMOVED_COLUMNS = ["message_id", "text", "intent", "step", "reason", "matched_row"]
CHANGE_LOG_COLUMNS = [
    "step",
    "problem",
    "decision",
    "rows_before",
    "rows_removed",
    "rows_after",
]


class PreparationError(Exception):
    """The row counts of a step do not add up."""


class Prepared(NamedTuple):
    """The three tables that one preparation run produces."""

    prepared: pd.DataFrame
    change_log: pd.DataFrame
    removed: pd.DataFrame


def training_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Give each raw training row its id and matching key."""
    return pd.DataFrame(
        {
            "message_id": message_ids("train", len(train)),
            "text_raw": train["text"].to_list(),
            "intent": train["category"].to_list(),
            "key": train["text"].map(matching_key).to_list(),
        }
    )


def split_test_overlap(
    rows: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate the training rows that match a test message (step 1).

    Returns ``(kept, removed)``. A removed row records the matching test ids
    and leaves ``text`` blank: its text is a copy of a test message, and test
    messages are never written out.
    """
    matches: dict[str, list[str]] = {}
    for test_id, message in zip(message_ids("test", len(test)), test["text"]):
        matches.setdefault(matching_key(message), []).append(test_id)

    overlaps = rows["key"].isin(list(matches))
    removed = rows[overlaps].assign(
        text="",
        reason="matches a test message",
        matched_row=[";".join(matches[key]) for key in rows.loc[overlaps, "key"]],
    )
    return rows[~overlaps], removed


def split_conflicts(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove every copy of a message that carries two labels (step 2).

    Neither label can be shown to be right, and labels are never corrected.
    """
    labels_per_key = rows.groupby("key")["intent"].transform("nunique")
    conflicting = labels_per_key > 1
    ids_per_key = rows[conflicting].groupby("key")["message_id"].apply(list)
    others = [
        ";".join(other for other in ids_per_key[key] if other != message_id)
        for message_id, key in zip(
            rows.loc[conflicting, "message_id"], rows.loc[conflicting, "key"]
        )
    ]
    removed = rows[conflicting].assign(
        text=rows.loc[conflicting, "text_raw"],
        reason="same message with a different label",
        matched_row=others,
    )
    return rows[~conflicting], removed


def split_repeats(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the first copy of each repeated message (step 3).

    "First" means the lowest ``message_id``; rows are in raw file order.
    """
    repeated = rows.duplicated("key", keep="first")
    first_ids = rows[~repeated].set_index("key")["message_id"]
    removed = rows[repeated].assign(
        text=rows.loc[repeated, "text_raw"],
        reason="repeat of an earlier message",
        matched_row=rows.loc[repeated, "key"].map(first_ids),
    )
    return rows[~repeated], removed


def prepare(train: pd.DataFrame, test: pd.DataFrame) -> Prepared:
    """Apply the three steps in order, without touching any file."""
    rows = training_rows(train)
    log = [
        {
            "step": 0,
            "problem": "None",
            "decision": "Load the raw training data",
            "rows_before": len(rows),
            "rows_removed": 0,
            "rows_after": len(rows),
        }
    ]
    steps = [
        (
            "Training rows that match a test message",
            "Remove them from training",
            lambda frame: split_test_overlap(frame, test),
        ),
        (
            "Repeated messages with conflicting labels",
            "Remove every copy",
            split_conflicts,
        ),
        ("Remaining repeated messages", "Keep the first copy", split_repeats),
    ]

    removed_tables = []
    for step, (problem, decision, split) in enumerate(steps, start=1):
        before = len(rows)
        rows, removed = split(rows)
        if before - len(removed) != len(rows):
            raise PreparationError(
                f"Step {step}: {before} rows - {len(removed)} removed "
                f"does not equal {len(rows)} left."
            )
        removed_tables.append(removed.assign(step=step))
        log.append(
            {
                "step": step,
                "problem": problem,
                "decision": decision,
                "rows_before": before,
                "rows_removed": len(removed),
                "rows_after": len(rows),
            }
        )

    prepared = rows.assign(
        text_display=rows["text_raw"].map(text_display),
        text_analysis=rows["text_raw"].map(text_analysis),
    )
    return Prepared(
        prepared=prepared[PREPARED_COLUMNS].reset_index(drop=True),
        change_log=pd.DataFrame(log, columns=CHANGE_LOG_COLUMNS),
        removed=pd.concat(removed_tables)[REMOVED_COLUMNS].reset_index(drop=True),
    )


def load_prepared(path: Path = PREPARED_DIR / "train_prepared.csv") -> pd.DataFrame:
    """Read the prepared training set with every value as a string."""
    return pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)


def write_csv(frame: pd.DataFrame, path: Path, encoding: str = "utf-8") -> None:
    """Write a CSV file with the same bytes on Linux and Windows."""
    # pandas would otherwise end lines the system's way ("\r\n" on Windows),
    # and the same data would give different bytes.
    frame.to_csv(path, index=False, encoding=encoding, lineterminator="\n")


def write_outputs(result: Prepared, out_dir: Path = PREPARED_DIR) -> None:
    """Write the three CSV files with the same bytes on Linux and Windows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "train_prepared.csv": result.prepared,
        "change_log.csv": result.change_log,
        "removed_rows.csv": result.removed,
    }
    for name, frame in files.items():
        write_csv(frame, out_dir / name)


def main() -> None:
    """Rebuild the prepared data from the raw files and print counts only."""
    result = prepare(load_raw("train"), load_raw("test"))
    write_outputs(result)
    for row in result.change_log.itertuples():
        print(
            f"step {row.step}: removed {row.rows_removed}, {row.rows_after} rows left"
        )


if __name__ == "__main__":
    main()

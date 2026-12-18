"""Look at the raw files and record what is there, without changing anything.

Text checks run on training messages. From the test set this module takes only
counts: rows, intents, missing values and overlap with training.

Run ``python -m banking_data.audit``.
"""

import json
import re
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from banking_data.prepare import PREPARED_DIR, split_test_overlap, training_rows
from banking_data.source import EXPECTED_SHA256, load_raw
from banking_data.text import CURRENCY_WORDS, text_display

SUMMARY_PATH = PREPARED_DIR / "audit_summary.json"

_DIGIT = re.compile(r"\d")
_TRIPLE_LETTER = re.compile(r"([^\W\d_])\1\1", re.IGNORECASE)

# One definition per check, so the summary and the notebook cannot disagree.
TEXT_CHECKS = {
    "whitespace_at_start_or_end": lambda text: text != text.strip(),
    "repeated_spaces": lambda text: "  " in text,
    "line_breaks": lambda text: "\n" in text or "\r" in text,
    "changed_by_text_display": lambda text: text != text_display(text),
    "non_ascii_messages": lambda text: not text.isascii(),
    "messages_with_digits": lambda text: bool(_DIGIT.search(text)),
    "letter_repeated_three_or_more": lambda text: bool(_TRIPLE_LETTER.search(text)),
}


def matching_rows(texts: pd.Series, check: str) -> pd.Series:
    """Mark the messages that a named text check finds."""
    return texts.map(TEXT_CHECKS[check]).astype(bool)


def word_counts(texts: pd.Series) -> pd.Series:
    """Count words as the pieces between whitespace."""
    return texts.map(lambda text: len(text.split()))


def _missing(frame: pd.DataFrame) -> int:
    """Count rows whose text or label is empty or only whitespace."""
    empty = (frame["text"].str.strip() == "") | (frame["category"].str.strip() == "")
    return int(empty.sum())


def _smallest_and_largest(values: pd.Series) -> dict[str, int]:
    return {"min": int(values.min()), "max": int(values.max())}


def _non_ascii_characters(texts: pd.Series) -> dict[str, int]:
    """Count each non-ASCII character, named so that invisible ones show."""
    counts = Counter(char for text in texts for char in text if not char.isascii())
    return {
        f"U+{ord(char):04X} {unicodedata.name(char, 'UNKNOWN')}": counts[char]
        for char in sorted(counts)
    }


def run_audit(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Run every check. Only counts, never message text, go into the result."""
    texts = train["text"]
    kept, overlap = split_test_overlap(training_rows(train), test)
    groups = kept.groupby("key")["intent"].agg(["size", "nunique"])
    repeated = groups[groups["size"] > 1]

    checks = {
        "missing_text_or_label": {"train": _missing(train), "test": _missing(test)},
        "intents": {
            "train": int(train["category"].nunique()),
            "test": int(test["category"].nunique()),
            "same_names": set(train["category"]) == set(test["category"]),
        },
        "train_messages_per_intent": _smallest_and_largest(
            train["category"].value_counts()
        ),
        "test_messages_per_intent": _smallest_and_largest(
            test["category"].value_counts()
        ),
        "words_per_message": _smallest_and_largest(word_counts(texts)),
        **{name: int(matching_rows(texts, name).sum()) for name in TEXT_CHECKS},
        "non_ascii_characters": _non_ascii_characters(texts),
        "messages_with_currency_symbol": {
            word: int(texts.str.contains(symbol, regex=False).sum())
            for symbol, word in CURRENCY_WORDS.items()
        },
        "train_rows_matching_test": len(overlap),
        "repeated_groups_after_overlap_removal": len(repeated),
        "largest_repeated_group": int(groups["size"].max()),
        "repeated_groups_with_conflicting_labels": int((repeated["nunique"] > 1).sum()),
    }
    return {
        "files": {
            split: {"rows": len(frame), "sha256": EXPECTED_SHA256[split]}
            for split, frame in (("train", train), ("test", test))
        },
        "checks": checks,
    }


def write_summary(summary: dict, run_date: str, path: Path = SUMMARY_PATH) -> None:
    """Save the summary with a fixed key order and fixed line endings.

    Keys stay in the order the code builds them, and ``newline="\\n"`` stops
    Windows from writing "\\r\\n", so both systems produce the same bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"run_date": run_date, **summary}, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    """Audit the raw files, save the summary and print it (counts only)."""
    summary = run_audit(load_raw("train"), load_raw("test"))
    write_summary(summary, run_date=datetime.now(UTC).date().isoformat())
    for name, result in summary["checks"].items():
        print(f"{name}: {result}")


if __name__ == "__main__":
    main()

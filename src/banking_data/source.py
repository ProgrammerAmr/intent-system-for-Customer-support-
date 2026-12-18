"""Load the raw Banking77 files, refusing anything that differs from them.

Every later number depends on these two files. A file that changed without
anyone noticing would change the results, so loading stops instead.

Run ``python -m banking_data.source`` to check both files.
"""

import hashlib
from pathlib import Path

import pandas as pd

# Resolved from this file, so it works from any folder with an editable install.
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# The single source of truth. data/raw/SOURCE.md repeats it for readers, and a
# test fails if the two disagree.
EXPECTED_SHA256 = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}

EXPECTED_COLUMNS = ["text", "category"]


class RawDataError(Exception):
    """A raw file is not the one the project was built on."""


def verify_sha256(path: Path, expected: str) -> None:
    """Stop if the file's bytes differ from the recorded ones.

    The message names only the file and the hashes, so an error can never
    leak a test message.
    """
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise RawDataError(
            f"{path.name} has the wrong SHA-256 hash.\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}\n"
            "Do not edit raw files. Restore the file from Git."
        )


def check_columns(frame: pd.DataFrame) -> None:
    """Stop if the columns are not the ones later steps read by name."""
    columns = list(frame.columns)
    if columns != EXPECTED_COLUMNS:
        missing = [name for name in EXPECTED_COLUMNS if name not in columns]
        raise RawDataError(
            f"Wrong columns: expected {EXPECTED_COLUMNS}, found {columns}, "
            f"missing {missing}."
        )


def message_ids(split: str, count: int) -> list[str]:
    """Name rows by their position in the raw file, such as ``train-00001``.

    The id is fixed before any row is removed, so every later result can be
    traced back to the raw file.
    """
    return [f"{split}-{number:05d}" for number in range(1, count + 1)]


def load_raw(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Return the ``train`` or ``test`` rows exactly as published.

    Values stay as strings and nothing becomes NaN: a message such as "NA"
    must not silently turn into a missing value before the audit sees it.
    """
    path = raw_dir / f"{split}.csv"
    verify_sha256(path, EXPECTED_SHA256[split])
    frame = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    check_columns(frame)
    return frame


def main() -> None:
    """Check both files and print counts only, never a message."""
    for split in EXPECTED_SHA256:
        frame = load_raw(split)
        print(
            f"{split}: hash OK, {len(frame)} rows, "
            f"{frame['category'].nunique()} intents"
        )


if __name__ == "__main__":
    main()

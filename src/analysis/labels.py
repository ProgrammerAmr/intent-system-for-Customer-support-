"""Score the labels the owner filled in by hand.

This module only reads. It never fills in a label, and it gives no score until
every row has one: a share from half a sample would look like a result.
"""

from pathlib import Path
from typing import NamedTuple

import pandas as pd

from analysis.time_rules import KINDS

ANSWERS = ("yes", "no")
TIME_TARGET = 0.90
MAPPING_TARGET = 0.70


class LabelError(Exception):
    """A label file cannot be trusted as it is."""


class Progress(NamedTuple):
    """How much of a sample has a label."""

    done: int
    total: int

    @property
    def complete(self) -> bool:
        return self.done == self.total

    def __str__(self) -> str:
        if self.done == 0:
            return "not labelled yet"
        state = "labelled" if self.complete else "partly labelled"
        return f"{state}: {self.done} of {self.total}"


class TimeScore(NamedTuple):
    """Precision of the time rules, and what they miss."""

    correct: int
    matched: int
    per_kind: dict[str, tuple[int, int]]
    missed: pd.DataFrame
    unmatched: int

    @property
    def share(self) -> float:
        return self.correct / self.matched

    @property
    def accepted(self) -> bool:
        return self.share >= TIME_TARGET


def _read(path: Path) -> pd.DataFrame:
    """Read a file saved by Excel: a byte order mark, CRLF and ";" are all fine."""
    try:
        with path.open(encoding="utf-8-sig") as file:
            header = file.readline()
        # Excel separates with ";" on computers where "," is the decimal mark.
        separator = ";" if ";" in header and "," not in header else ","
        return pd.read_csv(
            path, sep=separator, encoding="utf-8-sig", dtype=str, keep_default_na=False
        )
    except UnicodeDecodeError:
        raise LabelError(
            f'{path.name} is not UTF-8. In Excel, save it as "CSV UTF-8".'
        ) from None


def read_labels(
    path: Path, sample: pd.DataFrame, shown: str
) -> tuple[pd.DataFrame, Progress]:
    """Return the sample with the owner's labels and notes added.

    ``shown`` is the column the owner judged (the category or the kinds). If it
    no longer equals the current sample, the old labels answer an old question.
    """
    result = sample.copy()
    if not path.exists():
        return result, Progress(0, len(result))

    filled = _read(path)
    missing = {"message_id", "label", "note", shown} - set(filled.columns)
    if missing:
        raise LabelError(f"{path.name} has no column {sorted(missing)}")
    if sorted(filled["message_id"]) != sorted(result["message_id"]):
        raise LabelError(
            f"{path.name} does not hold the same messages as the current sample"
        )

    filled = filled.set_index("message_id").loc[result["message_id"]]
    changed = int((filled[shown].to_numpy() != result[shown].to_numpy()).sum())
    if changed:
        raise LabelError(
            f"{path.name}: the '{shown}' column differs on {changed} rows, "
            "so those labels answer an old question"
        )

    labels = filled["label"].str.strip().str.lower()
    wrong = sorted(set(labels) - {*ANSWERS, ""})
    if wrong:
        raise LabelError(f"{path.name}: labels must be yes or no, not {wrong}")

    result["label"] = labels.to_numpy()
    result["note"] = filled["note"].to_numpy()
    return result, Progress(int((labels != "").sum()), len(result))


def score_time(labelled: pd.DataFrame) -> TimeScore:
    """Score a fully labelled time sample."""
    matched = labelled[labelled["group"] == "matched"]
    unmatched = labelled[labelled["group"] == "unmatched"]
    per_kind = {}
    for kind in KINDS:
        holds_kind = matched["kinds"].str.split(";").map(lambda kinds: kind in kinds)
        of_kind = matched[holds_kind]
        per_kind[kind] = (int((of_kind["label"] == "yes").sum()), len(of_kind))
    return TimeScore(
        correct=int((matched["label"] == "yes").sum()),
        matched=len(matched),
        per_kind=per_kind,
        missed=unmatched.loc[unmatched["label"] == "yes", ["message_id", "note"]],
        unmatched=len(unmatched),
    )


def score_mapping(labelled: pd.DataFrame) -> pd.DataFrame:
    """Give, per intent, the share of messages that fit the category rule.

    An intent below 70% is flagged for the owner; nothing is changed here.
    """
    fits = labelled.assign(fits=labelled["label"] == "yes")
    scores = (
        fits.groupby(["category", "intent", "status"], sort=False)["fits"]
        .agg(fits="sum", read="count")
        .reset_index()
    )
    scores["share"] = scores["fits"] / scores["read"]
    scores["below_target"] = scores["share"] < MAPPING_TARGET
    return scores

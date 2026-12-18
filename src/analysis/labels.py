"""Score the labels the owner filled in by hand.

This module only reads. It never fills in a label, and it gives no score until
every row has one: a share from half a sample would look like a result.

The two label files are checked differently. A time label judges what a rule
found, so it dies when the rule changes. A mapping label judges "does this
message fit this category", and changing the mapping is the point of the review,
so it is read from the label file alone and stays valid as evidence.
"""

from pathlib import Path
from typing import NamedTuple

import pandas as pd

from analysis.categories import CATEGORY_RULES, STATUSES
from analysis.samples import PER_CHECK_INTENT
from analysis.time_rules import KINDS

ANSWERS = ("yes", "no")
TIME_TARGET = 0.90
RULE_TARGET = 0.90
MAPPING_TARGET = 0.70


class LabelError(Exception):
    """A label file cannot be trusted as it is."""


class Progress(NamedTuple):
    """How much of a sample has a label."""

    done: int
    total: int

    @property
    def complete(self) -> bool:
        return self.total > 0 and self.done == self.total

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


class RuleScore(NamedTuple):
    """Precision of one rule on its skim sample."""

    correct: int
    total: int
    wrong: pd.DataFrame

    @property
    def share(self) -> float:
        return self.correct / self.total

    @property
    def accepted(self) -> bool:
        return self.share >= RULE_TARGET


def _read(path: Path, needed: set[str]) -> pd.DataFrame:
    """Read a file saved by Excel: a byte order mark, CRLF and ";" are all fine."""
    try:
        with path.open(encoding="utf-8-sig") as file:
            header = file.readline()
        # Excel separates with ";" on computers where "," is the decimal mark.
        separator = ";" if ";" in header and "," not in header else ","
        filled = pd.read_csv(
            path, sep=separator, encoding="utf-8-sig", dtype=str, keep_default_na=False
        )
    except UnicodeDecodeError:
        raise LabelError(
            f'{path.name} is not UTF-8. In Excel, save it as "CSV UTF-8".'
        ) from None
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise LabelError(f"{path.name} is not a readable CSV file: {error}") from None
    missing = needed - set(filled.columns)
    if missing:
        raise LabelError(f"{path.name} has no column {sorted(missing)}")
    return filled


def _answers(filled: pd.DataFrame, name: str) -> pd.Series:
    """Return the labels as "yes", "no" or "", whatever case Excel left them in."""
    labels = filled["label"].str.strip().str.lower()
    wrong = sorted(set(labels) - {*ANSWERS, ""})
    if wrong:
        raise LabelError(f"{name}: labels must be yes or no, not {wrong}")
    return labels


def read_labels(
    path: Path, sample: pd.DataFrame, shown: str
) -> tuple[pd.DataFrame, Progress]:
    """Return the sample with the owner's labels and notes added.

    ``shown`` is the column the owner judged. If it no longer equals the current
    sample, the old labels answer an old question.
    """
    result = sample.copy()
    if not path.exists():
        return result, Progress(0, len(result))

    filled = _read(path, {"message_id", "label", "note", shown})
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

    labels = _answers(filled, path.name)
    result["label"] = labels.to_numpy()
    result["note"] = filled["note"].to_numpy()
    return result, Progress(int((labels != "").sum()), len(result))


def _check_mapping_rows(
    filled: pd.DataFrame, prepared: pd.DataFrame, name: str
) -> None:
    """Refuse a file that lost, repeated or mixed up rows.

    The current sample cannot be the reference, because it changes with the
    mapping. The file's own status says how many rows each intent needs:
    Check needs a full draw and Draft has none.
    """
    if filled.empty:
        raise LabelError(f"{name}: no rows")
    if not filled["message_id"].is_unique:
        raise LabelError(f"{name}: a message_id appears twice")

    real = prepared.set_index("message_id")["intent"]
    unknown = sorted(set(filled["message_id"]) - set(real.index))
    if unknown:
        raise LabelError(f"{name}: unknown message_id {unknown[:3]}")
    differs = filled["intent"].to_numpy() != real.loc[filled["message_id"]].to_numpy()
    if differs.any():
        raise LabelError(
            f"{name}: the intent differs from the prepared data on "
            f"{int(differs.sum())} rows, first {filled['message_id'][differs].iloc[0]}"
        )

    for column, known in (("category", CATEGORY_RULES), ("status", STATUSES)):
        unknown = sorted(set(filled[column]) - set(known))
        if unknown:
            raise LabelError(f"{name}: unknown {column} {unknown}")

    available = real.value_counts()
    for intent, rows in filled.groupby("intent"):
        if rows["category"].nunique() > 1 or rows["status"].nunique() > 1:
            raise LabelError(f"{name}: {intent} has two categories or statuses")
        size = PER_CHECK_INTENT if rows["status"].iloc[0] == "Check" else 0
        expected = min(size, available[intent])
        if len(rows) != expected:
            raise LabelError(
                f"{name}: {intent} has {len(rows)} rows, expected {expected}"
            )


def read_mapping_labels(
    path: Path, prepared: pd.DataFrame
) -> tuple[pd.DataFrame, Progress]:
    """Return the mapping label file, checked against the prepared data only.

    The category and status in the file are what the owner judged, so they are
    kept even after ``categories.csv`` has moved on.
    """
    columns = ["message_id", "intent", "category", "status", "label"]
    if not path.exists():
        return pd.DataFrame(columns=columns), Progress(0, 0)

    filled = _read(path, set(columns))
    _check_mapping_rows(filled, prepared, path.name)
    labels = _answers(filled, path.name)
    result = filled[columns].assign(label=labels)
    return result, Progress(int((labels != "").sum()), len(result))


def mapping_changes(labelled: pd.DataFrame, categories: pd.DataFrame) -> list[str]:
    """Say which intents were moved or re-marked since they were labelled.

    An intent marked Check that has no rows in the file is listed too, or a
    change from Draft to Check would go unnoticed.
    """
    current = categories.set_index("intent")
    changes = []
    for old in labelled.drop_duplicates("intent").sort_values("intent").itertuples():
        if old.intent not in current.index:
            changes.append(f"{old.intent}: no longer in categories.csv")
            continue
        new = current.loc[old.intent]
        parts = [
            f"{column} {before} -> {after}"
            for column, before, after in (
                ("category", old.category, new["category"]),
                ("status", old.status, new["status"]),
            )
            if before != after
        ]
        if parts:
            changes.append(f"{old.intent}: {'; '.join(parts)}")
    to_check = set(categories.loc[categories["status"] == "Check", "intent"])
    changes.extend(
        f"{intent}: Check now, not labelled"
        for intent in sorted(to_check - set(labelled["intent"]))
    )
    return changes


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


def score_rule(labelled: pd.DataFrame) -> RuleScore:
    """Score a fully labelled skim sample, where every row is a match."""
    yes = labelled["label"] == "yes"
    return RuleScore(
        correct=int(yes.sum()),
        total=len(labelled),
        wrong=labelled.loc[~yes, ["message_id", "note"]],
    )


def score_mapping(labelled: pd.DataFrame) -> pd.DataFrame:
    """Give, per intent, the share of messages that fit the category rule.

    An intent below 70% is flagged for the owner; nothing is changed here.
    """
    fits = labelled.assign(fits=labelled["label"] == "yes").sort_values(
        ["category", "intent"]
    )
    scores = (
        fits.groupby(["category", "intent", "status"], sort=False)["fits"]
        .agg(fits="sum", read="count")
        .reset_index()
    )
    scores["share"] = scores["fits"] / scores["read"]
    scores["below_target"] = scores["share"] < MAPPING_TARGET
    return scores

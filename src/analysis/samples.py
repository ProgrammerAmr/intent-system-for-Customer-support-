"""Draw the messages the owner reads and labels by hand.

Every draw uses a fixed seed on rows sorted by ``message_id``, so a rebuild
gives the same file on Linux and Windows. The files are written by code only.
The owner fills in a copy under ``analysis/labels/``.
"""

import random
from pathlib import Path

import pandas as pd

from analysis.categories import CATEGORY_RULES
from analysis.time_rules import time_kinds
from banking_data.prepare import write_csv

ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = ROOT / "analysis" / "samples"
MAPPING_FILE = "mapping_review.csv"
TIME_FILE = "time_rules.csv"

SEED = 2026
PER_INTENT = 10
PER_CHECK_INTENT = 20
PER_TIME_GROUP = 100

MAPPING_COLUMNS = [
    "message_id", "category", "status", "rule", "intent", "text", "label", "note",
]
TIME_COLUMNS = ["message_id", "group", "question", "kinds", "text", "label", "note"]
QUESTIONS = {
    "matched": "Are all the kinds shown really in the message?",
    "unmatched": "Did the rules miss a time expression?",
}


def _draw(ids: list[str], size: int, stream: str) -> list[str]:
    """Pick ids at random, the same ones every time.

    Each stream has its own generator, so a change to one intent leaves the
    sample of every other intent as it was.
    """
    chosen = random.Random(f"{SEED}:{stream}").sample(sorted(ids), min(size, len(ids)))
    return sorted(chosen)


def mapping_sample(prepared: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    """Draw 10 messages per intent, and 20 for each intent marked Check."""
    by_id = prepared.set_index("message_id")
    order = {name: number for number, name in enumerate(CATEGORY_RULES)}
    ordered = categories.sort_values(
        ["category", "intent"],
        key=lambda column: column.map(order) if column.name == "category" else column,
    )

    rows = []
    for mapping in ordered.itertuples():
        ids = prepared.loc[prepared["intent"] == mapping.intent, "message_id"]
        size = PER_CHECK_INTENT if mapping.status == "Check" else PER_INTENT
        for message_id in _draw(ids.to_list(), size, mapping.intent):
            rows.append(
                {
                    "message_id": message_id,
                    "category": mapping.category,
                    "status": mapping.status,
                    "rule": CATEGORY_RULES[mapping.category],
                    "intent": mapping.intent,
                    "text": by_id.at[message_id, "text_display"],
                    "label": "",
                    "note": "",
                }
            )
    return pd.DataFrame(rows, columns=MAPPING_COLUMNS)


def time_sample(prepared: pd.DataFrame) -> pd.DataFrame:
    """Draw 100 messages the time rules match and 100 they do not."""
    by_id = prepared.set_index("message_id")
    kinds = {
        row.message_id: ";".join(time_kinds(row.text_analysis))
        for row in prepared.itertuples()
    }
    groups = {
        "matched": [message_id for message_id, found in kinds.items() if found],
        "unmatched": [message_id for message_id, found in kinds.items() if not found],
    }

    rows = [
        {
            "message_id": message_id,
            "group": group,
            "question": QUESTIONS[group],
            "kinds": kinds[message_id],
            "text": by_id.at[message_id, "text_display"],
            "label": "",
            "note": "",
        }
        for group, ids in groups.items()
        for message_id in _draw(ids, PER_TIME_GROUP, group)
    ]
    return pd.DataFrame(rows, columns=TIME_COLUMNS)


def write_samples(
    prepared: pd.DataFrame, categories: pd.DataFrame, out_dir: Path = SAMPLES_DIR
) -> dict[str, pd.DataFrame]:
    """Write both sample files and return them by file name."""
    samples = {
        MAPPING_FILE: mapping_sample(prepared, categories),
        TIME_FILE: time_sample(prepared),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in samples.items():
        # The byte order mark tells Excel on Windows that the file is UTF-8.
        write_csv(frame, out_dir / name, encoding="utf-8-sig")
    return samples

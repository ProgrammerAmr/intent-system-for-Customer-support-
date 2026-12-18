"""Draw the messages the owner reads and labels by hand.

Every draw uses a fixed seed on rows sorted by ``message_id``, so a rebuild
gives the same file on Linux and Windows. The files are written by code only.
The owner fills in a copy under ``analysis/labels/``.
"""

import random
from pathlib import Path

import pandas as pd

from analysis.categories import CATEGORY_RULES
from analysis.questions import money_found, negation_found
from analysis.similarity import THRESHOLDS, overlap_pairs
from analysis.time_rules import time_kinds
from banking_data.prepare import write_csv

ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = ROOT / "analysis" / "samples"
MAPPING_FILE = "mapping_review.csv"
TIME_FILE = "time_rules.csv"
PAIRS_FILE = "similarity_pairs.csv"
NEGATION_FILE = "negation_rule.csv"
MONEY_FILE = "money_rule.csv"
# Sample file -> the rule of 02 it checks.
RULE_FILES = {NEGATION_FILE: "negation", MONEY_FILE: "money"}

SEED = 2026
PER_CHECK_INTENT = 10
PER_TIME_GROUP = 50
PER_RULE = 20

MAPPING_COLUMNS = [
    "message_id", "category", "status", "rule", "intent", "text", "label", "note",
]
TIME_COLUMNS = ["message_id", "group", "question", "kinds", "text", "label", "note"]
RULE_COLUMNS = ["message_id", "group", "question", "found", "text", "label", "note"]
PAIR_SAMPLE_COLUMNS = [
    "setting", "pair_id", "score", "band",
    "id_a", "intent_a", "text_a", "id_b", "intent_b", "text_b",
]
QUESTIONS = {
    "matched": "Are all the kinds shown really in the message?",
    "unmatched": "Did the rules miss a time expression?",
}

# Rule -> the column it reads, the function that matches, what "yes" means.
RULES = {
    "negation": (
        "text_analysis",
        negation_found,
        "Yes = the message really contains a negation word used as negation.",
    ),
    "money": (
        "text_display",
        money_found,
        "Yes = the matched text is an amount of money. "
        "If several are shown, all of them are.",
    ),
}


def _draw(ids: list[str], size: int, stream: str) -> list[str]:
    """Pick ids at random, the same ones every time.

    Each stream has its own generator, so a change to one intent leaves the
    sample of every other intent as it was.
    """
    chosen = random.Random(f"{SEED}:{stream}").sample(sorted(ids), min(size, len(ids)))
    return sorted(chosen)


def mapping_sample(prepared: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    """Draw 10 messages for each intent marked Check, none for the others."""
    by_id = prepared.set_index("message_id")
    order = {name: number for number, name in enumerate(CATEGORY_RULES)}
    ordered = categories.sort_values(
        ["category", "intent"],
        key=lambda column: column.map(order) if column.name == "category" else column,
    )

    rows = []
    for mapping in ordered[ordered["status"] == "Check"].itertuples():
        ids = prepared.loc[prepared["intent"] == mapping.intent, "message_id"]
        for message_id in _draw(ids.to_list(), PER_CHECK_INTENT, mapping.intent):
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
    """Draw 50 messages the time rules match and 50 they do not."""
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


def rule_sample(prepared: pd.DataFrame, name: str) -> pd.DataFrame:
    """Draw 20 messages that one rule matches, to check what it finds.

    Only matches are drawn: money is rare, so unmatched messages would nearly
    all be right. What a rule misses is therefore not measured.
    """
    column, find, question = RULES[name]
    by_id = prepared.set_index("message_id")
    found = {
        message_id: matches
        for message_id, text in by_id[column].items()
        if (matches := find(text))
    }
    rows = [
        {
            "message_id": message_id,
            "group": name,
            "question": question,
            # In brackets, so a spreadsheet keeps "12.50" as typed.
            "found": " ".join(f"[{match}]" for match in found[message_id]),
            "text": by_id.at[message_id, "text_display"],
            "label": "",
            "note": "",
        }
        for message_id in _draw(list(found), PER_RULE, name)
    ]
    return pd.DataFrame(rows, columns=RULE_COLUMNS)


def band(score: float) -> str:
    """Name the threshold band of a score of at least the lowest threshold."""
    low, middle, high = THRESHOLDS
    if score >= high:
        return f"{high:.2f}+"
    if score >= middle:
        return f"{middle:.2f}-{high:.2f}"
    return f"{low:.2f}-{middle:.2f}"


def pair_sample(
    prepared: pd.DataFrame, closest: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """List every different-intent pair at the lowest threshold or higher.

    Nothing is drawn at random: the owner reads all of them side by side.
    """
    texts = prepared.set_index("message_id")["text_display"]
    rows = []
    for setting in sorted(closest):
        pairs = overlap_pairs(closest[setting])
        pairs = pairs[pairs["score"] >= THRESHOLDS[0]].sort_values(
            ["score", "id_a", "id_b"], ascending=[False, True, True]
        )
        rows.extend(
            (
                setting, f"{row.id_a}__{row.id_b}", row.score, band(row.score),
                row.id_a, row.intent_a, texts[row.id_a],
                row.id_b, row.intent_b, texts[row.id_b],
            )
            for row in pairs.itertuples()
        )
    return pd.DataFrame(rows, columns=PAIR_SAMPLE_COLUMNS)


def write_samples(
    prepared: pd.DataFrame, categories: pd.DataFrame, out_dir: Path = SAMPLES_DIR
) -> dict[str, pd.DataFrame]:
    """Write the sample files to label and return them by file name."""
    samples = {
        MAPPING_FILE: mapping_sample(prepared, categories),
        TIME_FILE: time_sample(prepared),
        **{file: rule_sample(prepared, name) for file, name in RULE_FILES.items()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in samples.items():
        # The byte order mark tells Excel on Windows that the file is UTF-8.
        write_csv(frame, out_dir / name, encoding="utf-8-sig")
    return samples

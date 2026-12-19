"""Write the tables the owner loads into Tableau (02, "Tables and grain").

Grain means what one row stands for, and every table here has one grain.
Python calculates; Tableau only filters, counts and divides those counts. No
rule is defined here: each value comes from the module that already owns it,
so a dashboard cannot disagree with the report.

``vocabulary_coverage`` is not in 02's list. The owner added it so that the
approved Q3 finding has its curve.
"""

from pathlib import Path

import pandas as pd

from analysis import questions, similarity
from analysis.exploration import (
    intent_shares,
    messages_with_categories,
    money_flags,
    negation_flags,
    q3_vocabulary,
    q4_words,
    time_flags,
)
from analysis.samples import ROOT
from analysis.time_rules import KINDS, time_kinds
from banking_data.prepare import PREPARED_DIR, write_csv

TABLEAU_DIR = ROOT / "analysis" / "tableau"

MESSAGE_COLUMNS = [
    "message_id", "intent", "category", "status", "text_display", "word_count",
    "has_negation", "states_time", *KINDS, "has_question_mark",
    "two_or_more_sentences", "has_money_amount",
]
# Column in ``intents`` -> the per-message flag it adds up.
INTENT_FLAGS = {
    "negation": "has_negation",
    "states_time": "states_time",
    **{kind: kind for kind in KINDS},
    "question_mark": "has_question_mark",
    "two_or_more_sentences": "two_or_more_sentences",
    "money": "has_money_amount",
}
PAIR_COLUMNS = [
    "pair_id", "message_id_a", "message_id_b", "intent_a", "intent_b",
    "intent_pair", "category_a", "category_b", "text_display_a",
    "text_display_b", "score",
]


def messages_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One prepared training message per row, with its per-message measures."""
    text, shown = rows["text_analysis"], rows["text_display"]
    kinds = text.map(time_kinds)
    table = rows.assign(
        word_count=text.map(questions.word_count),
        has_negation=negation_flags(rows)["negation"],
        states_time=time_flags(rows)["time"],
        **{kind: kinds.map(lambda found, kind=kind: kind in found) for kind in KINDS},
        has_question_mark=shown.map(questions.has_question_mark),
        two_or_more_sentences=shown.map(questions.sentence_count) >= 2,
        has_money_amount=money_flags(rows)["money"],
    )
    return table[MESSAGE_COLUMNS]


def intents_table(messages: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    """One intent per row.

    Counts sit beside the shares because a category share must be
    SUM(count) / SUM(messages): averaging intent shares would give a small
    intent the same weight as a large one.
    """
    flags = {name: messages[column] for name, column in INTENT_FLAGS.items()}
    table = intent_shares(messages, flags)
    by_intent = messages.groupby("intent")["word_count"]
    table["median_words"] = table["intent"].map(by_intent.median())
    table["negation_in_name"] = table["intent"].map(questions.negation_by_name)
    own = terms.groupby("intent")["own_word"].sum()
    table["own_words"] = table["intent"].map(own).fillna(0).astype(int)
    measures = [column for name in INTENT_FLAGS for column in (name, f"share_{name}")]
    columns = [
        "intent", "category", "status", "negation_in_name", "messages",
        "median_words", *measures, "own_words",
    ]
    return table[columns].sort_values("intent", ignore_index=True)


def terms_table(terms: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    """One word within one intent per row.

    ``rank`` counts hidden words too, so ``rank_shown`` numbers only the words
    that are displayed: 1 to 10 are the list Q4 judged. Hidden words have no
    ``rank_shown``. ``own_word`` marks a listed word that no other intent lists.
    """
    table = terms.sort_values(["intent", "rank"], ignore_index=True)
    shown = table[~table["hidden"]]
    table["rank_shown"] = (shown.groupby("intent").cumcount() + 1).astype("Int64")
    words = q4_words(terms, categories)
    own = words[(words["ranking"] == "standardised") & words["only_here"]]
    own_words = set(zip(own["intent"], own["word"]))
    table["own_word"] = [
        pair in own_words for pair in zip(table["intent"], table["term"])
    ]
    return table


def pairs_table(closest: pd.DataFrame, messages: pd.DataFrame) -> pd.DataFrame:
    """One unordered pair of messages with different intents per row.

    Only pairs at or above the lowest threshold that was checked are kept.
    ``intent_pair`` ignores which intent holds the earlier message, so Tableau
    counts (A, B) and (B, A) together, as Q5 does.
    """
    pairs = similarity.overlap_pairs(closest)
    pairs = pairs[pairs["score"] >= min(similarity.THRESHOLDS)]
    by_id = messages.set_index("message_id")
    table = pairs.rename(columns={"id_a": "message_id_a", "id_b": "message_id_b"})
    table["pair_id"] = table["message_id_a"] + "__" + table["message_id_b"]
    table["intent_pair"] = [
        " + ".join(sorted(names))
        for names in zip(table["intent_a"], table["intent_b"])
    ]
    for side in ("a", "b"):
        ids = table[f"message_id_{side}"]
        table[f"category_{side}"] = ids.map(by_id["category"])
        table[f"text_display_{side}"] = ids.map(by_id["text_display"])
    return table[PAIR_COLUMNS].reset_index(drop=True)


def build_tables(
    prepared: pd.DataFrame,
    categories: pd.DataFrame,
    closest: pd.DataFrame,
    terms: pd.DataFrame,
    change_log: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Return every table by file name.

    ``closest`` is the single-word closest-message table and ``terms`` the
    log-odds table at the main setting.
    """
    rows = messages_with_categories(prepared, categories)
    messages = messages_table(rows)
    words = terms_table(terms, categories)
    tables = {
        "messages.csv": messages,
        "intents.csv": intents_table(messages, words),
        "intent_terms.csv": words,
        "overlap_pairs.csv": pairs_table(closest, messages),
        "preparation_steps.csv": change_log,
        "vocabulary_coverage.csv": q3_vocabulary(rows)["curve"],
    }
    return {name: _round(table) for name, table in tables.items()}


def _round(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the same decimals on Linux and Windows."""
    rounded = table.copy()
    floats = rounded.select_dtypes("float").columns
    rounded[floats] = rounded[floats].round(similarity.DECIMALS)
    return rounded


def write_tableau(
    prepared: pd.DataFrame,
    categories: pd.DataFrame,
    closest: pd.DataFrame,
    terms: pd.DataFrame,
    tableau_dir: Path = TABLEAU_DIR,
) -> dict[Path, pd.DataFrame]:
    """Write the Tableau tables and return them by path."""
    change_log = pd.read_csv(
        PREPARED_DIR / "change_log.csv",
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
    )
    tables = build_tables(prepared, categories, closest, terms, change_log)
    tableau_dir.mkdir(parents=True, exist_ok=True)
    files = {tableau_dir / name: table for name, table in tables.items()}
    for path, table in files.items():
        # The byte order mark lets Excel on Windows read "£" correctly.
        write_csv(table, path, "utf-8-sig")
    return files

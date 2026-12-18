"""Measure how much wording two messages share.

This is word-overlap similarity: TF-IDF weights and cosine similarity. It does
not measure meaning. TF-IDF is fitted on all prepared training messages; the
measure describes them and nothing is held out.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

# Setting name -> the n-gram sizes TF-IDF counts.
SETTINGS = {"words": (1, 1), "words_and_pairs": (1, 2)}
THRESHOLDS = (0.80, 0.85, 0.90)
BLOCK_ROWS = 1000
DECIMALS = 6

CLOSEST_COLUMNS = ["message_id", "intent", "closest_id", "closest_intent", "score"]
PAIR_COLUMNS = ["id_a", "id_b", "intent_a", "intent_b", "score"]
COUNT_COLUMNS = ["setting", "unit", "threshold", "count"]


def vectors(texts: list[str], ngram_range: tuple[int, int] = (1, 1)) -> csr_matrix:
    """Return one TF-IDF row of length 1 per ``text_analysis`` value.

    Words are split on spaces only, so they match the log-odds words.
    """
    vectorizer = TfidfVectorizer(
        token_pattern=r"\S+", lowercase=False, ngram_range=ngram_range
    )
    return vectorizer.fit_transform(texts)


def closest_messages(
    matrix: csr_matrix, ids: list[str], block_rows: int = BLOCK_ROWS
) -> list[tuple[str, str, float]]:
    """Return (id, closest other id, score) for every message, ordered by id.

    Ties go to the smallest id. The full table of scores would not fit in
    memory comfortably, so it is built one block of rows at a time.
    """
    order = np.argsort(np.array(ids), kind="stable")
    matrix, names = matrix[order], [ids[i] for i in order]
    found = []
    for start in range(0, len(names), block_rows):
        # Rows have length 1, so the dot product is the cosine similarity.
        scores = (matrix[start : start + block_rows] @ matrix.T).toarray()
        scores = np.round(scores, DECIMALS)
        rows = np.arange(len(scores))
        scores[rows, rows + start] = -1
        # argmax takes the first of equal scores, which is the smallest id.
        best = scores.argmax(axis=1)
        found.extend(
            (names[start + row], names[column], float(scores[row, column]))
            for row, column in zip(rows, best)
        )
    return found


def closest_table(prepared: pd.DataFrame, setting: str) -> pd.DataFrame:
    """Return each message's closest message and both intents."""
    rows = prepared.sort_values("message_id")
    matrix = vectors(rows["text_analysis"].to_list(), SETTINGS[setting])
    intents = dict(zip(rows["message_id"], rows["intent"]))
    return pd.DataFrame(
        [
            (first, intents[first], second, intents[second], score)
            for first, second, score in closest_messages(
                matrix, rows["message_id"].to_list()
            )
        ],
        columns=CLOSEST_COLUMNS,
    )


def overlap_pairs(closest: pd.DataFrame) -> pd.DataFrame:
    """Turn closest messages with another intent into unordered pairs.

    Each pair is stored once, smaller id first, so two messages that are each
    other's closest count once.
    """
    pairs = {}
    for row in closest[closest["intent"] != closest["closest_intent"]].itertuples():
        (id_a, intent_a), (id_b, intent_b) = sorted(
            [(row.message_id, row.intent), (row.closest_id, row.closest_intent)]
        )
        pairs[id_a, id_b] = (id_a, id_b, intent_a, intent_b, row.score)
    return pd.DataFrame(
        [pairs[key] for key in sorted(pairs)], columns=PAIR_COLUMNS
    )


def different_intent_counts(closest: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count different-intent messages and pairs at each threshold."""
    rows = []
    for setting, table in closest.items():
        messages = table[table["intent"] != table["closest_intent"]]
        for unit, found in (("messages", messages), ("pairs", overlap_pairs(table))):
            rows.extend(
                (setting, unit, threshold, int((found["score"] >= threshold).sum()))
                for threshold in THRESHOLDS
            )
    return pd.DataFrame(rows, columns=COUNT_COLUMNS)

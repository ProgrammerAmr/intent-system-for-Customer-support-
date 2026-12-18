"""Find the words that set one intent apart from all the others.

A word is counted once per message, so one repetitive message cannot dominate.
The log-odds compare the share of messages with the word inside the intent with
the share everywhere else. Ranking divides by the standard error, because raw
log-odds favours rare words. Nothing here draws a conclusion.
"""

import math
from collections import Counter

import pandas as pd

MIN_OVERALL = 10
MIN_IN_INTENT = 5
SMOOTHING = 0.5
SMOOTHINGS = (0.5, 1.0, 5.0)
# Ranking name -> the column it sorts by.
RANKINGS = {"raw": "delta", "standardised": "z"}
TOP = 10
EXTRA_INTENT = "card_arrival"
# Scores are rounded before ranking: a last-bit difference between two systems
# must not swap two words.
DECIMALS = 6

# Hidden in displayed top lists only; every word is still computed. Question
# words, "from" and negations are left out on purpose: they carry meaning here.
# scikit-learn's list would hide several of them.
HIDDEN_WORDS = frozenset(
    "a an the and or but if of to in on at for with by is are am was be been "
    "it this that i me my you your we do does have has can".split()
)

TERM_COLUMNS = [
    "intent", "term", "x1", "n1", "x2", "n2", "delta", "se", "z", "rank", "hidden",
]
SETTING_COLUMNS = [
    "intent", "smoothing", "ranking", "top_words", "shared_with_baseline",
]


def message_words(text: str) -> set[str]:
    """Return the words of one ``text_analysis`` value, each once."""
    return set(text.split())


def log_odds(x1: int, n1: int, x2: int, n2: int, s: float) -> tuple[float, float, float]:
    """Return the log-odds difference, its standard error and their ratio.

    x is the number of messages with the word and n the number of messages;
    1 is the chosen intent and 2 every other one. s keeps zero counts finite.
    """
    delta = math.log((x1 + s) / (n1 - x1 + s)) - math.log((x2 + s) / (n2 - x2 + s))
    se = math.sqrt(
        1 / (x1 + s) + 1 / (n1 - x1 + s) + 1 / (x2 + s) + 1 / (n2 - x2 + s)
    )
    return delta, se, delta / se


def intent_terms(prepared: pd.DataFrame, s: float = SMOOTHING) -> pd.DataFrame:
    """Score every frequent enough word of every intent.

    ``rank`` orders all of an intent's words by z, hidden ones included.
    """
    words = prepared["text_analysis"].map(message_words)
    overall = Counter(word for found in words for word in found)
    total = len(prepared)

    rows = []
    for intent, found_in_intent in words.groupby(prepared["intent"]):
        inside = Counter(word for found in found_in_intent for word in found)
        n1 = len(found_in_intent)
        for term, x1 in inside.items():
            if x1 < MIN_IN_INTENT or overall[term] < MIN_OVERALL:
                continue
            x2, n2 = overall[term] - x1, total - n1
            delta, se, z = (
                round(value, DECIMALS) for value in log_odds(x1, n1, x2, n2, s)
            )
            rows.append(
                (intent, term, x1, n1, x2, n2, delta, se, z, 0, term in HIDDEN_WORDS)
            )
    terms = pd.DataFrame(rows, columns=TERM_COLUMNS)
    terms = terms.sort_values(
        ["intent", "z", "term"], ascending=[True, False, True], ignore_index=True
    )
    terms["rank"] = terms.groupby("intent").cumcount() + 1
    return terms


def top_words(terms: pd.DataFrame, intent: str, ranking: str = "standardised") -> list[str]:
    """Return an intent's best words as displayed, without the hidden ones."""
    shown = terms[(terms["intent"] == intent) & ~terms["hidden"]]
    ordered = shown.sort_values(
        [RANKINGS[ranking], "term"], ascending=[False, True]
    )
    return ordered["term"].head(TOP).to_list()


def settings_intents(prepared: pd.DataFrame, categories: pd.DataFrame) -> list[str]:
    """Choose the intents for the settings comparison before seeing any result.

    Per category: the most, the median and the fewest messages, ties going to
    the alphabetically first intent. ``card_arrival`` is added if missing.
    """
    counts = prepared["intent"].value_counts()
    chosen = []
    for _, group in categories.groupby("category"):
        fewest_first = sorted(group["intent"], key=lambda name: (counts[name], name))
        most = min(group["intent"], key=lambda name: (-counts[name], name))
        median = fewest_first[(len(fewest_first) - 1) // 2]
        chosen.extend([most, median, fewest_first[0]])
    if EXTRA_INTENT not in chosen:
        chosen.append(EXTRA_INTENT)
    return sorted(set(chosen))


def compare_settings(prepared: pd.DataFrame, intents: list[str]) -> pd.DataFrame:
    """List each setting's top words and how many the baseline shares.

    The baseline is smoothing 0.5 with standardised ranking. No setting is
    chosen here.
    """
    scored = {s: intent_terms(prepared, s) for s in SMOOTHINGS}
    rows = []
    for intent in intents:
        baseline = set(top_words(scored[SMOOTHING], intent))
        for s in SMOOTHINGS:
            for ranking in RANKINGS:
                found = top_words(scored[s], intent, ranking)
                shared = len(baseline & set(found))
                rows.append((intent, s, ranking, ";".join(found), shared))
    return pd.DataFrame(rows, columns=SETTING_COLUMNS)

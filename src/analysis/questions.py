"""The definitions behind the six analytical questions of 02.

Written and committed before any final number (validation check 1). Changing a
rule after a result is seen breaks that check.

Which text each rule reads:

- ``text_analysis`` for words (negation, time, vocabulary): lowercase, no
  punctuation, "don't" kept as one word.
- ``text_display`` for sentences, question marks and money: punctuation,
  decimal points and currency symbols are still there.

Questions that need no new code:

- Q4, distinctive words: ``log_odds.intent_terms`` unchanged. Main setting:
  smoothing 0.5, standardised ranking. Variant for check 4: raw ranking.
- Q5, overlap: ``similarity`` unchanged. The unit is the pair from
  ``overlap_pairs``. Main setting: "words" at 0.85. Variants for check 4: 0.80,
  0.90 and "words_and_pairs".

Groups compared. "Higher" is the group the preliminary result expects to be
higher:

- Q1 (negation): Failure or delay against Information & requests.
- Q2 (time): Failure or delay against Information & requests.
- Q6 (money): Fees & amounts against all other messages.

The single-intent numbers in 02 for Q2 and Q6 are reported beside these, but a
group of one intent cannot test check 3.

Check 3, a pattern is not carried by one or two large intents. It passes if:

- Q1, Q2, Q6: at least two thirds of the intents in the higher group have a
  share above the lower group's overall share.
- Q3: the statement "under 5% of the distinct words cover half of all word
  uses" holds inside each of the four categories.
- Q4: for at least two thirds of the intents, the 10 shown words include at
  least 3 that are in no other intent's 10.
- Q5: no single intent pair holds more than one third of the pairs.

Check 4, the result survives one change of settings. It passes if:

- Q1, Q2, Q6: under the variant the difference keeps its sign, its 95% interval
  still excludes 0, and its size is between half and double the main one.
  Variants: Q1 ``NEGATION_WORDS_NARROW``; Q2 any of the three time kinds, so
  timing questions count too; Q6 ``with_decimals=False``.
- Q3: the same statement still holds with ``log_odds.HIDDEN_WORDS`` removed.
- Q4: the raw and standardised rankings share at least 6 of the 10 words for at
  least two thirds of the compared intents.
- Q5: at least 3 of the 5 intent pairs with the most message pairs at 0.85
  (words) are also in the top 5 at 0.80 and at 0.90.
"""

import re
from collections import Counter
from collections.abc import Iterable

from analysis.time_rules import time_kinds

# Q1. Negation.

_NEGATION_PLAIN = (
    "not",
    "no",
    "never",
    "nothing",
    "nobody",
    "none",
    "nor",
    "neither",
    "cannot",
)
_NEGATION_CONTRACTIONS = (
    "can't",
    "don't",
    "won't",
    "didn't",
    "doesn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "hasn't",
    "haven't",
    "hadn't",
    "couldn't",
    "wouldn't",
    "shouldn't",
)
# Typed without the apostrophe, "dont" is common enough to matter.
NEGATION_WORDS = frozenset(
    _NEGATION_PLAIN
    + _NEGATION_CONTRACTIONS
    + tuple(word.replace("'", "") for word in _NEGATION_CONTRACTIONS)
)
# Check 4 variant: without "no" and without the forms that lack an apostrophe.
NEGATION_WORDS_NARROW = frozenset(_NEGATION_PLAIN + _NEGATION_CONTRACTIONS) - {"no"}

# Intents whose name says something did not happen contain negation by definition.
NEGATION_NAME_PARTS = frozenset({"not", "declined", "failed", "unable"})

# A run of end marks followed by a space or the end, so "1.50" is not split.
# "e.g. " does split: a rare over-count that is accepted.
_SENTENCE_END = re.compile(r"[.!?\u2026]+(?=\s|$)")
_LETTER_OR_DIGIT = re.compile(r"[^\W_]")


def negation_found(
    text_analysis: str, words: frozenset[str] = NEGATION_WORDS
) -> tuple[str, ...]:
    """Return the negation words of a message, whole words only, in order."""
    return tuple(word for word in text_analysis.split() if word in words)


def has_negation(text_analysis: str, words: frozenset[str] = NEGATION_WORDS) -> bool:
    """Say whether a message uses at least one negation word."""
    return bool(negation_found(text_analysis, words))


def sentence_count(text_display: str) -> int:
    """Count the pieces between end marks that hold a letter or a digit."""
    pieces = _SENTENCE_END.split(text_display)
    return sum(1 for piece in pieces if _LETTER_OR_DIGIT.search(piece))


def has_question_mark(text_display: str) -> bool:
    """Say whether "?" appears. It undercounts questions: many writers omit it."""
    return "?" in text_display


def word_count(text_analysis: str) -> int:
    """Count the words, for the median length of a message."""
    return len(text_analysis.split())


def negation_by_name(intent: str) -> bool:
    """Say whether an intent's name already contains a negation.

    Check 3 shows the Q1 result without these intents too.
    """
    return not NEGATION_NAME_PARTS.isdisjoint(intent.lower().split("_"))


# Q2. Time.


def states_time(text_analysis: str) -> bool:
    """Say whether a duration or a time point is stated.

    Timing questions ("how long") ask about time and state none, so 02 leaves
    them out.
    """
    return bool({"stated_duration", "time_point"} & set(time_kinds(text_analysis)))


# Q3. Vocabulary concentration.


def half_coverage(
    texts: Iterable[str],
    share: float = 0.5,
    drop: frozenset[str] = frozenset(),
) -> tuple[int, int]:
    """Return (k, distinct words) over ``text_analysis`` values.

    k is the smallest number of distinct words whose uses add up to at least
    ``share`` of all word uses. Every use counts, not once per message.
    """
    uses = Counter(word for text in texts for word in text.split() if word not in drop)
    needed = share * sum(uses.values())
    covered = 0
    for k, count in enumerate(sorted(uses.values(), reverse=True), start=1):
        covered += count
        if covered >= needed:
            return k, len(uses)
    return 0, 0


# Q6. Money amounts.

_NUMBER = r"\d+(?:[.,]\d+)*"
_SYMBOL = r"[£€$]"
_CURRENCY_AFTER = r"(?:pounds?|euros?|dollars?|gbp|eur|usd|cents?|pence)\b"
_CURRENCY_MONEY = (
    rf"{_SYMBOL} ?{_NUMBER}",
    rf"{_NUMBER} ?{_SYMBOL}",
    rf"{_NUMBER} ?{_CURRENCY_AFTER}",
    rf"{_NUMBER}p\b",
    rf"\b(?:gbp|eur|usd) ?{_NUMBER}",
)
# Exactly two decimals, such as "12.50". It also catches a time like "12.30",
# which is why check 4 drops it.
_TWO_DECIMALS = r"(?<![\d.])(?:\d+,)*\d+\.\d{2}(?!\.?\d)"

_MONEY = re.compile("|".join(_CURRENCY_MONEY))
_MONEY_WITH_DECIMALS = re.compile("|".join((*_CURRENCY_MONEY, _TWO_DECIMALS)))


def money_found(text_display: str, with_decimals: bool = True) -> tuple[str, ...]:
    """Return the amounts of money a message shows, lowercased, in order.

    It reads ``text_display`` because ``text_analysis`` turns "1.50" into "1 50".
    A currency word with no number next to it is not an amount.
    """
    pattern = _MONEY_WITH_DECIMALS if with_decimals else _MONEY
    return tuple(pattern.findall(text_display.lower()))


def has_money_amount(text_display: str, with_decimals: bool = True) -> bool:
    """Say whether a message shows at least one amount of money."""
    return bool(money_found(text_display, with_decimals))

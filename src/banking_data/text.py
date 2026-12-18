"""The versions of a message's text, shared by the audit and the preparation.

``matching_key`` decides which rows count as the same message, so it decides
which rows are removed. It is frozen: a test pins its output. Later text rules
for word counts belong in ``text_analysis``, which may then stop sharing the
private helper.
"""

import re

# Written as words before punctuation goes, so "£1" and "€1" stay different.
CURRENCY_WORDS = {"£": "pound", "€": "euro", "$": "dollar"}

# \W is anything that is not a letter, digit or underscore; "_" is added here.
_NOT_LETTER_OR_DIGIT = re.compile(r"[\W_]+")


def _words_only(text: str) -> str:
    """Lowercase, spell out currency, and keep only letters and digits.

    Punctuation becomes a space, not nothing: deleting it would turn "top-up"
    into "topup", which no longer equals "top up".
    """
    text = text.lower()
    for symbol, word in CURRENCY_WORDS.items():
        text = text.replace(symbol, f" {word} ")
    return " ".join(_NOT_LETTER_OR_DIGIT.sub(" ", text).split())


def matching_key(text: str) -> str:
    """Return the key under which two messages count as the same. Frozen."""
    return _words_only(text)


def text_analysis(text: str) -> str:
    """Return the text used for word counts and similarity."""
    return _words_only(text)


def text_display(text: str) -> str:
    """Return the text for reading: every run of whitespace becomes one space.

    Line breaks and non-breaking spaces count as whitespace, so each message
    fits on one line in a table or in Tableau.
    """
    return " ".join(text.split())

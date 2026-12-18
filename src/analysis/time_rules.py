"""Three rules for the ways a message talks about time.

The rules were written before any count was calculated. They run on
``text_analysis`` (lowercase, words separated by single spaces). Punctuation is
already gone there, so "how. Long" also counts as "how long".

They count as matches only after the owner's hand-labelled sample shows that at
least 90% of matches are correct.
"""

import re
from collections import Counter
from collections.abc import Iterable

_UNIT = r"(?:minute|min|hour|hr|day|week|month|year)"

# "a", "an" and "one" are left out here: "How much can I top up in a day?" is a
# limit, not a duration.
_QUANTITY = (
    r"(?:\d+ ?|(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|fifteen|twenty|thirty|forty|fifty|sixty|few|several|multiple"
    r"|couple(?: of)?) )"
)
_FILLER = r"(?:(?:more|extra|whole|full|business|working) )?"
_WEEKDAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?"

PATTERNS = {
    # "3 business days", "a few days", "24hrs", "a week ago"
    "stated_duration": re.compile(
        rf"\b(?:{_QUANTITY}{_FILLER}{_UNIT}s?|(?:a|an|one) {_UNIT} ago)\b"
    ),
    # "yesterday", "this morning", "last Friday"
    "time_point": re.compile(
        r"\b(?:yesterday|today|tonight|this (?:morning|afternoon|evening)"
        rf"|last (?:night|week|weekend|month|year)|{_WEEKDAY})\b"
    ),
    "timing_question": re.compile(r"\b(?:how long|how soon|when will)\b"),
}
KINDS = tuple(PATTERNS)


def time_kinds(text: str) -> tuple[str, ...]:
    """Return every kind of time expression in the text, in a fixed order."""
    return tuple(kind for kind, pattern in PATTERNS.items() if pattern.search(text))


def matched_phrases(texts: Iterable[str], kind: str) -> Counter[str]:
    """Count the phrases one rule matched, to see which part of it does the work.

    Digits are written as "N" so that "2 days" and "5 days" are counted together.
    """
    return Counter(
        re.sub(r"\d+", "N", found)
        for text in texts
        for found in PATTERNS[kind].findall(text)
    )

"""Count contractions typed without an apostrophe.

``text_analysis`` keeps "don't" as one word, so "dont" is a different word.
This count shows how much that matters. It changes nothing in the data.
"""

from collections import Counter
from collections.abc import Iterable

# Left out because each is also a real word: its, ill, id, well, were, shed.
WITHOUT_APOSTROPHE = (
    "arent", "cant", "couldnt", "didnt", "doesnt", "dont", "hadnt", "hasnt",
    "havent", "im", "isnt", "ive", "shouldnt", "thats", "theres", "theyre",
    "wasnt", "werent", "whats", "wont", "wouldnt", "youre",
)


def contraction_counts(texts: Iterable[str]) -> dict[str, tuple[int, int]]:
    """Return, per contraction, the word uses without and with an apostrophe."""
    words = Counter(word for text in texts for word in text.split())
    with_apostrophe = Counter()
    for word, uses in words.items():
        if "'" in word:
            with_apostrophe[word.replace("'", "")] += uses
    return {
        plain: (words[plain], with_apostrophe[plain]) for plain in WITHOUT_APOSTROPHE
    }

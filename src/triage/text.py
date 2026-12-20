"""Turn a message into the words the model counts.

The vectorizer calls ``tokens`` both in training and in the app, so a message
is always split the same way. Options are bound with ``functools.partial`` and
plain strings, for example ``partial(tokens, stemmer="porter")``: such a
partial pickles by name, so the saved pipeline holds no NLTK object.
"""

import re

from nltk.corpus import wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Two or more letters, digits or underscores: scikit-learn's default rule. It
# drops punctuation and one-letter words ("i", "a"), and splits "don't" into
# "don" and "t", then drops "t". Keeping the default lets the first experiment
# reproduce the S7 baseline exactly.
TOKEN = re.compile(r"\b\w\w+\b")

# A whole number such as "20", "1,000" or "12.50". The placeholder starts with
# "_" so it can never equal a real word such as "number".
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
NUMBER_WORD = "_num_"

STEMMERS = ("none", "porter", "wordnet")

# NLTK_EXTENSIONS is NLTK's default Porter variant. It is named here, as the
# solver is in train.py, so a later default cannot change it silently.
PORTER_MODE = PorterStemmer.NLTK_EXTENSIONS
PORTER = PorterStemmer(mode=PORTER_MODE)
# The lemmatizer loads its WordNet data on first use, not on import, so the
# app and the tests never need that download unless WordNet is chosen.
WORDNET = WordNetLemmatizer()


def wordnet_available() -> bool:
    """Whether the WordNet data is downloaded, checked the way the lemmatizer
    loads it, so a zipped or unzipped copy both count."""
    try:
        wordnet.ensure_loaded()
    except LookupError:
        return False
    return True


def tokens(
    text: str,
    stemmer: str = "none",
    drop_stop_words: bool = False,
    number_placeholder: bool = False,
) -> list[str]:
    """Lowercase, split into words, then apply the chosen options.

    Stop words are removed before stemming, because the list holds whole words
    ("because"), not stems ("becaus"). WordNet uses its default part of speech,
    noun: a tagger would need a second download.
    """
    if stemmer not in STEMMERS:
        raise ValueError(f"unknown stemmer {stemmer!r}; use one of {STEMMERS}")
    text = text.lower()
    if number_placeholder:
        text = NUMBER.sub(f" {NUMBER_WORD} ", text)
    words = TOKEN.findall(text)
    if drop_stop_words:
        words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    if stemmer == "porter":
        words = [PORTER.stem(word) for word in words]
    elif stemmer == "wordnet":
        words = [WORDNET.lemmatize(word) for word in words]
    return words

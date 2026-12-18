"""The question definitions, on hand-written strings only. No data is read."""

import pytest

from analysis.questions import (
    NEGATION_WORDS_NARROW,
    half_coverage,
    has_money_amount,
    has_negation,
    has_question_mark,
    money_found,
    negation_by_name,
    negation_found,
    sentence_count,
    states_time,
    word_count,
)
from banking_data.text import text_analysis, text_display


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I can't pay", ("can't",)),
        ("I can’t pay", ("can't",)),
        ("I dont know, it did NOT arrive", ("dont", "not")),
        ("No money and never a reply", ("no", "never")),
        ("Notification arrived, nothing else", ("nothing",)),
        ("I know the notes are in the knot", ()),
    ],
)
def test_negation_matches_whole_words(text, expected):
    assert negation_found(text_analysis(text)) == expected


@pytest.mark.parametrize(
    "text, expected",
    [("no card", False), ("i dont have it", False), ("i don't have it", True)],
)
def test_narrow_negation_list(text, expected):
    assert has_negation(text, NEGATION_WORDS_NARROW) is expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello. How are you?", 2),
        ("I paid £1.50.", 1),
        ("Wait... why?!", 2),
        ("My card is late", 1),
        ("Why? ?", 1),
        ("Cards, e.g. virtual ones", 2),
        ("Line one.\nLine two", 2),
    ],
)
def test_sentence_count(text, expected):
    assert sentence_count(text_display(text)) == expected


def test_question_mark_and_word_count():
    assert has_question_mark("why? because")
    assert not has_question_mark("why")
    assert word_count(text_analysis("Why can't I top-up?")) == 5


@pytest.mark.parametrize(
    "intent, expected",
    [
        ("card_not_working", True),
        ("declined_transfer", True),
        ("top_up_failed", True),
        ("unable_to_verify_identity", True),
        ("Refund_not_showing_up", True),
        ("notification", False),
        ("card_arrival", False),
    ],
)
def test_negation_by_name(intent, expected):
    assert negation_by_name(intent) is expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("It has been 2 days", True),
        ("I paid yesterday", True),
        ("How long does it take?", False),
        ("Hello", False),
    ],
)
def test_states_time(text, expected):
    assert states_time(text_analysis(text)) is expected


def test_half_coverage_worked_by_hand():
    # Uses: a 4, b 3, c 2, d 1, ten in all. "a" alone is 4 of 10, "a b" 7 of 10.
    texts = ["a a a a", "b b b", "c c d"]

    assert half_coverage(texts) == (2, 4)
    assert half_coverage(texts, share=0.4) == (1, 4)
    # Without "a": b 3, c 2, d 1, and "b" alone is half of 6.
    assert half_coverage(texts, drop=frozenset({"a"})) == (1, 3)
    assert half_coverage([]) == (0, 0)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I paid £1.50.", ("£1.50",)),
        ("a fee of 2$ and € 3", ("2$", "€ 3")),
        ("charged 1,000 pounds", ("1,000 pounds",)),
        ("it cost 50p or 5 GBP", ("50p", "5 gbp")),
        ("send USD 20", ("usd 20",)),
        ("It cost 12.50", ("12.50",)),
        ("Why a pound fee?", ()),
        ("I waited 2 days, until 5pm", ()),
        ("version 1.2.50 or 3.5 or 1.500", ()),
    ],
)
def test_money_amounts(text, expected):
    assert money_found(text_display(text)) == expected


def test_money_variant_drops_bare_decimals():
    assert not has_money_amount("It cost 12.50", with_decimals=False)
    assert has_money_amount("It cost £12.50", with_decimals=False)

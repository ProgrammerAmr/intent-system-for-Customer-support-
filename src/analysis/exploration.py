"""Test the six questions of 02 and give each one a verdict.

The rules, the groups and the pass rules of checks 3 and 4 come from
``questions.py``, which was committed before any result. This module only
applies them. Three things 02 and ``questions.py`` leave open were approved by
the owner before the first number:

- **Verdict.** See ``verdict``.
- **A finding "disappears" without the Check intents** (03, step 4) if the
  difference changes sign, its interval includes 0, or check 3 goes from pass to
  fail. For Q3, if the statement stops holding in a category.
- **Check 2** does not apply to Q3 and Q4, which only count words. For Q5 it
  needs the owner to confirm that the pairs were read, which did not happen.

Every table has a fixed row order, so a rebuild gives the same bytes.
"""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from analysis import log_odds, questions, similarity
from analysis.effects import Difference, difference, spread
from analysis.labels import LabelError, read_labels, score_rule, score_time
from analysis.samples import (
    MONEY_FILE,
    NEGATION_FILE,
    TIME_FILE,
    rule_sample,
    time_sample,
)
from analysis.time_rules import time_kinds

FAILURE = "Failure or delay"
INFORMATION = "Information & requests"
FEES = "Fees & amounts"
ALL_OTHERS = "All other messages"
ALL = "All messages"

Q3_LIMIT = 0.05
Q4_MIN_OWN_WORDS = 3
Q4_MIN_SHARED = 6
Q5_TOP = 5
Q5_MIN_KEPT = 3
# (setting, threshold) of the main Q5 result, then the variants check 4 judges.
Q5_MAIN = ("words", 0.85)
Q5_VARIANTS = (("words", 0.80), ("words", 0.90))
# Reported, not judged: the pass rule of check 4 names only the thresholds.
Q5_EXTRA = (("words_and_pairs", 0.85),)

PASS, FAIL, NOT_DONE, NOT_APPLICABLE = "pass", "fail", "not done", "does not apply"
APPROVED, REWORDED, DROPPED = "approved", "reworded", "dropped"

DIFFERENCE_COLUMNS = [
    "question",
    "variant",
    "group_1",
    "group_2",
    "k1",
    "n1",
    "k2",
    "n2",
    "share_1",
    "share_2",
    "diff_pp",
    "low_pp",
    "high_pp",
    "p_value",
    "intents_above",
    "intents",
    "intent_min",
    "intent_q25",
    "intent_median",
    "intent_q75",
    "intent_max",
]
CHECK_COLUMNS = [
    "question",
    "check_1",
    "check_2",
    "check_3",
    "check_4",
    "check_5",
    "without_check_intents",
    "verdict",
    "check_3_detail",
    "check_4_detail",
]


def messages_with_categories(
    prepared: pd.DataFrame, categories: pd.DataFrame
) -> pd.DataFrame:
    """Give every message the category and status of its intent."""
    mapping = categories[["intent", "category", "status"]]
    rows = prepared.merge(mapping, on="intent", how="left", validate="many_to_one")
    return rows.sort_values("message_id", ignore_index=True)


def without_check(rows: pd.DataFrame) -> pd.DataFrame:
    """Drop the intents marked Check (03, "How to approve the mapping", step 4)."""
    return rows[rows["status"] != "Check"]


def two_thirds(passing: int, total: int) -> bool:
    """Say whether at least two thirds pass, without rounding errors."""
    return total > 0 and 3 * passing >= 2 * total


# Q1, Q2 and Q6: one share of messages, compared between two groups.


class Comparison(NamedTuple):
    """One difference, and how many intents of the higher group back it."""

    group_1: str
    group_2: str
    counts: tuple[int, int, int, int]
    result: Difference
    intents_above: int
    intents: int
    shares: pd.Series

    @property
    def check_3(self) -> bool:
        return two_thirds(self.intents_above, self.intents)


def compare(rows: pd.DataFrame, flag: pd.Series, higher: str, lower: str) -> Comparison:
    """Compare the flagged share of two groups; ``lower`` may be ``ALL_OTHERS``."""
    in_higher = rows["category"] == higher
    in_lower = ~in_higher if lower == ALL_OTHERS else rows["category"] == lower
    flags = flag.loc[rows.index]
    counts = (
        int(flags[in_higher].sum()),
        int(in_higher.sum()),
        int(flags[in_lower].sum()),
        int(in_lower.sum()),
    )
    result = difference(*counts)
    shares = flags[in_higher].groupby(rows.loc[in_higher, "intent"]).mean()
    above = int((shares > result.share_2).sum())
    return Comparison(higher, lower, counts, result, above, len(shares), shares)


def holds_under_variant(main: Difference, variant: Difference) -> bool:
    """Apply check 4: same sign, still clear of 0, half to double the size."""
    same_sign = main.diff_pp * variant.diff_pp > 0
    # Rounded, so that exactly half or double is not lost to float error.
    size = round(abs(variant.diff_pp), similarity.DECIMALS)
    baseline = round(abs(main.diff_pp), similarity.DECIMALS)
    similar = baseline / 2 <= size <= 2 * baseline
    return same_sign and variant.excludes_zero and similar


def disappears(main: Comparison, reduced: Comparison) -> bool:
    """Say whether a finding depends on the Check intents (03, step 4)."""
    same_sign = main.result.diff_pp * reduced.result.diff_pp > 0
    lost_check_3 = main.check_3 and not reduced.check_3
    return not same_sign or not reduced.result.excludes_zero or lost_check_3


def intent_shares(rows: pd.DataFrame, flags: dict[str, pd.Series]) -> pd.DataFrame:
    """Count, per intent, the messages each flag is true for."""
    table = rows[["category", "intent", "status"]].assign(
        messages=1, **{name: flag.astype(int) for name, flag in flags.items()}
    )
    table = table.groupby(["category", "intent", "status"], as_index=False).sum()
    for name in flags:
        table[f"share_{name}"] = table[name] / table["messages"]
    return table.sort_values(["category", "intent"], ignore_index=True)


def category_shares(rows: pd.DataFrame, flags: dict[str, pd.Series]) -> pd.DataFrame:
    """Count, per category and over all messages, what each flag is true for."""
    groups = [(name, rows[rows["category"] == name]) for name in _categories(rows)]
    records = []
    for name, group in (*groups, (ALL, rows)):
        record = {"category": name, "messages": len(group)}
        for flag_name, flag in flags.items():
            record[flag_name] = int(flag.loc[group.index].sum())
            record[f"share_{flag_name}"] = record[flag_name] / len(group)
        records.append(record)
    return pd.DataFrame(records)


def _categories(rows: pd.DataFrame) -> list[str]:
    return sorted(rows["category"].unique())


def _flag(column: pd.Series, rule: Callable[[str], bool]) -> pd.Series:
    return column.map(rule).astype(bool)


def negation_flags(rows: pd.DataFrame) -> dict[str, pd.Series]:
    text = rows["text_analysis"]
    narrow = questions.NEGATION_WORDS_NARROW
    return {
        "negation": _flag(text, questions.has_negation),
        "negation_narrow": _flag(
            text, lambda value: questions.has_negation(value, narrow)
        ),
    }


def time_flags(rows: pd.DataFrame) -> dict[str, pd.Series]:
    text = rows["text_analysis"]
    return {
        "time": _flag(text, questions.states_time),
        "any_time_kind": _flag(text, lambda value: bool(time_kinds(value))),
    }


def money_flags(rows: pd.DataFrame) -> dict[str, pd.Series]:
    text = rows["text_display"]
    return {
        "money": _flag(text, questions.has_money_amount),
        "money_no_decimals": _flag(
            text, lambda value: questions.has_money_amount(value, with_decimals=False)
        ),
    }


def q1_negation(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Q1: negation per category and per intent, with 02's other style measures."""
    flags = negation_flags(rows)
    style = rows.assign(
        words=rows["text_analysis"].map(questions.word_count),
        several=rows["text_display"].map(questions.sentence_count) >= 2,
        asks=rows["text_display"].map(questions.has_question_mark),
    )
    category = category_shares(rows, flags)
    groups = [
        style if name == ALL else style[style["category"] == name]
        for name in category["category"]
    ]
    category["median_words"] = [group["words"].median() for group in groups]
    category["share_two_sentences"] = [group["several"].mean() for group in groups]
    category["share_question_mark"] = [group["asks"].mean() for group in groups]
    intent = intent_shares(rows, flags)
    intent["negation_in_name"] = intent["intent"].map(questions.negation_by_name)
    return {"category": category, "intent": intent}


def q2_time(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Q2: stated durations and time points per intent and per group."""
    flags = time_flags(rows)
    return {
        "intent": intent_shares(rows, flags),
        "group": category_shares(rows, flags),
    }


def q6_money(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Q6: money amounts per intent."""
    return {"intent": intent_shares(rows, money_flags(rows))}


# Q3. Vocabulary concentration.


def _coverage_scopes(rows: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    scopes = [(ALL, rows["text_analysis"])]
    for name in _categories(rows):
        scopes.append((name, rows.loc[rows["category"] == name, "text_analysis"]))
    return scopes


def coverage_curve(texts: pd.Series) -> pd.DataFrame:
    """Say what share of all word uses the k most used words cover."""
    uses = Counter(word for text in texts for word in text.split())
    ordered = sorted(uses.items(), key=lambda item: (-item[1], item[0]))
    total = sum(uses.values())
    covered = 0
    records = []
    for k, (word, count) in enumerate(ordered, start=1):
        covered += count
        records.append((k, word, count, k / len(ordered), covered / total))
    return pd.DataFrame(
        records, columns=["k", "word", "uses", "share_of_words", "share_of_uses"]
    )


def q3_vocabulary(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Q3: the coverage curve, and how many words cover half of all uses."""
    reduced = without_check(rows)
    versions = (
        ("main", rows, frozenset()),
        ("hidden_words_removed", rows, log_odds.HIDDEN_WORDS),
        ("without_check_intents", reduced, frozenset()),
    )
    records = []
    for variant, data, drop in versions:
        for scope, texts in _coverage_scopes(data):
            k, distinct = questions.half_coverage(texts, drop=drop)
            share = k / distinct
            records.append((variant, scope, k, distinct, share, share < Q3_LIMIT))
    half = pd.DataFrame(
        records,
        columns=["variant", "scope", "k", "distinct_words", "share_of_words", "holds"],
    )
    curve = pd.concat(
        [
            coverage_curve(texts).assign(scope=scope)
            for scope, texts in _coverage_scopes(rows)
        ],
        ignore_index=True,
    )
    return {"half": half, "curve": curve[["scope", *curve.columns[:-1]]]}


# Q4. Distinctive words.


def q4_words(terms: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    """Q4: each intent's shown words under the raw and standardised rankings.

    ``only_here`` says that no other intent shows the word under that ranking.
    """
    intents = sorted(categories["intent"])
    category = dict(zip(categories["intent"], categories["category"]))
    records = []
    for ranking in sorted(log_odds.RANKINGS):
        shown = {name: log_odds.top_words(terms, name, ranking) for name in intents}
        used = Counter(word for words in shown.values() for word in words)
        records.extend(
            (ranking, category[name], name, position, word, used[word] == 1)
            for name in intents
            for position, word in enumerate(shown[name], start=1)
        )
    return pd.DataFrame(
        records,
        columns=["ranking", "category", "intent", "position", "word", "only_here"],
    )


def q4_per_intent(words: pd.DataFrame, compared: list[str]) -> pd.DataFrame:
    """Give each intent its own-word count and what both rankings share."""
    sets = words.groupby(["intent", "ranking"])["word"].agg(set)
    own = words[words["ranking"] == "standardised"].groupby("intent")["only_here"].sum()
    records = [
        (
            name,
            int(own[name]),
            len(sets[name, "raw"] & sets[name, "standardised"]),
            name in compared,
        )
        for name in sorted(own.index)
    ]
    return pd.DataFrame(
        records, columns=["intent", "own_words", "shared_by_rankings", "compared"]
    )


# Q5. Overlapping wording.


def q5_pairs(closest: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Q5: message pairs per intent pair, at each setting and threshold.

    An intent pair has no order: (A, B) and (B, A) are counted together. Ties in
    the rank go to the alphabetically first intent pair.
    """
    records = []
    for setting in sorted(closest):
        pairs = similarity.overlap_pairs(closest[setting])
        for threshold in similarity.THRESHOLDS:
            found = pairs[pairs["score"] >= threshold]
            counts = Counter(
                tuple(sorted(names))
                for names in zip(found["intent_a"], found["intent_b"])
            )
            ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            records.extend(
                (setting, threshold, rank, first, second, count, count / len(found))
                for rank, ((first, second), count) in enumerate(ordered, start=1)
            )
    return pd.DataFrame(
        records,
        columns=[
            "setting",
            "threshold",
            "rank",
            "intent_a",
            "intent_b",
            "pairs",
            "share_of_pairs",
        ],
    )


def top_intent_pairs(table: pd.DataFrame, setting: str, threshold: float) -> set:
    chosen = table[
        (table["setting"] == setting)
        & (table["threshold"] == threshold)
        & (table["rank"] <= Q5_TOP)
    ]
    return set(zip(chosen["intent_a"], chosen["intent_b"]))


# Checks and verdicts.


class Checked(NamedTuple):
    """What checks 3 and 4 and step 4 of 03 found for one question."""

    check_3: bool
    check_4: bool
    lost_without_check: bool | None
    detail_3: str
    detail_4: str


def verdict(check_2: str, check_3: bool, check_4: bool, lost: bool | None) -> str:
    """Turn the checks into a verdict (approved by the owner before any result).

    Checks 1 and 5 pass for every question: the definitions were committed
    first, and each question has its sentence and caveat in the report.
    """
    if check_2 == FAIL or not check_4:
        return DROPPED
    if check_2 == NOT_DONE or not check_3 or lost:
        return REWORDED
    return APPROVED


def _difference_row(question: str, variant: str, found: Comparison) -> tuple:
    return (
        question,
        variant,
        found.group_1,
        found.group_2,
        *found.counts,
        *found.result,
        found.intents_above,
        found.intents,
        *spread(found.shares)[1:],
    )


def _compared_question(
    question: str,
    rows: pd.DataFrame,
    flag_maker: Callable[[pd.DataFrame], dict[str, pd.Series]],
    names: tuple[str, str],
    groups: tuple[str, str],
    extra: tuple[tuple[str, pd.DataFrame], ...] = (),
) -> tuple[list[tuple], Checked]:
    """Judge Q1, Q2 or Q6: main result, variant, and without the Check intents."""
    flags = flag_maker(rows)
    main_flag, variant_flag = (flags[name] for name in names)
    main = compare(rows, main_flag, *groups)
    variant = compare(rows, variant_flag, *groups)
    reduced = compare(without_check(rows), main_flag, *groups)

    found = [("main", main), ("variant", variant), ("without_check_intents", reduced)]
    found.extend((name, compare(data, main_flag, *groups)) for name, data in extra)
    checked = Checked(
        check_3=main.check_3,
        check_4=holds_under_variant(main.result, variant.result),
        lost_without_check=disappears(main, reduced),
        detail_3=(
            f"{main.intents_above} of {main.intents} {groups[0]} intents are above "
            "the other group's share"
        ),
        detail_4=(
            f"difference {main.result.diff_pp:.1f} points, "
            f"{variant.result.diff_pp:.1f} under the variant"
        ),
    )
    return [_difference_row(question, name, item) for name, item in found], checked


def _judge_q3(half: pd.DataFrame) -> Checked:
    """Checks 3 and 4 and step 4 for the "under 5% of the words" statement.

    Check 4 reads "the same statement" in full: over all messages and inside
    each category.
    """
    by_variant = {name: group for name, group in half.groupby("variant")}
    main = by_variant["main"]
    in_category = main[main["scope"] != ALL]
    removed = by_variant["hidden_words_removed"]
    reduced = by_variant["without_check_intents"]
    lost = in_category.set_index("scope")["holds"] & ~reduced.set_index("scope")[
        "holds"
    ].drop(ALL)
    return Checked(
        check_3=bool(in_category["holds"].all()),
        check_4=bool(removed["holds"].all()),
        lost_without_check=bool(lost.any()),
        detail_3=(
            f"holds in {int(in_category['holds'].sum())} of {len(in_category)} "
            "categories"
        ),
        detail_4=(
            f"with hidden words removed it holds in {int(removed['holds'].sum())} "
            f"of {len(removed)} scopes"
        ),
    )


def _judge_q4(per_intent: pd.DataFrame) -> Checked:
    own = int((per_intent["own_words"] >= Q4_MIN_OWN_WORDS).sum())
    stable = per_intent["shared_by_rankings"] >= Q4_MIN_SHARED
    compared = per_intent["compared"]
    return Checked(
        check_3=two_thirds(own, len(per_intent)),
        check_4=two_thirds(int(stable[compared].sum()), int(compared.sum())),
        lost_without_check=None,
        detail_3=(
            f"{own} of {len(per_intent)} intents have at least "
            f"{Q4_MIN_OWN_WORDS} words of their own"
        ),
        detail_4=(
            f"the rankings share {Q4_MIN_SHARED} or more words for "
            f"{int(stable[compared].sum())} of {int(compared.sum())} compared intents "
            f"({int(stable.sum())} of {len(per_intent)} over all intents)"
        ),
    )


def _judge_q5(table: pd.DataFrame) -> Checked:
    at_main = table[
        (table["setting"] == Q5_MAIN[0]) & (table["threshold"] == Q5_MAIN[1])
    ]
    largest = int(at_main["pairs"].max())
    total = int(at_main["pairs"].sum())
    top = top_intent_pairs(table, *Q5_MAIN)
    kept = [len(top & top_intent_pairs(table, *variant)) for variant in Q5_VARIANTS]
    return Checked(
        check_3=3 * largest <= total,
        check_4=all(count >= Q5_MIN_KEPT for count in kept),
        lost_without_check=None,
        detail_3=f"the largest intent pair holds {largest} of {total} message pairs",
        detail_4=(
            f"of the top {Q5_TOP} intent pairs, "
            + " and ".join(
                f"{count} stay at {threshold:.2f}"
                for count, (_, threshold) in zip(kept, Q5_VARIANTS)
            )
        ),
    )


def second_checks(prepared: pd.DataFrame, labels_dir: Path) -> dict[str, str]:
    """Read check 2 from the owner's label files.

    A missing, unfinished or untrusted file means "not done"; the build reports
    an untrusted one itself.
    """
    checks = {"Q3": NOT_APPLICABLE, "Q4": NOT_APPLICABLE, "Q5": NOT_DONE}
    sources = (
        ("Q1", NEGATION_FILE, rule_sample(prepared, "negation"), "found", score_rule),
        ("Q2", TIME_FILE, time_sample(prepared), "kinds", score_time),
        ("Q6", MONEY_FILE, rule_sample(prepared, "money"), "found", score_rule),
    )
    for question, name, sample, shown, score in sources:
        try:
            labelled, progress = read_labels(labels_dir / name, sample, shown)
        except LabelError:
            checks[question] = NOT_DONE
            continue
        if not progress.complete:
            checks[question] = NOT_DONE
        else:
            checks[question] = PASS if score(labelled).accepted else FAIL
    return checks


def _round(table: pd.DataFrame) -> pd.DataFrame:
    """Keep 6 decimals and 3 digits of a p-value, the same on every system."""
    rounded = table.copy()
    if "p_value" in rounded:
        rounded["p_value"] = rounded["p_value"].map(lambda value: f"{value:.3g}")
    floats = rounded.select_dtypes("float").columns
    rounded[floats] = rounded[floats].round(similarity.DECIMALS)
    return rounded


def explore(
    prepared: pd.DataFrame,
    categories: pd.DataFrame,
    closest: dict[str, pd.DataFrame],
    terms: pd.DataFrame,
    labels_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Answer all six questions and return the tables by file name."""
    rows = messages_with_categories(prepared, categories)
    named = rows[~rows["intent"].map(questions.negation_by_name)]
    q1, q2, q6 = q1_negation(rows), q2_time(rows), q6_money(rows)
    q3 = q3_vocabulary(rows)
    words = q4_words(terms, categories)
    per_intent = q4_per_intent(words, log_odds.settings_intents(prepared, categories))
    pairs = q5_pairs(closest)

    differences = []
    checked = {}
    compared = (
        (
            "Q1",
            negation_flags,
            ("negation", "negation_narrow"),
            (FAILURE, INFORMATION),
            (("without_negation_in_name", named),),
        ),
        ("Q2", time_flags, ("time", "any_time_kind"), (FAILURE, INFORMATION), ()),
        ("Q6", money_flags, ("money", "money_no_decimals"), (FEES, ALL_OTHERS), ()),
    )
    for question, maker, names, groups, extra in compared:
        found, checked[question] = _compared_question(
            question, rows, maker, names, groups, extra
        )
        differences.extend(found)
    checked["Q3"] = _judge_q3(q3["half"])
    checked["Q4"] = _judge_q4(per_intent)
    checked["Q5"] = _judge_q5(pairs)

    second = second_checks(prepared, labels_dir)
    records = []
    for question in sorted(checked):
        found = checked[question]
        lost = found.lost_without_check
        records.append(
            (
                question,
                PASS,
                second[question],
                PASS if found.check_3 else FAIL,
                PASS if found.check_4 else FAIL,
                PASS,
                NOT_APPLICABLE if lost is None else "disappears" if lost else "holds",
                verdict(second[question], found.check_3, found.check_4, lost),
                found.detail_3,
                found.detail_4,
            )
        )

    tables = {
        "q1_negation_category.csv": q1["category"],
        "q1_negation_intent.csv": q1["intent"],
        "q2_time_intent.csv": q2["intent"],
        "q2_time_group.csv": q2["group"],
        "q3_half_coverage.csv": q3["half"],
        "q3_coverage_curve.csv": q3["curve"],
        "q4_top_words.csv": words,
        "q4_intents.csv": per_intent,
        "q5_intent_pairs.csv": pairs,
        "q6_money_intent.csv": q6["intent"],
        "q_differences.csv": pd.DataFrame(differences, columns=DIFFERENCE_COLUMNS),
        "q_checks.csv": pd.DataFrame(records, columns=CHECK_COLUMNS),
    }
    return {name: _round(table) for name, table in tables.items()}

"""Text handling, experiment settings, the tie rule and the saved results.

Nothing here runs the full experiments or needs the WordNet download: those
tests are skipped when the data is missing, as it is on CI. Test messages are
never read.
"""

import csv
import json
from dataclasses import asdict, replace
from functools import partial

import joblib
import pytest

from banking_data.prepare import PREPARED_DIR, load_prepared
from triage import experiments
from triage.teams import load_team_map, team_scores
from triage.text import NUMBER_WORD, tokens, wordnet_available
from triage.train import FINAL_SETTINGS, Settings, build_pipeline


needs_wordnet = pytest.mark.skipif(
    not wordnet_available(), reason="WordNet data is not downloaded"
)


@pytest.fixture(scope="module")
def small():
    """Ten training messages per intent: enough for every intent to appear."""
    data = load_prepared(PREPARED_DIR / "train_prepared.csv")
    return data.groupby("intent").head(10)


# Text.


def test_lowercase_and_punctuation():
    assert tokens("Why is my CARD declined?!") == [
        "why",
        "is",
        "my",
        "card",
        "declined",
    ]


def test_one_letter_words_and_apostrophes_follow_scikit_learn():
    # "I" and the "t" of "don't" are dropped, as scikit-learn's default does.
    assert tokens("I don't have a top-up") == ["don", "have", "top", "up"]


def test_porter_stems_a_known_word():
    assert tokens("running cards", stemmer="porter") == ["run", "card"]


def test_stop_words_are_removed_before_stemming():
    # "because" is a stop word; its stem "becaus" is not in the list.
    assert tokens("because running", stemmer="porter", drop_stop_words=True) == ["run"]


def test_number_placeholder():
    assert tokens("sent 1,000.50 in 3 days", number_placeholder=True) == [
        "sent",
        NUMBER_WORD,
        "in",
        NUMBER_WORD,
        "days",
    ]
    assert tokens("sent 1,000 in 3 days") == ["sent", "000", "in", "days"]


def test_unknown_stemmer_is_rejected():
    with pytest.raises(ValueError, match="stemmer"):
        tokens("card", stemmer="snowball")


@needs_wordnet
def test_wordnet_lemmatizes_nouns():
    assert tokens("cards", stemmer="wordnet") == ["card"]


def test_tokenizer_survives_a_joblib_round_trip(tmp_path):
    tokenizer = partial(tokens, stemmer="porter", drop_stop_words=True)
    joblib.dump(tokenizer, tmp_path / "tokenizer.joblib")
    loaded = joblib.load(tmp_path / "tokenizer.joblib")
    assert loaded("The cards were running") == tokenizer("The cards were running")


# Settings.


def every_setting() -> list[Settings]:
    start = Settings()
    options = [o for opts in experiments.questions(start).values() for o in opts]
    options += experiments.alpha_options()
    return list(dict.fromkeys(replace(start, **o.changes) for o in options))


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param(s, marks=needs_wordnet) if s.stemmer == "wordnet" else s
        for s in every_setting()
    ],
    ids=str,
)
def test_every_setting_builds_a_working_pipeline(settings, small):
    pipeline = build_pipeline(settings).fit(small["text_raw"], small["intent"])
    predicted = pipeline.predict(small["text_raw"].head(5))
    assert set(predicted) <= set(small["intent"])


def test_fold_score_uses_summed_team_scores(small):
    """The experiments pick a team the same way the app does."""
    team_of = {intent: row.team for intent, row in load_team_map().items()}
    texts, intents = small["text_raw"].to_numpy(), small["intent"].to_numpy()
    train, valid = slice(None), slice(0, 50)

    result = experiments.score_fold(Settings(), texts, intents, train, valid, team_of)

    pipeline = build_pipeline(Settings()).fit(texts, intents)
    expected = []
    for row in pipeline.predict_proba(texts[valid]):
        teams = team_scores(dict(zip(pipeline.classes_, row)), load_team_map())
        expected.append(max(teams, key=teams.get))
    true_teams = [team_of[intent] for intent in intents[valid]]
    hits = sum(p == t for p, t in zip(expected, true_teams))
    assert result["team_accuracy"] == pytest.approx(hits / 50)
    assert 0 <= result["macro_f1"] <= 1
    assert result["converged"] is True


# Tie rule.


def test_a_gap_of_0_003_is_a_tie_won_by_the_simpler_option():
    assert experiments.choose([0.880, 0.883]) == 0


def test_a_gap_above_0_003_goes_to_the_better_option():
    assert experiments.choose([0.8799, 0.8830]) == 1


def test_the_simplest_option_inside_the_band_wins():
    assert experiments.choose([0.880, 0.883, 0.884]) == 1
    assert experiments.choose([0.880, 0.881, 0.885]) == 2
    assert experiments.choose([0.884, 0.885, 0.882]) == 0


def test_an_option_that_cannot_be_chosen_is_skipped():
    assert experiments.choose([0.85, 0.80, 0.90], [True, True, False]) == 0


# Saved results.


@pytest.fixture(scope="module")
def results():
    with experiments.RESULTS_PATH.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_results_have_the_documented_columns(results):
    assert list(results[0]) == experiments.COLUMNS


def test_choices_follow_the_tie_rule(results):
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in results:
        groups.setdefault((row["step"], row["question"]), []).append(row)

    for rows in groups.values():
        scores = [float(row["macro_f1_mean"]) for row in rows]
        eligible = [not row["note"].startswith("compared only") for row in rows]
        chosen = [row["chosen"] == "True" for row in rows]
        assert chosen.count(True) == 1
        assert chosen.index(True) == experiments.choose(scores, eligible)


def test_final_settings_are_the_saved_choice(results):
    final = [r for r in results if r["step"] == "3" and r["chosen"] == "True"]
    assert len(final) == 1
    assert json.loads(final[0]["settings"]) == asdict(FINAL_SETTINGS)

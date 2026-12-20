"""The thin triage path: team map, training, loading, prediction and the app.

The model is trained here on a small training slice, so no saved model has to
exist. Test messages are never read.
"""

import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path

import joblib
import nltk
import numpy as np
import pytest
import sklearn
import streamlit as st
from streamlit.testing.v1 import AppTest

from banking_data.prepare import PREPARED_DIR, load_prepared
from triage import predictor, train
from triage.teams import load_team_map, team_scores

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"
DATA_PATH = PREPARED_DIR / "train_prepared.csv"
MESSAGE = "Why is my transfer still pending?"


@pytest.fixture(scope="module")
def data():
    return load_prepared(DATA_PATH)


@pytest.fixture(scope="module")
def model_slice(data, tmp_path_factory):
    """Train on the first 20 messages of each intent."""
    rows = data.groupby("intent").head(20)
    folder = tmp_path_factory.mktemp("model")
    metadata = train.train_and_save(rows, folder, DATA_PATH, folds=3)
    return rows, folder, metadata


@pytest.fixture
def model_dir(model_slice, tmp_path, monkeypatch):
    """A private copy of the model, so a test may damage it."""
    folder = tmp_path / "models"
    shutil.copytree(model_slice[1], folder)
    monkeypatch.setattr(predictor, "MODEL_DIR", folder)
    return folder


def edit_metadata(folder, **changes):
    path = folder / train.METADATA_FILE
    metadata = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(metadata | changes), encoding="utf-8")


def forbid_loading(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("joblib.load ran before the checks")

    monkeypatch.setattr(predictor.joblib, "load", fail)


# Team map.


def test_team_map_covers_every_intent(data):
    team_map = load_team_map()
    assert set(team_map) == set(data["intent"])
    assert len(team_map) == 77

    counts = {}
    for row in team_map.values():
        counts[row.team] = counts.get(row.team, 0) + 1
    assert sorted(counts.values(), reverse=True) == [23, 17, 12, 10, 8, 7]
    assert sum(row.security for row in team_map.values()) == 6


def test_team_map_equals_the_contract():
    text = (ROOT / "docs" / "contract" / "01-product-contract.md").read_text(
        encoding="utf-8"
    )
    section = text.split("## Teams and intent mapping")[1].split("### Ambiguous")[0]
    rows = set()
    for team, count, cell in re.findall(
        r"^\| (.+?) \| (\d+) \| (.+) \|$", section, re.MULTILINE
    ):
        intents = re.findall(r"(\*\*)?`([^`]+)`", cell)
        assert len(intents) == int(count), team
        rows.update((intent, team, bool(bold)) for bold, intent in intents)

    assert {
        (intent, row.team, row.security) for intent, row in load_team_map().items()
    } == rows


def test_repeated_intent_is_rejected(tmp_path):
    path = tmp_path / "teams.csv"
    path.write_text(
        "intent,team,security,status\na,Cards,no,Draft\na,Top-ups,no,Draft\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="twice"):
        load_team_map(path)


# Saved pipeline.


def test_reloaded_pipeline_gives_the_same_scores(model_slice):
    rows, folder, _ = model_slice
    fitted = train.build_pipeline().fit(rows["text_raw"], rows["intent"])
    reloaded = joblib.load(folder / train.PIPELINE_FILE)

    np.testing.assert_allclose(
        reloaded.predict_proba(rows["text_raw"]),
        fitted.predict_proba(rows["text_raw"]),
    )


def test_metadata(model_slice):
    rows, folder, metadata = model_slice
    assert metadata["n_messages"] == len(rows)
    assert metadata["n_intents"] == 77
    assert metadata["sklearn_version"] == sklearn.__version__
    assert metadata["data_sha256"] == train.file_sha256(DATA_PATH)
    assert metadata["pipeline_sha256"] == train.file_sha256(
        folder / train.PIPELINE_FILE
    )
    assert 0 < metadata["cv_macro_f1"] < 1
    assert metadata["model_version"] == "s8-final"
    assert metadata["nltk_version"] == nltk.__version__
    assert metadata["settings"] == asdict(train.FINAL_SETTINGS) | {
        "porter_mode": "NLTK_EXTENSIONS"
    }


@pytest.mark.parametrize("name", [train.PIPELINE_FILE, train.METADATA_FILE])
def test_missing_file_is_refused(model_dir, name):
    (model_dir / name).unlink()
    with pytest.raises(predictor.ModelLoadError, match="No saved model"):
        predictor.load_predictor()


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"sklearn_version": "0.0.0"}, "scikit-learn 0.0.0"),
        ({"pipeline_sha256": "0" * 64}, "does not match"),
    ],
)
def test_wrong_record_is_refused_before_loading(
    model_dir, monkeypatch, changes, message
):
    edit_metadata(model_dir, **changes)
    forbid_loading(monkeypatch)
    with pytest.raises(predictor.ModelLoadError, match=message):
        predictor.load_predictor()


def test_changed_model_file_is_refused(model_dir, monkeypatch):
    with (model_dir / train.PIPELINE_FILE).open("ab") as file:
        file.write(b"x")
    forbid_loading(monkeypatch)
    with pytest.raises(predictor.ModelLoadError, match="does not match"):
        predictor.load_predictor()


def test_damaged_metadata_is_refused(model_dir):
    (model_dir / train.METADATA_FILE).write_text("{", encoding="utf-8")
    with pytest.raises(predictor.ModelLoadError, match="damaged"):
        predictor.load_predictor()


# Prediction.


def test_predictor_scores_match_the_pipeline(model_dir):
    loaded = predictor.load_predictor()
    pipeline = joblib.load(model_dir / train.PIPELINE_FILE)
    message = f"  {MESSAGE.upper()}  "

    scores = dict(zip(pipeline.classes_, pipeline.predict_proba([message])[0]))
    result = loaded.predict(message)

    assert len(result.top_3_intents) == 3
    assert result.predicted_intent == result.top_3_intents[0][0]
    assert result.predicted_intent == pipeline.predict([message])[0]
    for intent, score in result.top_3_intents:
        assert score == scores[intent]

    teams = team_scores(scores, load_team_map())
    assert result.team_score == pytest.approx(max(teams.values()))
    assert result.suggested_team == max(teams, key=teams.get)


def test_team_scores_add_up_the_intent_scores(model_dir):
    loaded = predictor.load_predictor()
    row = loaded.pipeline.predict_proba([MESSAGE])[0]
    scores = dict(zip(loaded.pipeline.classes_, row))
    team_map = load_team_map()

    teams = team_scores(scores, team_map)

    for team, total in teams.items():
        assert total == pytest.approx(
            sum(score for i, score in scores.items() if team_map[i].team == team)
        )
    assert sum(teams.values()) == pytest.approx(1)


@pytest.mark.parametrize("message", ["", "   ", "a" * 1001])
def test_bad_input_is_rejected(model_dir, message):
    with pytest.raises(predictor.InvalidMessageError):
        predictor.load_predictor().predict(message)


@pytest.mark.parametrize("message", ["a", "a" * 1000, "  " + "a" * 1000 + "  "])
def test_input_within_the_limits_is_accepted(model_dir, message):
    assert predictor.load_predictor().predict(message).suggested_team


# App.


@pytest.fixture
def clear_app_cache():
    """The cached model would otherwise leak from one app test into the next."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def run_app():
    # The default limit of 3 seconds can be too short on a Windows runner.
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_app_answers_a_message(model_dir, clear_app_cache):
    app = run_app()
    assert not app.exception and not app.error

    app.text_area[0].input(MESSAGE)
    app.button[0].click().run()

    assert not app.exception and not app.error
    assert app.subheader[0].value in {"Urgent review", "Review", "Auto-route eligible"}
    shown = [element.value for element in app.markdown]
    assert any(text.startswith("Suggested team: ") for text in shown)


def test_app_reports_a_missing_model(tmp_path, monkeypatch, clear_app_cache):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)

    app = run_app()

    assert not app.exception
    assert "No saved model" in app.error[0].value
    assert not app.button

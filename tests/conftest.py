"""Fixtures shared by the test files. The models are fitted once per test run.

Test messages are never read here.
"""

import shutil

import pytest
import streamlit as st

from banking_data.prepare import PREPARED_DIR, load_prepared
from triage import policy, predictor, train
from triage.predictor import Predictor
from triage.service import TriageService
from triage.teams import load_team_map

DATA_PATH = PREPARED_DIR / "train_prepared.csv"


@pytest.fixture(scope="session")
def data():
    return load_prepared(DATA_PATH)


@pytest.fixture(scope="session")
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


@pytest.fixture(scope="session")
def service(data):
    """The real model, fitted on all training data, for tests that need real
    statuses."""
    pipeline = train.build_pipeline().fit(data["text_raw"], data["intent"])
    full = Predictor(pipeline, "test", load_team_map())
    return TriageService(full, policy.load_decision_policy())


@pytest.fixture
def clear_app_cache():
    """The cached model would otherwise leak from one app test into the next."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()

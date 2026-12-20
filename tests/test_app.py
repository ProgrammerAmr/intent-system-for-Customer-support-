"""The three screens through Streamlit's AppTest, with the small slice model.

Editing a table cell cannot be driven here; the correction logic is tested in
test_batch.py.
"""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from triage import insights, predictor
from triage.examples import EXAMPLES

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def run_app():
    # The default limit of 3 seconds can be too short on a Windows runner.
    return AppTest.from_file(str(APP), default_timeout=30).run()


def upload(app, content: bytes):
    app.file_uploader[0].upload("messages.csv", content, "text/csv").run()
    assert not app.exception


@pytest.fixture
def app(model_dir, clear_app_cache):
    app = run_app()
    assert not app.exception and not app.error
    return app


def metrics(app) -> int:
    return sum(int(metric.value) for metric in app.metric)


def test_inbox_opens_with_the_sample(app):
    assert app.title[0].value == "Triage Inbox sys"
    assert app.info[0].value.startswith("Sample data")
    assert metrics(app) == 29
    assert len(app.download_button) == 1


def test_filter_changes(app):
    for choice in ["Review", "Ready", "Invalid", "All"]:
        app.segmented_control[0].set_value(choice).run()
        assert not app.exception


def test_upload_replaces_the_sample_and_stays(app):
    upload(app, b"message\nWhy is my transfer still pending?\n\n")
    assert metrics(app) == 2
    assert app.info[0].value.startswith("Your file")

    app.switch_page("screens/try_a_message.py").run()
    app.switch_page("screens/inbox.py").run()
    assert not app.exception
    assert metrics(app) == 2

    next(b for b in app.button if b.label == "Back to sample data").click().run()
    assert metrics(app) == 29


def test_broken_csv_shows_an_error_and_no_table(app):
    upload(app, b"text\nhello\n")
    assert "column found" in app.error[0].value
    assert not app.metric and not app.download_button


def test_try_a_message(app):
    app.switch_page("screens/try_a_message.py").run()
    app.text_area[0].input("Why is my transfer still pending?")
    app.button[0].click().run()

    assert not app.exception and not app.error
    assert app.subheader[0].value in {"Urgent review", "Review", "Auto-route eligible"}
    shown = [element.value for element in app.markdown]
    assert any(text.startswith("Suggested team: ") for text in shown)


def open_try_a_message(app):
    app.switch_page("screens/try_a_message.py").run()


@pytest.mark.parametrize("example", EXAMPLES)
def test_clicking_an_example_fills_the_box_and_gives_a_result(app, example):
    open_try_a_message(app)
    app.pills[0].set_value(example).run()

    assert not app.exception and not app.error
    assert app.text_area[0].value == example
    assert app.subheader[0].value in {"Urgent review", "Review", "Auto-route eligible"}


def test_stolen_card_example_is_urgent_and_an_edit_clears_it(app):
    open_try_a_message(app)
    app.pills[0].set_value(EXAMPLES[1]).run()
    assert app.subheader[0].value == "Urgent review"

    app.text_area[0].input("Something else").run()
    assert not app.subheader


def open_model_insights(app):
    app.switch_page("screens/model_insights.py").run()
    assert not app.exception


def test_model_insights_opens(app):
    open_model_insights(app)
    assert app.title[0].value == "Model Insights"
    assert not app.error
    assert app.header[0].value == "Test results (frozen, run once)"
    subheaders = [element.value for element in app.subheader]
    for name in ("Team confusion", "Calibration", "Failure examples"):
        assert name in subheaders
    assert "Out-of-scope messages (CLINC150)" in subheaders


def test_model_insights_with_a_broken_results_file(app, tmp_path, monkeypatch):
    broken = tmp_path / "threshold_curve.csv"
    broken.write_text("a,b\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(insights, "CURVE_PATH", broken)
    open_model_insights(app)

    assert "wrong columns" in app.error[0].value
    # The other sections, the test results included, are still there.
    assert "Stability" in [element.value for element in app.subheader]
    assert app.header[0].value == "Test results (frozen, run once)"


def test_a_broken_test_results_file_hides_only_its_section(
    app, tmp_path, monkeypatch
):
    broken = tmp_path / "calibration.csv"
    broken.write_text("a,b\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(insights, "TEST_CALIBRATION_PATH", broken)
    open_model_insights(app)

    assert len(app.error) == 1
    assert "wrong columns" in app.error[0].value
    assert "do not rerun it" in app.error[0].value
    subheaders = [element.value for element in app.subheader]
    assert "Calibration" in subheaders  # the title is drawn before the read fails
    assert "Failure examples" in subheaders


def test_screens_never_say_probability():
    for path in (APP.parent / "screens").glob("*.py"):
        assert "probability" not in path.read_text(encoding="utf-8").lower()


def test_refuses_to_run_without_its_settings(model_dir, clear_app_cache):
    st.set_option("client.disableDataExport", False)
    try:
        app = run_app()
    finally:
        st.set_option("client.disableDataExport", True)
    assert "repository root" in app.error[0].value
    assert not app.title


def test_missing_model(tmp_path, monkeypatch, clear_app_cache):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    app = run_app()
    assert not app.exception
    assert "No saved model" in app.error[0].value
    assert not app.button and not app.title

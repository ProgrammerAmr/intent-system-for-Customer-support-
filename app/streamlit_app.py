"""The app: a Triage Inbox, Try a Message and Model Insights.

The model is loaded before any screen is offered, so a missing or stale model
shows one clear error. No message is logged or saved.

Run ``python -m streamlit run app/streamlit_app.py``.
"""

import streamlit as st

from shared import get_service
from triage.policy import PolicyError
from triage.predictor import ModelLoadError

st.set_page_config(page_title="Smart Support Triage", layout="wide")

# .streamlit/config.toml is read only when the app is started from the repository
# root. Without it the table offers its own CSV button, which does not escape
# formulas, so the app does not run.
if not st.get_option("client.disableDataExport"):
    st.error("Start the app from the repository root, so that its settings load.")
    st.stop()

try:
    service = get_service()
except (ModelLoadError, PolicyError) as error:
    st.error(str(error))
    st.stop()

screen = st.navigation(
    [
        st.Page("screens/inbox.py", title="Triage Inbox", default=True),
        st.Page("screens/try_a_message.py", title="Try a Message"),
        st.Page("screens/model_insights.py", title="Model Insights"),
    ]
)
screen.run()
st.caption(f"Model version: {service.predictor.model_version}")

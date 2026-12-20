"""Try a Message: one message in, a status, a reason and a team out.

The message is never logged or saved.

Run ``python -m streamlit run app/streamlit_app.py``.
"""

import streamlit as st

from triage.policy import PolicyError, shown
from triage.predictor import ModelLoadError
from triage.service import TriageService, load_triage_service


@st.cache_resource
def get_service() -> TriageService:
    """Load the model once per process, not on every click."""
    return load_triage_service()


st.title("Try a Message")

try:
    service = get_service()
except (ModelLoadError, PolicyError) as error:
    st.error(str(error))
    st.stop()

message = st.text_area("Customer message")

if st.button("Check message"):
    result = service.triage(message)
    st.subheader(result.status)
    st.write(result.reason)
    if result.suggested_team:
        st.write(
            f"Suggested team: {result.suggested_team} "
            f"(team score {shown(result.team_score, 3)})"
        )
        with st.expander("Technical details"):
            st.text(f"Intent: {result.predicted_intent}")
            st.table(
                [
                    {"Intent": intent, "Score": f"{score:.2f}"}
                    for intent, score in result.top_3_intents
                ]
            )

st.caption(f"Model version: {service.predictor.model_version}")

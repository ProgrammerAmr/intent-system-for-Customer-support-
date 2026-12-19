"""Try a Message: one message in, a suggested team out.

The message is never logged or saved.

Run ``python -m streamlit run app/streamlit_app.py``.
"""

import streamlit as st

from triage.predictor import (
    InvalidMessageError,
    ModelLoadError,
    Predictor,
    load_predictor,
)


@st.cache_resource
def get_predictor() -> Predictor:
    """Load the model once per process, not on every click."""
    return load_predictor()


st.title("Try a Message")

try:
    predictor = get_predictor()
except ModelLoadError as error:
    st.error(str(error))
    st.stop()

message = st.text_area("Customer message")

if st.button("Suggest a team"):
    try:
        result = predictor.predict(message)
    except InvalidMessageError as error:
        st.error(str(error))
    else:
        st.subheader(f"Suggested team: {result.suggested_team}")
        st.write(f"Team score: {result.team_score:.2f}")
        with st.expander("Technical details"):
            st.text(f"Intent: {result.predicted_intent}")
            st.table(
                [
                    {"Intent": intent, "Score": f"{score:.2f}"}
                    for intent, score in result.top_3_intents
                ]
            )

st.caption(f"Model version: {predictor.model_version}")

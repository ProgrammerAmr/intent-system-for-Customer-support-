"""Try a Message: one message in, a status, a reason and a team out."""

import streamlit as st

from shared import get_service
from triage.policy import shown

service = get_service()

st.title("Try a Message")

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

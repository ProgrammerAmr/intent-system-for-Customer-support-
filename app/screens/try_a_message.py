"""Try a Message: one message in, a status, a reason and a team out.

The result belongs to the text it was computed for: it is kept in the session
and shown only while the box still holds that text.
"""

import streamlit as st

from shared import get_service
from triage.examples import EXAMPLES
from triage.policy import shown

service = get_service()
state = st.session_state


def use_example() -> None:
    """Fill the box and check it at once. The pill is cleared, so the same
    example can be picked again."""
    example = state["example"]
    if example:
        state["message"] = state["checked"] = example
        state["example"] = None


st.title("Try a Message")

st.pills("Examples", EXAMPLES, key="example", on_change=use_example)
message = st.text_area("Customer message", key="message")

if st.button("Check message"):
    state["checked"] = message

if state.get("checked") == message:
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

"""Triage Inbox: a batch of messages, most pressing first.

The batch is triaged once and kept in the session, because Streamlit runs this
file again on every click. Corrections are keyed by row number and last until
another file is uploaded.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from shared import get_service, plain
from triage.batch import (
    FILTERS,
    STATUSES,
    CsvError,
    apply_corrections,
    export_csv,
    filter_table,
    read_upload,
    triage_table,
    update_corrections,
)
from triage.policy import shown

SAMPLE_PATH = Path(__file__).resolve().parents[1] / "sample_messages.csv"

service = get_service()
state = st.session_state


def load(content: bytes, name: str | None) -> None:
    """Replace the batch. ``name`` is None for the sample."""
    batch = {"name": name, "number": state.get("batches", 0) + 1}
    try:
        upload = read_upload(content)
    except CsvError as error:
        batch["error"] = str(error)
    else:
        batch["table"] = triage_table(service, upload)
        batch["notices"] = upload.notices
    state["batches"] = batch["number"]
    state["batch"] = batch
    state["corrections"] = {}


def load_sample() -> None:
    load(SAMPLE_PATH.read_bytes(), None)


def uploader_changed() -> None:
    """Runs only when the user picks or removes a file. Reading the uploader on
    every run would lose the batch, because it empties when the user visits
    another screen."""
    file = state["upload"]
    if file is None:
        load_sample()
    else:
        load(file.getvalue(), file.name)


st.title("Triage Inbox")
st.warning("Do not upload real customer data. This is a demo on a public dataset.")
st.file_uploader(
    "CSV file with a message column",
    type="csv",
    key="upload",
    on_change=uploader_changed,
)

if "batch" not in state:
    load_sample()
batch = state["batch"]

if batch["name"] is None:
    st.info("Sample data: hand-written messages. Upload a CSV to replace them.")
else:
    st.info(f"Your file: {plain(batch['name'])}")
    st.button("Back to sample data", on_click=load_sample)

if "error" in batch:
    st.error(plain(batch["error"]))
    st.stop()

for level, notice in batch["notices"]:
    getattr(st, level)(plain(notice))

table = batch["table"]
counts = table["status"].value_counts()
for column, status in zip(st.columns(len(STATUSES)), STATUSES):
    column.metric(status, int(counts.get(status, 0)))

st.subheader("Messages by suggested team")
per_team = table["suggested_team"].value_counts()
if per_team.empty:
    st.write("No message has a suggested team.")
else:
    st.bar_chart(per_team, horizontal=True, x_label="Team", y_label="Messages")

choice = st.segmented_control(
    "Show", list(FILTERS), default="Urgent", required=True, key="filter"
)

# The editor remembers its edits by position, so it gets its own key for each
# batch and filter, and keeps the same input while that key is on screen.
editor_key = f"editor-{batch['number']}-{choice}"
if state.get("view_key") != editor_key or editor_key not in state:
    view = filter_table(apply_corrections(table, state["corrections"]), choice)
    view = view.assign(
        team_score=[
            "" if pd.isna(score) else shown(score, 3) for score in view["team_score"]
        ]
    )
    state["view"] = view.reset_index(drop=True)
    state["view_key"] = editor_key

if state["view"].empty:
    st.write("No messages with this status.")
else:
    columns = [
        "row",
        "message",
        "status",
        "reason",
        "suggested_team",
        "team_score",
        "final_team",
    ]
    teams = list(dict.fromkeys(a.team for a in service.predictor.team_map.values()))
    edited = st.data_editor(
        state["view"][columns],
        key=editor_key,
        hide_index=True,
        disabled=columns[:-1],
        column_config={
            "row": st.column_config.NumberColumn("Row"),
            "message": st.column_config.TextColumn("Message", width="medium"),
            "status": st.column_config.TextColumn("Status"),
            "reason": st.column_config.TextColumn("Reason", width="medium"),
            "suggested_team": st.column_config.TextColumn("Suggested team"),
            "team_score": st.column_config.TextColumn("Team score"),
            "final_team": st.column_config.SelectboxColumn(
                "Final team", options=teams, required=True
            ),
        },
    )
    update_corrections(state["corrections"], table, edited)

st.download_button(
    "Download results (CSV)",
    data=export_csv(apply_corrections(table, state["corrections"])),
    file_name="triage_results.csv",
    mime="text/csv",
)

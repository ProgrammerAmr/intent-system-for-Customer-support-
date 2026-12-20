"""What the screens have in common."""

import re

import streamlit as st

from triage.service import TriageService, load_triage_service

MARKDOWN_SIGNS = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~$:])")


@st.cache_resource
def get_service() -> TriageService:
    """Load the model once per process, not on every click."""
    return load_triage_service()


def plain(text: str) -> str:
    """Show text from a file, such as a column name, as text: Streamlit would
    otherwise read it as Markdown, which can make links and images."""
    return MARKDOWN_SIGNS.sub(r"\\\1", text)

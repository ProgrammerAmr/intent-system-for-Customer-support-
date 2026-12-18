"""The draft mapping of the 77 intents to four analytical categories.

The mapping lives in ``categories.csv``, a copy of the tables in
``docs/contract/03-category-mapping.md``. Only the owner changes a category or
a status. These categories say why someone writes; they are not the support
teams of the triage app.
"""

from pathlib import Path

import pandas as pd

CATEGORIES_PATH = Path(__file__).with_name("categories.csv")
COLUMNS = ["intent", "category", "reason", "status"]
INTENT_COUNT = 77
STATUSES = ("Draft", "Check")

# In the order the rules are applied: a message stops at the first match.
CATEGORY_RULES = {
    "Security": (
        "The message reports possible unauthorised use, or loss of a card or phone"
    ),
    "Fees & amounts": (
        "The main subject is a fee, a rate, or a wrong amount of money"
    ),
    "Failure or delay": (
        "Something the customer expected to work or arrive has not"
    ),
    "Information & requests": (
        "The customer wants to know, set up, change or cancel something"
    ),
}


class CategoryError(Exception):
    """The category file breaks one of its own rules."""


def load_categories(path: Path = CATEGORIES_PATH) -> pd.DataFrame:
    """Read the mapping and refuse a file that would give wrong results."""
    table = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    if list(table.columns) != COLUMNS:
        raise CategoryError(f"expected the columns {COLUMNS}")
    if len(table) != INTENT_COUNT or not table["intent"].is_unique:
        raise CategoryError(f"expected {INTENT_COUNT} intents, each once")
    unknown = set(table["category"]) - set(CATEGORY_RULES)
    if unknown:
        raise CategoryError(f"unknown categories: {sorted(unknown)}")
    unknown = set(table["status"]) - set(STATUSES)
    if unknown:
        raise CategoryError(f"unknown statuses: {sorted(unknown)}")
    return table

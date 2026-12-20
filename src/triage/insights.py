"""Read the saved training results for Model Insights.

Plain functions with no Streamlit, so tests can compare what the screen gets
with what the files hold. No number is typed or rounded here. A missing or
broken file raises ``InsightsError`` with a sentence the screen can show.

The paths are read inside each function, so a test can point one elsewhere.
"""

import json
from pathlib import Path

import pandas as pd

from triage.experiments import RESULTS_PATH
from triage.policy import THRESHOLDS_PATH
from triage.thresholds import CURVE_PATH, STABILITY_PATH

EXPERIMENTS_PATH = RESULTS_PATH

EXPERIMENTS_COMMAND = "python -m triage.experiments"
THRESHOLDS_COMMAND = "python -m triage.thresholds"

CLASSIFIERS = ("logistic regression", "naive bayes", "linear svm", "dummy")

EXPERIMENT_COLUMNS = [
    "step",
    "question",
    "option",
    "macro_f1_mean",
    "macro_f1_std",
    "team_accuracy",
    "chosen",
    "note",
    "settings",
]
CURVE_COLUMNS = [
    "routing_threshold",
    "auto_routed",
    "wrong_team",
    "coverage",
    "wrong_team_rate",
]
STABILITY_COLUMNS = [
    "fold",
    "security_threshold",
    "routing_threshold",
    "messages",
    "coverage",
    "wrong_team_rate",
    "security_caught",
    "urgent_share",
    "security_auto_routed",
]
SUMMARY_KEYS = (
    "messages",
    "coverage",
    "wrong_team_rate",
    "security_caught",
    "urgent_share",
)


class InsightsError(Exception):
    """A results file is missing, unreadable or not the expected shape."""


def _name(path: Path) -> str:
    return f"results/{path.name}"


def _read_csv(path: Path, columns: list[str], command: str, **options) -> pd.DataFrame:
    if not path.is_file():
        raise InsightsError(f"{_name(path)} is missing. Run `{command}`.")
    try:
        table = pd.read_csv(path, encoding="utf-8", **options)
    except (ValueError, OSError) as error:
        raise InsightsError(
            f"{_name(path)} could not be read. Run `{command}`."
        ) from error
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise InsightsError(
            f"{_name(path)} has the wrong columns: missing {', '.join(missing)}. "
            f"Run `{command}`."
        )
    if table.empty:
        raise InsightsError(f"{_name(path)} has no rows. Run `{command}`.")
    return table


def _experiments() -> pd.DataFrame:
    # Text columns stay text, so "True" and step "2" mean what the file says.
    text = {name: str for name in ("step", "question", "option", "chosen", "note")}
    return _read_csv(
        EXPERIMENTS_PATH, EXPERIMENT_COLUMNS, EXPERIMENTS_COMMAND, dtype=text
    )


def _settings(value: str) -> dict:
    try:
        return json.loads(value)
    except (ValueError, TypeError) as error:
        raise InsightsError(
            f"{_name(EXPERIMENTS_PATH)} has a damaged settings cell. "
            f"Run `{EXPERIMENTS_COMMAND}`."
        ) from error


def model_comparison() -> pd.DataFrame:
    """The four classifiers of step 2, then the chosen pipeline of step 3.

    The step 2 rows share one starting point, which is not the final pipeline,
    so the last row is marked ``final``.
    """
    table = _experiments()
    classifiers = table[(table["step"] == "2") & (table["question"] == "classifier")]
    final = table[(table["step"] == "3") & (table["chosen"] == "True")]
    if sorted(classifiers["option"]) != sorted(CLASSIFIERS) or len(final) != 1:
        raise InsightsError(
            f"{_name(EXPERIMENTS_PATH)} does not hold the four classifiers and one "
            f"chosen pipeline. Run `{EXPERIMENTS_COMMAND}`."
        )
    rows = pd.concat([classifiers, final])
    return pd.DataFrame(
        {
            "model": [*classifiers["option"], "chosen pipeline"],
            "final": [False] * len(classifiers) + [True],
            "macro_f1_mean": rows["macro_f1_mean"].to_list(),
            "macro_f1_std": rows["macro_f1_std"].to_list(),
            "team_accuracy": rows["team_accuracy"].to_list(),
            "note": rows["note"].fillna("").to_list(),
            "settings": [_settings(value) for value in rows["settings"]],
        }
    )


def starting_point() -> dict:
    """The settings the classifiers were compared at, for the table heading."""
    table = model_comparison()
    settings = table.loc[table["model"] == "logistic regression", "settings"]
    return settings.iloc[0]


def routing_curve() -> pd.DataFrame:
    """Coverage and wrong-team rate for every routing threshold that routes
    something. With nothing routed there is no wrong-team rate to draw."""
    table = _read_csv(CURVE_PATH, CURVE_COLUMNS, THRESHOLDS_COMMAND)
    return table[table["auto_routed"] > 0].reset_index(drop=True)


def thresholds_summary() -> dict:
    """The chosen thresholds, their targets and what they measured."""
    path = THRESHOLDS_PATH
    if not path.is_file():
        raise InsightsError(f"{_name(path)} is missing. Run `{THRESHOLDS_COMMAND}`.")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return {
            "security_threshold": saved["security_threshold"],
            "routing_threshold": saved["routing_threshold"],
            "security_target": saved["targets"]["security_caught"],
            "wrong_team_target": saved["targets"]["max_wrong_team"],
        } | {key: saved["summary"][key] for key in SUMMARY_KEYS}
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise InsightsError(
            f"{_name(path)} is damaged or incomplete. Run `{THRESHOLDS_COMMAND}`."
        ) from error


def chosen_point(curve: pd.DataFrame, summary: dict) -> pd.Series:
    """The curve row of the chosen routing threshold."""
    rows = curve[curve["routing_threshold"] == summary["routing_threshold"]]
    if rows.empty:
        raise InsightsError(
            f"{_name(CURVE_PATH)} has no row for the chosen routing threshold. "
            f"Run `{THRESHOLDS_COMMAND}`."
        )
    return rows.iloc[0]


def stability() -> pd.DataFrame:
    """Thresholds chosen on four folds, measured on the fifth."""
    return _read_csv(STABILITY_PATH, STABILITY_COLUMNS, THRESHOLDS_COMMAND)

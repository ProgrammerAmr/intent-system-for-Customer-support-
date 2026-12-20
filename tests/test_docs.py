"""Protect the links, pictures and quoted test results of the documents a
reader starts from."""

import json
import math
import re
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    "README.md",
    "analysis/README.md",
    "analysis/report.md",
    "docs/dataset-card.md",
    "docs/model-card.md",
)
FENCED = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
# [text](target) and ![alt](target). The target may not hold spaces.
LINK = re.compile(r"\]\(([^)\s]+)\)")


def exists_with_exact_case(folder: Path, target: str) -> bool:
    """Say whether the path exists, spelled as on disk.

    Windows ignores letter case and GitHub does not, so ``exists()`` alone would
    pass on Windows for a link that is broken on GitHub.
    """
    current = folder
    for part in Path(target).parts:
        if part == "..":
            current = current.parent
            continue
        if not current.is_dir() or part not in {p.name for p in current.iterdir()}:
            return False
        current = current / part
    return True


def relative_targets(path: Path) -> list[str]:
    text = FENCED.sub("", path.read_text(encoding="utf-8"))
    targets = [unquote(found.split("#")[0]) for found in LINK.findall(text)]
    return [t for t in targets if t and not re.match(r"[a-z]+:", t)]


@pytest.mark.parametrize("name", DOCUMENTS)
def test_relative_links_point_to_files(name):
    path = ROOT / name
    targets = relative_targets(path)
    missing = [t for t in targets if not exists_with_exact_case(path.parent, t)]

    assert targets
    assert missing == []


def test_wrong_case_is_reported():
    assert exists_with_exact_case(ROOT, "docs/STATUS.md")
    assert not exists_with_exact_case(ROOT, "docs/status.md")


# --- Frozen test results in the documents (S11) ---------------------------------
# The documents quote results/test/. These rows are built from the files, and
# each must appear in the documents word for word, so no number is typed
# without a check.

TEST_DIR = ROOT / "results" / "test"
RESULT_DOCUMENTS = ("README.md", "docs/model-card.md")
LABELS = {
    "macro_f1": "Intent macro-F1",
    "team_accuracy": "Team accuracy, before any review",
    "coverage": "Auto-route eligible share",
    "wrong_team_rate": "Wrong team among auto-route eligible",
    "security_caught": "Security messages marked Urgent",
    "security_auto_routed": "Security messages marked auto-route eligible",
    "oos_auto_routed": "Out-of-scope (CLINC150) marked auto-route eligible",
}


def shown(measure: str, number: float) -> str:
    """Macro-F1 as a score; small error rates with two decimals."""
    if math.isnan(number):  # no value of ours
        return "none"
    if measure == "macro_f1":
        return f"{number:.3f}"
    if measure in ("wrong_team_rate", "security_auto_routed"):
        return f"{number:.2%}"
    return f"{number:.1%}"


def bound(measure: str, number: float) -> str:
    return f"{number:g}" if measure == "macro_f1" else f"{number * 100:g}%"


def expectation_rows() -> list[str]:
    table = pd.read_csv(TEST_DIR / "expectations.csv")
    rows = []
    for row in table.itertuples():
        side = "at least" if row.direction == ">=" else "at most"
        rows.append(
            f"| {LABELS[row.measure]} | {side} {bound(row.measure, row.bound)} "
            f"| {shown(row.measure, row.training_ours)} "
            f"| **{shown(row.measure, row.test_value)}** "
            f"| {shown(row.measure, row.ci_low)} to {shown(row.measure, row.ci_high)} "
            f"| {'yes' if row.met else 'NOT MET'} |"
        )
    return rows


def other_rows() -> list[str]:
    metrics = json.loads((TEST_DIR / "metrics.json").read_text(encoding="utf-8"))
    test, dummy = metrics["test"], metrics["dummy"]
    other, oos = metrics["sensitivity"], metrics["oos"]
    counts, oos_counts = test["status_counts"], oos["status_counts"]

    def share(found: dict) -> str:
        return (
            f"{found['value']:.1%} ({found['ci_low']:.1%} to {found['ci_high']:.1%})"
        )

    def statuses(found: dict) -> str:
        return (
            f"{found['Urgent review']:,} Urgent review, {found['Review']:,} Review, "
            f"{found['Auto-route eligible']:,} Auto-route eligible, "
            f"{found['Invalid']:,} Invalid"
        )

    baseline = (
        f"accuracy {dummy['accuracy']['value']:.1%}, macro-F1 "
        f"{dummy['macro_f1']:.3f}, team accuracy "
        f"{dummy['team_accuracy']['value']:.1%}"
    )
    kept_in = f"25 overlap rows kept in ({other['training_messages']:,} messages)"
    sensitivity = (
        f"macro-F1 {other['macro_f1']['value']:.3f}, auto-route share "
        f"{other['coverage']['value']:.1%}, wrong team "
        f"{other['wrong_team_rate']['value']:.2%}, security marked Urgent "
        f"{other['security_caught']['value']:.1%}"
    )
    return [
        f"| Intent accuracy | {share(test['accuracy'])} |",
        f"| Marked Urgent review, all messages | {share(test['urgent_share'])} |",
        f"| Status counts, test set | {statuses(counts)} |",
        f"| Status counts, CLINC150 | {statuses(oos_counts)} |",
        f"| Baseline: always `{dummy['predicts']}` | {baseline} |",
        f"| Sensitivity run: {kept_in} | {sensitivity} |",
    ]


@pytest.mark.parametrize("name", RESULT_DOCUMENTS)
def test_expectation_rows_equal_the_results(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    missing = [row for row in expectation_rows() if row not in text]
    assert missing == []


def test_model_card_other_numbers_equal_the_results():
    text = (ROOT / "docs" / "model-card.md").read_text(encoding="utf-8")
    missing = [row for row in other_rows() if row not in text]
    assert missing == []

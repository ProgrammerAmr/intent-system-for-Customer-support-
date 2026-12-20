"""Protect the links and pictures of the documents a reader starts from."""

import re
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    "README.md",
    "analysis/README.md",
    "analysis/report.md",
    "docs/dataset-card.md",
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

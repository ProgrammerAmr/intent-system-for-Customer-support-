"""Keep the two tracks independent: they share ``banking_data`` and nothing else."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

FORBIDDEN = {
    "banking_data": {"analysis", "triage"},
    "analysis": {"triage"},
    "triage": {"analysis"},
    "app": {"analysis"},
}


def imported_packages(path: Path) -> set[str]:
    """Read imports from the syntax tree, so no module has to run."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("package", FORBIDDEN)
def test_package_boundaries(package):
    folder = ROOT / package if package == "app" else SRC / package
    files = list(folder.rglob("*.py"))
    assert files, f"no Python files found for {package}"

    for path in files:
        bad = imported_packages(path) & FORBIDDEN[package]
        assert not bad, f"{path.relative_to(ROOT)} imports {sorted(bad)}"

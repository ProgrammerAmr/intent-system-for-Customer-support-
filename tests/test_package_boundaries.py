"""Keep the two tracks independent: they share ``banking_data`` and nothing else."""

import ast
import re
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


# Counts and automatic overlap detection may read the test split before S11
# (02); the one frozen run reads it in S11. Tests are not scanned: they check
# hashes, counts and leaks.
TEST_SPLIT_READERS = {
    ("banking_data/source.py", "main"),
    ("banking_data/prepare.py", "main"),
    ("banking_data/audit.py", "main"),
    ("triage/evaluate.py", "main"),
}


def raw_loads(path: Path) -> list[tuple[str, str]]:
    """Each ``load_raw`` call or ``test.csv`` string, with its function.

    Any call counts, whatever split it names, because a split can be a variable.
    """
    found = []

    def visit(node, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, ast.Call):
            callee = node.func
            name = callee.attr if isinstance(callee, ast.Attribute) else getattr(callee, "id", "")
            if name == "load_raw":
                found.append(("load_raw", function))
        # "oos_test.csv" is CLINC150, not Banking77's test split.
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.search(r"(?<!\w)test\.csv", node.value)
        ):
            found.append(("test.csv", function))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(ast.parse(path.read_text(encoding="utf-8")), "<module>")
    return found


def test_only_allowed_functions_load_the_raw_test_split():
    files = [*SRC.rglob("*.py"), *(ROOT / "app").rglob("*.py")]
    seen = set()
    for path in files:
        name = path.relative_to(SRC if SRC in path.parents else ROOT).as_posix()
        for what, function in raw_loads(path):
            assert (name, function) in TEST_SPLIT_READERS, (
                f"{name}: {what} in {function}()"
            )
            seen.add((name, function))
    assert seen == TEST_SPLIT_READERS

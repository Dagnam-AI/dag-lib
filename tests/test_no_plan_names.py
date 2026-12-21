"""The library never holds a plan name: plans, limits and prices are read from the platform."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "dagnam"
PLAN_NAMES = frozenset({"free", "plus", "pro", "team"})


def _plan_literals(source: str) -> list[str]:
    return [
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.strip().lower() in PLAN_NAMES
    ]


def test_no_module_names_a_plan() -> None:
    named = {
        str(path.relative_to(PACKAGE)): found
        for path in PACKAGE.rglob("*.py")
        if (found := _plan_literals(path.read_text(encoding="utf-8")))
    }
    assert named == {}


def test_the_scan_sees_a_plan_name_and_ignores_prose() -> None:
    assert _plan_literals('plan = "Pro"\nother = " team "') == ["Pro", " team "]
    assert _plan_literals('text = "free text, plus more"') == []

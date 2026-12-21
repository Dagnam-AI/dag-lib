"""Ratchet: which modules still name an API v1 path.

The list may only shrink. A module that names a v1 path and is not listed fails, and so does a
listed module that no longer names one, so each domain's move to API v2 deletes its own lines.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "dagnam"
V1_PREFIX = "/api/v1"

V1_FILES: frozenset[str] = frozenset(
    {
        "_core/aio/account.py",
        "_core/aio/audit.py",
        "_core/aio/checkpoints.py",
        "_core/aio/codegen.py",
        "_core/aio/datasets.py",
        "_core/aio/deployments.py",
        "_core/aio/foundation.py",
        "_core/aio/hub.py",
        "_core/aio/inference.py",
        "_core/aio/models.py",
        "_core/aio/projects.py",
        "_core/aio/training.py",
        "_core/client/account.py",
        "_core/client/audit.py",
        "_core/client/checkpoints.py",
        "_core/client/codegen.py",
        "_core/client/common.py",
        "_core/client/datasets.py",
        "_core/client/deployments.py",
        "_core/client/foundation.py",
        "_core/client/hub.py",
        "_core/client/inference.py",
        "_core/client/models.py",
        "_core/client/projects.py",
        "_core/client/training.py",
        "audit/claims.py",
        "audit/cleanup_kinds.py",
        "audit/steps.py",
        "resources/account.py",
        "resources/codegen.py",
        "resources/datasets.py",
        "resources/deployments.py",
        "resources/hub.py",
        "resources/projects.py",
    }
)


def _names_a_v1_path(source: str) -> bool:
    return any(
        isinstance(node, ast.Constant) and isinstance(node.value, str) and V1_PREFIX in node.value
        for node in ast.walk(ast.parse(source))
    )


def _modules_naming_a_v1_path() -> frozenset[str]:
    return frozenset(
        str(path.relative_to(PACKAGE))
        for path in PACKAGE.rglob("*.py")
        if _names_a_v1_path(path.read_text(encoding="utf-8"))
    )


def test_only_the_listed_modules_still_name_a_v1_path() -> None:
    found = _modules_naming_a_v1_path()
    assert found - V1_FILES == frozenset(), "a module names a v1 path and is not listed"
    assert V1_FILES - found == frozenset(), "a listed module names no v1 path any more: delete it"


def test_the_scan_sees_a_path_inside_an_f_string_and_ignores_other_text() -> None:
    assert _names_a_v1_path('url = f"/api/v1/datasets/{x}"')
    assert not _names_a_v1_path('url = f"/v2/datasets/{x}"')

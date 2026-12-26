"""Every ``# after`` example of MIGRATING.md runs, and calls the routes it should."""

from __future__ import annotations

from pathlib import Path
import re
from typing import TYPE_CHECKING

import pytest

import dagnam

if TYPE_CHECKING:
    from tests.typing_helpers import RequestsMocker

GUIDE = Path(__file__).resolve().parents[1] / "MIGRATING.md"
EXAMPLES: list[str] = re.findall(
    r"```python\n(# after\n.*?)```", GUIDE.read_text(encoding="utf-8"), re.DOTALL
)
API = "https://api.test"
PAGE = {"items": [{"id": "x"}], "next_cursor": None, "total": 1}
PACKAGE = {"files": [{"name": "train.py", "content": "x = 1\n"}], "ir": {"nodes": []}}
OPERATION = {"id": "op", "kind": "pause", "status": "succeeded"}
ROUTES: list[tuple[str, str, object]] = [
    ("POST", "/v2/auth/register", {"id": "u"}),
    ("GET", "/v2/projects", PAGE),
    ("GET", "/v2/datasets", PAGE),
    ("PATCH", "/v2/projects/project-id", {"id": "project-id"}),
    ("GET", "/v2/projects/project-id/code", PACKAGE),
    ("POST", "/v2/projects/project-id/validate", {"is_valid": True}),
    ("POST", "/v2/training/estimate-resources", {}),
    ("POST", "/v2/training/jobs/job-id/resume", {"id": "job-2"}),
    ("POST", "/v2/deployments/deployment-id/pause", {"operation": OPERATION}),
    ("GET", "/v2/deployments/deployment-id/operations/op", OPERATION),
    ("GET", "/v2/deployments/deployment-id", {"id": "deployment-id"}),
    ("GET", "/v2/hub/models", PAGE),
]


def test_the_guide_has_examples() -> None:
    assert len(EXAMPLES) >= 8


def test_every_after_example_runs_against_api_v2(
    requests_mock: RequestsMocker, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DAGNAM_API_URL", API)
    monkeypatch.setenv("DAGNAM_API_KEY", "sk_test")
    for method, path, body in ROUTES:
        getattr(requests_mock, method.lower())(API + path, json=body)
    requests_mock.get(
        f"{API}/v2/projects/missing",
        status_code=404,
        json={"code": "not_found", "title": "Not found"},
        headers={"Content-Type": "application/problem+json"},
    )

    for example in EXAMPLES:
        code = compile(example, str(GUIDE), "exec")
        exec(code, {"dagnam": dagnam})  # noqa: S102 - this repository's own guide

    called = {(r.method, r.url.split("?")[0]) for r in requests_mock.request_history}
    assert {(method, API + path) for method, path, _ in ROUTES} <= called

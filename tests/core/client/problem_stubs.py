"""Problem-document stand-ins shared by the ``test_common_raise*`` files."""

from __future__ import annotations

import json
from typing import NoReturn

import pytest

from dagnam._core.client import common

URL = "https://api.test/v2/things/t1"
PROBLEM = "application/problem+json"


class Resp:
    """The surface of a response the mappers read."""

    def __init__(self, status: int, body: object, headers: dict[str, str] | None = None) -> None:
        self.status_code = status
        self.url = URL
        self.text = body if isinstance(body, str) else json.dumps(body)
        self.content = self.text.encode()
        self._content = self.content
        self.headers = {"Content-Type": PROBLEM, **(headers or {})}
        self.ok = False


def problem(status: int, code: str, **members: object) -> dict[str, object]:
    return {
        "type": "about:blank",
        "title": "A title",
        "status": status,
        "code": code,
        **members,
    }


def raise_problem(status: int, code: str, **members: object) -> NoReturn:
    resp = Resp(status, problem(status, code, **members))
    common.raise_for_generic(resp)
    raise AssertionError("nothing was raised")


def exc(status: int, code: str, **members: object) -> Exception:
    with pytest.raises(Exception) as caught:
        raise_problem(status, code, **members)
    return caught.value

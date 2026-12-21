"""Response stand-ins shared by the ``test_rejections*`` files."""

from __future__ import annotations

from collections.abc import Callable
import json

from dagnam._core.client import common


class Resp:
    def __init__(
        self,
        status: int,
        *,
        text: str = "",
        content_type: str | None = None,
        url: str | None = None,
    ) -> None:
        self.status_code = status
        if url is not None:
            self.url = url
        self.ok = 200 <= status < 300
        self.text = text
        self.content = text.encode()
        self.headers: dict[str, str] = {}
        self._content = b""
        if content_type is not None:
            self.headers["Content-Type"] = content_type


def resp(status: int, *, text: str = "", content_type: str | None = None) -> Resp:
    return Resp(status, text=text, content_type=content_type)


def json_resp(status: int, payload: object) -> Resp:
    return resp(status, text=json.dumps(payload), content_type="application/json")


EVERY_MAPPER: list[Callable[[Resp], None]] = [
    common.raise_for_generic,
    common.raise_for_hub,
    common.raise_for_project,
    common.raise_for_codegen,
    common.raise_for_upload,
]


def email_body(url: str | None = "https://app.dagnam.ai/verify") -> str:
    detail: dict[str, str] = {"error": "email_not_verified", "message": "Email not verified."}
    if url is not None:
        detail["verification_url"] = url
    return json.dumps({"detail": detail})


def account_body(code: str, message: str = "…") -> str:
    return json.dumps({"detail": {"error": code, "message": message}})

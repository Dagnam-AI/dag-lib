"""Problem-document reading: the sentence, the body cap, the old shapes and what ``_request`` attaches."""

from __future__ import annotations

import json

import httpx
import pytest
import requests
from tests.core.client.problem_stubs import (
    PROBLEM,
    URL,
    Resp as _Resp,
    problem as _problem,
)

from dagnam._core.aio.base import BaseAsyncDagnamClient
from dagnam._core.client import common, common_raise
from dagnam._core.client.base import BaseDagnamClient
from dagnam._core.exceptions import (
    APIError,
    QuotaExceededError,
)

# the sentence, the cap, the old shapes -----------------------------------------


def test_the_message_is_detail_then_title() -> None:
    assert common_raise.problem_message({"detail": "D", "message": "M", "title": "T"}) == "D"
    assert common_raise.problem_message({"message": "M", "title": "T"}) == "M"
    assert common_raise.problem_message({"title": "T"}) == "T"
    assert common_raise.problem_message({"detail": 3}) is None
    resp = _Resp(422, _problem(422, "other_code", title="Unprocessable"))
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(resp)
    assert caught.value.message == "Unprocessable"


def test_a_body_over_the_cap_is_not_parsed() -> None:
    assert common_raise.decode_problem("x" * (common_raise.MAX_PROBLEM_BODY + 1)) is None
    big = json.dumps(_problem(402, "insufficient_credits", pad="x" * common_raise.MAX_PROBLEM_BODY))
    assert common_raise.decode_problem(big) is None
    with pytest.raises(QuotaExceededError) as caught:
        common.raise_for_generic(_Resp(402, big))
    assert type(caught.value) is QuotaExceededError
    assert common_raise.decode_problem('{"code": "x"}') == {"code": "x"}
    assert common_raise.decode_problem("[1]") is None
    assert common_raise.decode_problem("nope") is None


def test_a_v1_shaped_error_body_is_no_longer_understood() -> None:
    old_email = {"detail": {"error": "email_not_verified", "message": "Verify."}}
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(_Resp(403, old_email))
    assert type(caught.value) is APIError
    old_scope = {"error": "insufficient_scope", "message": "Scope."}
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(_Resp(403, old_scope))
    assert type(caught.value) is APIError
    old_state = {"error": "not_paused", "message": "Nope."}
    with pytest.raises(APIError):
        common.raise_for_generic(_Resp(409, old_state))


# what _request attaches --------------------------------------------------------


def test_request_gives_a_mapped_error_the_code_and_the_request_id(requests_mock) -> None:
    body = _problem(422, "validation_failed", detail="name: required")
    requests_mock.post(
        URL,
        status_code=422,
        json=body,
        headers={"Content-Type": PROBLEM, "X-Request-Id": "req_h"},
    )
    client = BaseDagnamClient("https://api.test", "k")
    with pytest.raises(APIError) as caught:
        client._request("POST", "/v2/things/t1", raise_for=common.raise_for_generic)
    assert (caught.value.code, caught.value.request_id) == ("validation_failed", "req_h")
    assert requests_mock.called


def test_request_leaves_what_the_mapper_already_set(requests_mock) -> None:
    requests_mock.get(
        URL,
        status_code=503,
        json=_problem(503, "busy", request_id="r"),
        headers={"Content-Type": PROBLEM},
    )
    client = BaseDagnamClient("https://api.test", "k")
    client._sleep = lambda _s: None
    client._rng = lambda: 1.0
    with pytest.raises(APIError) as caught:
        client._request("GET", "/v2/things/t1", raise_for=common.raise_for_generic)
    assert (caught.value.code, caught.value.request_id) == ("busy", "r")


def test_request_does_not_read_an_older_route_body(requests_mock) -> None:
    requests_mock.get(
        "https://api.test/api/v1/things",
        status_code=422,
        json={"code": "looks_like_a_code"},
    )
    client = BaseDagnamClient("https://api.test", "k")
    with pytest.raises(APIError) as caught:
        client._request("GET", "/api/v1/things", raise_for=common.raise_for_generic)
    assert caught.value.code is None


@pytest.mark.anyio
async def test_async_request_gives_a_mapped_error_the_code_and_the_request_id() -> None:
    import respx

    body = _problem(422, "validation_failed", detail="name: required")
    base = BaseAsyncDagnamClient("https://api.test", "k")
    try:
        with respx.mock(base_url="https://api.test") as router:
            route = router.get("/v2/things/t1").mock(
                return_value=httpx.Response(
                    422, json=body, headers={"Content-Type": PROBLEM, "X-Request-Id": "req_h"}
                )
            )
            with pytest.raises(APIError) as caught:
                await base._request("GET", "/v2/things/t1", raise_for=common.raise_for_generic)
            assert route.called
        assert (caught.value.code, caught.value.request_id) == ("validation_failed", "req_h")
    finally:
        await base._client.aclose()


def test_a_real_requests_response_is_read_the_same(requests_mock) -> None:
    requests_mock.get(
        URL,
        status_code=402,
        json=_problem(402, "limit_exceeded", message="Full.", limit=2),
        headers={"Content-Type": PROBLEM},
    )
    resp = requests.get(URL, timeout=5)
    with pytest.raises(QuotaExceededError) as caught:
        common.raise_for_generic(resp)
    assert caught.value.limit == 2


def test_deeply_nested_json_is_not_a_problem_document() -> None:
    nested = "[" * 30_000 + "]" * 30_000
    assert len(nested) < common_raise.MAX_PROBLEM_BODY
    assert common_raise.decode_problem(nested) is None
    with pytest.raises(APIError) as caught:
        common.raise_for_generic(_Resp(500, nested))
    assert caught.value.status_code == 500


@pytest.mark.parametrize("value", [True, False])
def test_a_flag_is_not_a_whole_number(value: bool) -> None:
    assert common_raise._whole({"limit": value}, "limit") is None
    assert common_raise._whole({"limit": 3}, "limit") == 3

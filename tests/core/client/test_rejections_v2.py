"""API v2: a platform and a library of different versions."""

from __future__ import annotations

import httpx
import pytest
from tests.core.client.rejection_stubs import (
    Resp as _Resp,
)

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.client import DagnamClient, common, rejections
from dagnam._core.client.common_raise import safe_https_url
from dagnam._core.exceptions import (
    APIError,
    DatasetNotFoundError,
)
from dagnam._core.exceptions_platform import (
    ClientTooOldError,
    LicenseAcceptanceRequiredError,
    PlatformTooOldError,
)

# API v2: a platform and a library of different versions ----------------------------

V2 = "https://api.test/v2/datasets/d1"
PROBLEM = "application/problem+json"


def _v2(status: int, *, text: str = "", content_type: str | None = PROBLEM, url: str = V2) -> _Resp:
    return _Resp(status, text=text, content_type=content_type, url=url)


def test_a_404_that_is_not_a_problem_document_means_the_platform_has_no_api_v2() -> None:
    with pytest.raises(PlatformTooOldError) as ei:
        rejections.check_common(_v2(404, text="Not Found", content_type="text/plain"))
    assert ei.value.status_code == 404
    assert "dagnam<0.26" in str(ei.value)


def test_a_problem_404_is_left_for_the_domain_mapper() -> None:
    body = '{"type": "about:blank", "title": "Not Found", "status": 404, "code": "not_found"}'
    source = rejections.check_common(_v2(404, text=body))
    assert source is not None
    assert source["code"] == "not_found"
    with pytest.raises(DatasetNotFoundError):
        common.raise_for_dataset(_v2(404, text=body), "d1")


def test_a_404_with_no_content_type_is_also_too_old() -> None:
    with pytest.raises(PlatformTooOldError):
        rejections.check_common(_v2(404, content_type=None))


def test_the_content_type_parameters_are_ignored() -> None:
    body = '{"code": "not_found"}'
    resp = _v2(404, text=body, content_type="Application/Problem+JSON; charset=utf-8")
    assert rejections.check_common(resp) == {"code": "not_found"}


def test_the_build_report_is_an_api_v2_route() -> None:
    with pytest.raises(PlatformTooOldError):
        rejections.check_common(
            _v2(404, content_type="text/html", url="https://api.test/health/build")
        )


def test_a_404_on_an_older_route_is_not_a_version_statement() -> None:
    old = _Resp(404, url="https://api.test/api/v1/datasets/d1")
    assert rejections.check_common(old) is None
    assert rejections.check_common(_Resp(404)) is None


def test_a_426_client_too_old_names_the_minimum_version() -> None:
    body = '{"code": "client_too_old", "title": "Upgrade Required", "minimum_version": "0.26.1"}'
    with pytest.raises(ClientTooOldError) as ei:
        rejections.check_common(_v2(426, text=body))
    assert ei.value.minimum_version == "0.26.1"
    assert ei.value.status_code == 426
    assert ei.value.code == "client_too_old"
    assert "0.26.1" in str(ei.value)
    assert "pip install -U dagnam" in str(ei.value)


def test_a_426_client_too_old_without_the_minimum_still_says_how_to_upgrade() -> None:
    with pytest.raises(ClientTooOldError) as ei:
        rejections.check_common(_v2(426, text='{"code": "client_too_old", "minimum_version": 3}'))
    assert ei.value.minimum_version is None
    assert "pip install -U dagnam" in str(ei.value)


def test_a_426_without_the_code_is_a_plain_api_error() -> None:
    resp = _v2(426, text='{"code": "something_else"}')
    assert rejections.check_common(resp) == {"code": "something_else"}
    with pytest.raises(APIError) as ei:
        common.raise_for_generic(resp)
    assert type(ei.value) is APIError


def test_a_response_never_attached_to_a_request_is_not_an_api_v2_answer() -> None:
    assert rejections.is_v2_response(httpx.Response(404)) is False
    attached = httpx.Response(404, request=httpx.Request("GET", "https://api.test/v2/x"))
    assert rejections.is_v2_response(attached) is True


@pytest.mark.parametrize(
    "path", ["/v20/x", "/v2beta/x", "/api/v1/v2/x", "/v1/v2", "/health/builds", "/health"]
)
def test_a_path_that_only_starts_like_v2_is_not_api_v2(path: str) -> None:
    resp = _v2(404, text="Not Found", content_type="text/plain", url=f"https://api.test{path}")
    assert rejections.is_v2_response(resp) is False


def test_a_path_prefixed_api_url_is_still_read_as_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rejections, "API_PATH_PREFIXES", {""})
    prefixed = "https://host/api/v2/things/t1"
    assert rejections.is_v2_response(_v2(404, url=prefixed)) is False  # not registered yet
    rejections.register_api_prefix("https://host/api/")
    with pytest.raises(PlatformTooOldError):
        rejections.check_common(_v2(404, text="Not Found", content_type="text/plain", url=prefixed))
    body = '{"code": "client_too_old", "minimum_version": "0.26.1"}'
    with pytest.raises(ClientTooOldError):
        rejections.check_common(_v2(426, text=body, url=prefixed))
    assert rejections.is_v2_response(_v2(200, url="https://host/api/health/build")) is True
    assert rejections.is_v2_response(_v2(200, url="https://host/api/v2")) is True
    assert rejections.is_v2_response(_v2(200, url="https://host/api/v20/x")) is False
    assert rejections.is_v2_response(_v2(200, url="https://host/v2/x")) is True  # no prefix still


def test_a_client_registers_the_prefix_of_its_api_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rejections, "API_PATH_PREFIXES", {""})
    DagnamClient("https://host/gateway", "k")
    AsyncDagnamClient("https://host/other/", "k")
    assert {"", "/gateway", "/other"} == rejections.API_PATH_PREFIXES


def test_the_body_cap_counts_one_character_past_it() -> None:
    cap = rejections.MAX_PROBLEM_BODY
    body = '{"code": "x"}'
    at_cap = body + " " * (cap - len(body))
    assert rejections._problem_source(_v2(400, text=at_cap)) == {"code": "x"}
    assert rejections._problem_source(_v2(400, text=at_cap + " ")) is None


def test_a_license_refusal_names_what_to_accept() -> None:
    body = (
        '{"code": "licence_acceptance_required", "detail": "Accept it", "model_id": "m",'
        ' "licence": "gemma", "terms_url": "https://example.test/terms", "terms_sha256": ""}'
    )
    with pytest.raises(LicenseAcceptanceRequiredError) as ei:
        rejections.check_common(_v2(403, text=body))
    assert (ei.value.model_id, ei.value.license, ei.value.terms_sha256) == ("m", "gemma", "")
    assert ei.value.terms_url == "https://example.test/terms"


def test_a_license_link_that_is_not_https_is_dropped() -> None:
    body = '{"code": "licence_acceptance_required", "terms_url": "javascript:alert(1)"}'
    with pytest.raises(LicenseAcceptanceRequiredError) as ei:
        rejections.check_common(_v2(403, text=body))
    assert ei.value.terms_url is None


@pytest.mark.parametrize(
    "url", ["https://x.test/a\n\nTry:", "https://x.test/a b", "https://good.test@evil.test/"]
)
def test_a_link_that_could_mislead_is_dropped(url: str) -> None:
    assert safe_https_url({"u": url}, "u") is None


def test_the_license_message_names_the_license_and_its_link() -> None:
    body = (
        '{"code": "licence_acceptance_required", "detail": "Accept it",'
        ' "licence": "gemma", "terms_url": "https://example.test/terms"}'
    )
    with pytest.raises(LicenseAcceptanceRequiredError) as ei:
        rejections.check_common(_v2(403, text=body))
    assert "License: gemma. Terms: https://example.test/terms" in str(ei.value)


def test_a_recorded_license_refusal_names_the_version_and_base() -> None:
    body = (
        '{"code": "licence_acceptance_required", "model_id": null, "version_id": "v",'
        ' "base_model_id": "b", "inherited": true, "licence": "gemma"}'
    )
    with pytest.raises(LicenseAcceptanceRequiredError) as ei:
        rejections.check_common(_v2(403, text=body))
    owed = ei.value
    assert owed.inherited is True
    assert (owed.model_id, owed.version_id, owed.catalog_entry_id, owed.base_model_id) == (
        None,
        "v",
        None,
        "b",
    )

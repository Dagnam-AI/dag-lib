"""Refusals and malformed answers of the asynchronous client that no route test reaches."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest
import respx

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.client.dataset_upload import FileSource
from dagnam._core.exceptions import (
    APIError,
    DownloadTooLargeError,
    HubError,
    ResponseError,
)

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch

pytestmark = pytest.mark.anyio

API = "https://api.test"
DATASET = "/v2/datasets/d/download"
FILES = "/v2/hub/models/m/files"
STORE = "https://store.test/o"
PROBLEM = {"Content-Type": "application/problem+json"}


async def test_audit_sources_that_are_not_a_list_are_refused(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    mock.get("/v2/audits/sources").mock(return_value=httpx.Response(200, json={}))
    with pytest.raises(ResponseError, match="not a list"):
        await client.list_audit_sources()


async def test_a_transport_failure_of_a_keyless_client_keeps_its_text(
    mock: respx.MockRouter,
) -> None:
    mock.get("/v2/plans").mock(side_effect=httpx.ConnectError("unreachable"))
    async with AsyncDagnamClient(API, "") as keyless:
        with pytest.raises(APIError, match="unreachable"):
            await keyless._request("GET", "/v2/plans", retry=False)


async def test_a_dataset_upload_reservation_without_an_id_is_refused(
    client: AsyncDagnamClient, mock: respx.MockRouter, tmp_path: Path
) -> None:
    data = tmp_path / "d.csv"
    data.write_text("a\n1\n", encoding="utf-8")
    mock.post("/v2/datasets/uploads").mock(return_value=httpx.Response(201, json={}))
    with pytest.raises(ResponseError, match="upload id"):
        await client.upload_dataset(data, "n", "tabular", "csv")


async def test_update_dataset_can_clear_the_description(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    route = mock.patch("/v2/datasets/d").mock(return_value=httpx.Response(200, json={"id": "d"}))
    await client.update_dataset("d", clear_description=True)
    assert route.calls[0].request.content == b'{"description":null}'


@pytest.mark.parametrize("declared", [True, False])
async def test_a_download_over_the_limit_leaves_no_partial(
    client: AsyncDagnamClient,
    mock: respx.MockRouter,
    tmp_path: Path,
    monkeypatch: PytestMonkeyPatch,
    declared: bool,
) -> None:
    monkeypatch.setattr("dagnam._core.aio.datasets.resolve_max_download_bytes", lambda: 2)

    async def body():
        yield b"abc"

    answer = (
        httpx.Response(200, content=b"abc") if declared else httpx.Response(200, content=body())
    )
    mock.get(DATASET).mock(return_value=answer)
    with pytest.raises(DownloadTooLargeError):
        await client.download_dataset("d", tmp_path, filename="x.csv")
    assert not os.listdir(tmp_path)


async def test_an_unsafe_download_url_is_never_fetched(
    client: AsyncDagnamClient, tmp_path: Path
) -> None:
    with pytest.raises(APIError, match="Unsafe"):
        await client.download_dataset("d", tmp_path, download_url="http://store.test/o")


async def test_a_download_url_is_fetched_without_asking_the_api(
    client: AsyncDagnamClient, mock: respx.MockRouter, tmp_path: Path
) -> None:
    mock.get(STORE).mock(return_value=httpx.Response(200, content=b"a"))
    path = await client.download_dataset("d", tmp_path, filename="x.csv", download_url=STORE)
    assert path.read_bytes() == b"a"


@pytest.mark.parametrize(("status", "said"), [(204, "refused"), (206, "partial")])
async def test_a_download_answer_that_is_not_the_file_is_refused(
    client: AsyncDagnamClient, mock: respx.MockRouter, tmp_path: Path, status: int, said: str
) -> None:
    mock.get(DATASET).mock(return_value=httpx.Response(status))
    with pytest.raises(APIError, match=said):
        await client.download_dataset("d", tmp_path)


async def test_a_new_deployment_keeps_the_key_it_was_given(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    created = {"id": "dep", "api_key": "dk"}
    mock.post("/v2/deployments/from-model-version").mock(
        return_value=httpx.Response(201, json=created)
    )
    assert await client.deploy_model_version("v", name="n", project_id="p") == created


async def test_hub_create_and_lists_send_what_they_are_given(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    mock.post("/v2/hub/models").mock(return_value=httpx.Response(201, json={"id": "m"}))
    derived = mock.get("/v2/hub/models/m/derivatives").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    reviews = mock.get("/v2/hub/models/m/reviews").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    assert await client.create_hub_model({"name": "n"}) == {"id": "m"}
    await client.list_hub_model_derivatives("m", stage=["merged"])
    await client.list_hub_model_reviews("m", sort_by="newest")
    assert derived.calls[0].request.url.params["stage"] == "merged"
    assert reviews.calls[0].request.url.params["sort_by"] == "newest"


async def test_a_license_refused_for_another_reason_keeps_its_words(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    problem = {"code": "validation_failed", "detail": "something else"}
    mock.post("/v2/hub/models/m/licence-acceptance").mock(
        return_value=httpx.Response(422, json=problem)
    )
    with pytest.raises(HubError, match="something else"):
        await client.accept_hub_license("m", "gemma")


@pytest.mark.parametrize(
    ("content", "stored", "error"),
    [
        (httpx.Response(200), httpx.Response(200), ResponseError),
        (httpx.Response(302, headers={"Location": STORE}), httpx.Response(403), APIError),
    ],
)
async def test_a_hub_file_that_cannot_be_served_is_an_error(
    client: AsyncDagnamClient,
    mock: respx.MockRouter,
    tmp_path: Path,
    content: httpx.Response,
    stored: httpx.Response,
    error: type[Exception],
) -> None:
    rows = {"items": [{"id": "f", "file_name": "w.onnx"}]}
    mock.get(FILES).mock(return_value=httpx.Response(200, json=rows))
    mock.get(f"{FILES}/f/content").mock(return_value=content)
    mock.get(STORE).mock(return_value=stored)
    with pytest.raises(error):
        await client.download_hub_model_files("m", tmp_path)


async def test_a_project_answer_that_is_not_json_is_returned_as_text(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    mock.get("/v2/projects").mock(return_value=httpx.Response(200, text="<html>"))
    assert await client._project_req("GET", "/v2/projects") == "<html>"


async def test_restore_says_whether_to_revoke_share_links(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    route = mock.post("/v2/projects/p/restore").mock(
        return_value=httpx.Response(200, json={"id": "p"})
    )
    await client.restore_project("p", revoke_share_links=True)
    assert route.calls[0].request.content == b'{"revoke_share_links":true}'


async def test_a_bulk_delete_that_fails_keeps_its_error(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    mock.post("/v2/projects/bulk-delete").mock(
        return_value=httpx.Response(403, headers=PROBLEM, json={"code": "insufficient_scope"})
    )
    with pytest.raises(APIError):
        await client.bulk_delete_projects(["p"])


async def test_a_thumbnail_served_without_a_redirect_is_saved(
    client: AsyncDagnamClient, mock: respx.MockRouter, tmp_path: Path
) -> None:
    mock.get("/v2/projects/p/thumbnail").mock(return_value=httpx.Response(200, content=b"png"))
    saved = await client.download_project_thumbnail("p", tmp_path)
    assert saved.read_bytes() == b"png"


async def test_a_run_token_answer_without_a_token_is_refused(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    mock.post("/v2/training/jobs/j/run-token").mock(return_value=httpx.Response(200, json={}))
    with pytest.raises(ResponseError, match="run token"):
        await client.mint_run_token("j")


async def test_accepting_stale_hub_terms_says_they_changed(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    problem = {"code": "validation_failed", "detail": "accept"}
    mock.post("/v2/hub/models/m/licence-acceptance").mock(
        return_value=httpx.Response(422, json=problem)
    )
    with pytest.raises(HubError, match="terms changed"):
        await client.accept_hub_license("m", "custom", "old")


async def test_nothing_optional_is_sent_when_nothing_is_given(
    client: AsyncDagnamClient, mock: respx.MockRouter
) -> None:
    derived = mock.get("/v2/hub/models/m/derivatives").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    restored = mock.post("/v2/projects/p/restore").mock(
        return_value=httpx.Response(200, json={"id": "p"})
    )
    await client.list_hub_model_derivatives("m")
    await client.restore_project("p")
    assert "stage" not in derived.calls[0].request.url.params
    assert restored.calls[0].request.content == b""


async def test_a_checkpoint_completion_without_an_id_reports_none(
    client: AsyncDagnamClient, mock: respx.MockRouter, tmp_path: Path
) -> None:
    weights = tmp_path / "c.pth"
    weights.write_bytes(b"w")
    route = "/v2/training/jobs/j/run/checkpoints"
    ticket = {"upload": {"id": "u"}, "put": {"url": STORE, "method": "PUT", "headers": {}}}
    mock.post(route).mock(return_value=httpx.Response(201, json=ticket))
    mock.put(STORE).mock(return_value=httpx.Response(200))
    mock.post(f"{route}/u/complete").mock(return_value=httpx.Response(200, json={}))
    client.bind_run_token("j", "run-token")
    saved = await client.push_checkpoint("j", FileSource(weights), epoch=1, step=1, name="c")
    assert saved["checkpoint_id"] is None

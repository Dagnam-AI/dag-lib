"""Wire-level coverage for dataset preview / update / delete / roles (async client).

Async mirror of ``tests/core/client/test_dataset_manage.py``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import DatasetNotFoundError
from dagnam._core.exceptions_platform import RolesChangedError

if TYPE_CHECKING:
    from tests.typing_helpers import RespxMockRouter

PREVIEW = "/v2/datasets/ds-1/preview"
DATASET = "/v2/datasets/ds-1"
ROLES = "/v2/datasets/ds-1/roles"

pytestmark = pytest.mark.anyio


# --------------------------------------------------------------------- preview


async def test_preview_dataset_returns_object_and_sends_rows(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    payload = {"samples": [{"a": 1}], "statistics": {"count": 1}}
    route = mock.get(PREVIEW).mock(return_value=httpx.Response(200, json=payload))
    result = await client.preview_dataset("ds-1", rows=5)
    assert result == payload
    assert route.calls[0].request.url.params["rows"] == "5"


async def test_preview_dataset_404_raises(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get(PREVIEW).mock(
        return_value=httpx.Response(
            404, headers={"Content-Type": "application/problem+json"}, json={"detail": "nope"}
        )
    )
    with pytest.raises(DatasetNotFoundError):
        await client.preview_dataset("ds-1")


# ---------------------------------------------------------------------- update


async def test_update_dataset_sends_only_provided_fields(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.patch(DATASET).mock(return_value=httpx.Response(200, json={"id": "ds-1"}))
    await client.update_dataset("ds-1", name="new", visibility="public")
    assert json.loads(route.calls[0].request.content) == {"name": "new", "visibility": "public"}


async def test_update_dataset_requires_a_field(client: AsyncDagnamClient) -> None:
    with pytest.raises(ValueError, match="at least one of"):
        await client.update_dataset("ds-1")


async def test_update_dataset_description_only(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.patch(DATASET).mock(return_value=httpx.Response(200, json={"id": "ds-1"}))
    await client.update_dataset("ds-1", description="desc")
    assert json.loads(route.calls[0].request.content) == {"description": "desc"}


# ---------------------------------------------------------------------- delete


async def test_delete_dataset_returns_none(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.delete(DATASET).mock(return_value=httpx.Response(204))
    assert await client.delete_dataset("ds-1") is None


# ----------------------------------------------------------------------- roles


async def test_update_dataset_roles_sends_json(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get(DATASET).mock(return_value=httpx.Response(200, json={"roles_version": 3}))
    route = mock.patch(ROLES).mock(
        return_value=httpx.Response(200, json={"column_roles": {"a": "target"}})
    )
    await client.update_dataset_roles("ds-1", {"a": "target"}, task_type_hint="classification")
    assert route.calls[0].request.read() == (
        b'{"column_roles":{"a":"target"},"task_type_hint":"classification","roles_version":3}'
    )


async def test_update_dataset_roles_default_hint_is_null(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get(DATASET).mock(return_value=httpx.Response(200, json={"roles_version": 3}))
    route = mock.patch(ROLES).mock(
        return_value=httpx.Response(200, json={"column_roles": {"a": "target"}})
    )
    await client.update_dataset_roles("ds-1", {"a": "target"})
    assert b'"task_type_hint":null' in route.calls[0].request.read()


async def test_roles_save_sends_the_version_it_read_or_was_given(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    read = mock.get(DATASET).mock(return_value=httpx.Response(200, json={"roles_version": 4}))
    save = mock.patch(ROLES).mock(return_value=httpx.Response(200, json={}))
    await client.update_dataset_roles("ds-1", {"a": "target"})
    await client.update_dataset_roles("ds-1", {"a": "target"}, roles_version=0)
    assert (read.call_count, save.call_count) == (1, 2)
    assert [json.loads(c.request.content)["roles_version"] for c in save.calls] == [4, 0]


async def test_roles_save_sends_no_version_when_the_read_names_none(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get(DATASET).mock(return_value=httpx.Response(200, json={"id": "ds-1"}))
    save = mock.patch(ROLES).mock(return_value=httpx.Response(200, json={}))
    await client.update_dataset_roles("ds-1", {"a": "target"})
    assert "roles_version" not in json.loads(save.calls[0].request.content)


async def test_a_stale_roles_save_raises_with_the_current_roles(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    current = {"column_roles": {"a": "feature"}, "roles_version": 6}
    mock.get(DATASET).mock(return_value=httpx.Response(200, json={"roles_version": 5}))
    save = mock.patch(ROLES).mock(
        return_value=httpx.Response(
            409,
            headers={"Content-Type": "application/problem+json"},
            json={"code": "roles_changed", "detail": "Saved since.", "current": current},
        )
    )
    with pytest.raises(RolesChangedError) as raised:
        await client.update_dataset_roles("ds-1", {"a": "target"})
    assert raised.value.current == current
    assert save.call_count == 1

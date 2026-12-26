from collections.abc import AsyncIterator
import hashlib
import json
from pathlib import Path
from typing import override

import httpx
import pytest
from respx import MockRouter as RespxMockRouter

from dagnam._core.aio import AsyncDagnamClient
from dagnam._core.exceptions import APIError, ChecksumError, ResponseError, UploadError

pytestmark = pytest.mark.anyio
ROOT = "https://api.test/v2/hub/models"
URL = "https://store.test/object"


async def test_list_hub_models(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "?search=abc").mock(return_value=httpx.Response(200, json={"id": "m"}))
    assert await client.list_hub_models(search="abc") == {"id": "m"}
    assert route.called


async def test_get_hub_model(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/m").mock(return_value=httpx.Response(200, json={"id": "m"}))
    assert await client.get_hub_model("m") == {"id": "m"}
    assert route.called


async def test_create_hub_model(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post(ROOT + "").mock(return_value=httpx.Response(200, json={"id": "m"}))
    assert await client.create_hub_model({"name": "n", "version": "1.2.3"}) == {"id": "m"}
    assert route.called
    assert json.loads(route.calls[-1].request.content) == {"name": "n", "version": "1.2.3"}


async def test_delete_hub_model(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.delete(ROOT + "/m").mock(return_value=httpx.Response(204, headers={}))
    assert await client.delete_hub_model("m") is None
    assert route.called


async def test_finalize_hub_model(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post(ROOT + "/m/finalize").mock(return_value=httpx.Response(200, json={"id": "m"}))
    assert await client.finalize_hub_model("m") == {"id": "m"}
    assert route.called


async def test_list_hub_model_files(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/m/files?version_id=v").mock(
        return_value=httpx.Response(200, json={"id": "m"})
    )
    assert await client.list_hub_model_files("m", "v") == {"id": "m"}
    assert route.called


async def test_delete_hub_model_file(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.delete(ROOT + "/m/files/f").mock(return_value=httpx.Response(204, headers={}))
    assert await client.delete_hub_model_file("m", "f") is None
    assert route.called


async def test_list_hub_model_versions(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/m/versions").mock(return_value=httpx.Response(200, json={"id": "m"}))
    assert await client.list_hub_model_versions("m") == {"id": "m"}
    assert route.called


async def test_create_hub_model_version(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post(ROOT + "/m/versions").mock(return_value=httpx.Response(200, json={"id": "m"}))
    assert await client.create_hub_model_version("m", {"version": "1.0.0"}) == {"id": "m"}
    assert route.called
    assert json.loads(route.calls[-1].request.content) == {"version": "1.0.0"}


async def test_finalize_hub_model_version(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post(ROOT + "/m/versions/v/finalize").mock(
        return_value=httpx.Response(200, json={"id": "m"})
    )
    assert await client.finalize_hub_model_version("m", "v") == {"id": "m"}
    assert route.called


async def test_delete_hub_model_version(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.delete(ROOT + "/m/versions/v").mock(return_value=httpx.Response(204, headers={}))
    assert await client.delete_hub_model_version("m", "v") is None
    assert route.called


async def test_link_hub_model_design(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.put(ROOT + "/m/versions/v/architecture").mock(
        return_value=httpx.Response(200, json={"id": "m"})
    )
    assert await client.link_hub_model_design("m", "v", {"project_id": "p"}) == {"id": "m"}
    assert route.called
    assert json.loads(route.calls[-1].request.content) == {"project_id": "p"}


async def test_get_hub_model_architecture(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/m/versions/v/architecture").mock(
        return_value=httpx.Response(200, json={"id": "m"})
    )
    assert await client.get_hub_model_architecture("m", "v") == {"id": "m"}
    assert route.called


async def test_list_hub_model_derivatives(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/m/derivatives?stage=adapter&limit=20&cursor=c").mock(
        return_value=httpx.Response(200, json={"id": "m"})
    )
    assert await client.list_hub_model_derivatives("m", stage=["adapter"], cursor="c") == {
        "id": "m"
    }
    assert route.called


async def test_star_hub_model(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post(ROOT + "/m/star").mock(return_value=httpx.Response(204, headers={}))
    assert await client.star_hub_model("m") is None
    assert route.called


async def test_unstar_hub_model(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.delete(ROOT + "/m/star").mock(return_value=httpx.Response(204, headers={}))
    assert await client.unstar_hub_model("m") is None
    assert route.called


async def test_list_hub_model_reviews(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/m/reviews?limit=20").mock(
        return_value=httpx.Response(200, json={"id": "m"})
    )
    assert await client.list_hub_model_reviews("m") == {"id": "m"}
    assert route.called


async def test_add_hub_model_review(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.post(ROOT + "/m/reviews").mock(return_value=httpx.Response(200, json={"id": "m"}))
    assert await client.add_hub_model_review("m", {"rating": 4}) == {"id": "m"}
    assert route.called
    assert json.loads(route.calls[-1].request.content) == {"rating": 4}


async def test_list_hub_categories(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/categories").mock(return_value=httpx.Response(200, json={"id": "m"}))
    assert await client.list_hub_categories() == {"id": "m"}
    assert route.called


async def test_get_hub_featured(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/featured").mock(return_value=httpx.Response(200, json={"id": "m"}))
    assert await client.get_hub_featured() == {"id": "m"}
    assert route.called


async def test_get_hub_trending(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/trending?days=7").mock(
        return_value=httpx.Response(200, json={"id": "m"})
    )
    assert await client.get_hub_trending() == {"id": "m"}
    assert route.called


async def test_list_hub_starred(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    route = mock.get(ROOT + "/starred?sort_by=date_starred&limit=20").mock(
        return_value=httpx.Response(200, json={"id": "m"})
    )
    assert await client.list_hub_starred() == {"id": "m"}
    assert route.called


@pytest.mark.parametrize("suffix", ["pt", "pth", "bin", "pkl", "ckpt", "h5", "json"])
async def test_a_pickle_or_h5_file_is_refused_before_any_request_with_the_conversion_hint(
    client: AsyncDagnamClient, mock: RespxMockRouter, suffix: str
) -> None:
    with pytest.raises(ValueError, match="convert-to-safetensors"):
        await client.upload_model_file("m", "x." + suffix)


@pytest.mark.parametrize("name", ["x.onnx", "x.safetensors"])
async def test_upload_file_is_three_calls(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path, name: str
) -> None:
    path = tmp_path / name
    path.write_bytes(b"abc")
    root = ROOT + "/m/files/uploads"
    reserve = mock.post(root + "?version_id=v").mock(
        return_value=httpx.Response(
            201, json={"upload": {"id": "u"}, "put": {"method": "PUT", "url": URL, "headers": {}}}
        )
    )
    put = mock.put(URL).mock(return_value=httpx.Response(200, headers={}))
    finish = mock.post(root + "/u/complete").mock(
        return_value=httpx.Response(200, json={"id": "f"})
    )
    assert await client.upload_model_file("m", str(path), "v") == {"id": "f"}
    assert json.loads(reserve.calls[-1].request.content) == {"filename": name, "size_bytes": 3}
    assert "Authorization" not in put.calls[-1].request.headers
    assert json.loads(finish.calls[-1].request.content) == {"parts": []}
    assert reserve.call_count == put.call_count == finish.call_count == 1


async def test_the_platforms_format_refusal_shows_its_hint(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    path = tmp_path / "x.onnx"
    path.write_bytes(b"x")
    mock.post(ROOT + "/m/files/uploads").mock(
        return_value=httpx.Response(
            422,
            json={
                "code": "model_format_unsupported",
                "detail": "Unsupported",
                "convert_with": "convert locally",
            },
            headers={"Content-Type": "application/problem+json"},
        )
    )
    with pytest.raises(UploadError, match="convert locally"):
        await client.upload_model_file("m", str(path))


async def test_add_file_from_training_posts_and_uploads_nothing(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.post(ROOT + "/m/files/from-training?version_id=v").mock(
        return_value=httpx.Response(201, json={"id": "f"})
    )
    assert await client.add_file_from_training("m", "j", checkpoint_id="c", version_id="v") == {
        "id": "f"
    }
    assert json.loads(route.calls[-1].request.content) == {
        "job_id": "j",
        "artifact": "checkpoint",
        "checkpoint_id": "c",
    }


async def test_download_fetches_each_file_through_its_redirect(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get(ROOT + "/m/files").mock(
        return_value=httpx.Response(
            200, json={"items": [{"id": x, "file_name": x} for x in ["a", "b"]]}
        )
    )
    for x in ["a", "b"]:
        mock.get(ROOT + "/m/files/" + x + "/content").mock(
            return_value=httpx.Response(302, headers={"Location": URL + x})
        )
        mock.get(URL + x).mock(return_value=httpx.Response(200, content=x.encode()))
    paths = await client.download_hub_model_files("m", tmp_path)
    assert [p.read_bytes() for p in paths] == [b"a", b"b"]
    assert "Authorization" not in mock.calls[-1].request.headers


async def test_a_hostile_file_name_cannot_leave_the_destination(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    mock.get(ROOT + "/m/files").mock(
        return_value=httpx.Response(200, json={"items": [{"id": "f", "file_name": "../outside"}]})
    )
    with pytest.raises(ResponseError):
        await client.download_hub_model_files("m", tmp_path / "out")
    assert not (tmp_path / "outside").exists()


async def test_update_sends_only_documented_fields(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.patch(ROOT + "/m").mock(return_value=httpx.Response(200, json={"name": "new"}))
    assert await client.update_hub_model("m", {"name": "new"}) == {"name": "new"}
    assert json.loads(route.calls[-1].request.content) == {"name": "new"}
    with pytest.raises(ValueError):
        await client.update_hub_model("m", {"downloads_count": 1})


@pytest.mark.parametrize("version", ["v1.0.0", "1.2", "1.2.3.4", "\uff11.2.3", "1.2.3\n"])
async def test_a_version_label_must_be_three_ascii_numbers(
    client: AsyncDagnamClient, mock: RespxMockRouter, version: str
) -> None:
    with pytest.raises(ValueError):
        await client.create_hub_model_version("m", {"version": version})


async def test_fork_is_gone_and_use_in_studio_posts(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    assert not hasattr(client, "fork_hub_model")
    route = mock.post(ROOT + "/m/use-in-studio").mock(
        return_value=httpx.Response(201, json={"project_id": "p"})
    )
    assert await client.use_hub_model_in_studio("m", {"version_id": "v"}) == {"project_id": "p"}
    assert json.loads(route.calls[-1].request.content) == {"version_id": "v"}


async def test_drafts_and_report(client: AsyncDagnamClient, mock: RespxMockRouter) -> None:
    mock.get(ROOT + "/drafts?cursor=c").mock(return_value=httpx.Response(200, json={"items": []}))
    assert await client.list_hub_drafts(cursor="c") == {"items": []}
    route = mock.post(ROOT + "/m/report").mock(return_value=httpx.Response(201, json={"id": "r"}))
    sent = await client.report_hub_model("m", "spam", details="d", good_faith=True)
    assert sent == {"id": "r"}
    assert json.loads(route.calls[-1].request.content) == {
        "reason": "spam",
        "details": "d",
        "good_faith": True,
    }


def _one_file(mock: RespxMockRouter, checksum: str | None = None) -> None:
    item = {"id": "f", "file_name": "config.json", "checksum": checksum}
    mock.get(ROOT + "/m/files").mock(return_value=httpx.Response(200, json={"items": [item]}))
    mock.get(ROOT + "/m/files/f/content").mock(
        return_value=httpx.Response(302, headers={"Location": URL})
    )


class _Stream(httpx.AsyncByteStream):
    """A body of ``count`` chunks that then breaks (or ends); counts what was pulled."""

    def __init__(self, count: int, *, breaks: bool) -> None:
        self.count = count
        self.breaks = breaks
        self.served = 0

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(self.count):
            self.served += 8192
            yield b"x" * 8192
        if self.breaks:
            raise httpx.ReadError("dropped")


def _saved(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


async def test_a_download_is_verified_before_it_replaces_a_file(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    _one_file(mock, hashlib.sha256(b"new").hexdigest())
    mock.get(URL).mock(
        side_effect=[httpx.Response(200, content=b"bad"), httpx.Response(200, content=b"new")]
    )
    (tmp_path / "config.json").write_bytes(b"old")
    with pytest.raises(ChecksumError):
        await client.download_hub_model_files("m", tmp_path)
    assert (tmp_path / "config.json").read_bytes() == b"old"
    paths = await client.download_hub_model_files("m", tmp_path)
    assert paths[0].read_bytes() == b"new"
    assert list(_saved(tmp_path)) == ["config.json"]


async def test_an_interrupted_download_keeps_the_existing_file(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    _one_file(mock)
    mock.get(URL).mock(return_value=httpx.Response(200, stream=_Stream(2, breaks=True)))
    (tmp_path / "config.json").write_bytes(b"old")
    with pytest.raises(APIError, match="interrupted"):
        await client.download_hub_model_files("m", tmp_path)
    assert _saved(tmp_path) == {"config.json": b"old"}


async def test_a_refused_contents_error_body_is_read_for_a_bounded_prefix(
    client: AsyncDagnamClient, mock: RespxMockRouter, tmp_path: Path
) -> None:
    body = _Stream(4096, breaks=False)  # 32 MiB
    mock.get(ROOT + "/m/files").mock(
        return_value=httpx.Response(200, json={"items": [{"id": "f", "file_name": "w.onnx"}]})
    )
    mock.get(ROOT + "/m/files/f/content").mock(return_value=httpx.Response(502, stream=body))
    with pytest.raises(APIError):
        await client.download_hub_model_files("m", tmp_path)
    assert body.served <= 80 * 1024


async def test_boolean_filters_are_sent_lower_case(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    route = mock.get(ROOT + "?is_official=true").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    await client.list_hub_models(is_official=True)
    assert route.called


async def test_licenses_are_listed_and_accepted(
    client: AsyncDagnamClient, mock: RespxMockRouter
) -> None:
    mock.get("https://api.test/v2/licences").mock(
        return_value=httpx.Response(200, json={"items": []})
    )
    assert await client.list_hub_licenses() == {"items": []}
    route = mock.post(ROOT + "/m/licence-acceptance").mock(return_value=httpx.Response(204))
    await client.accept_hub_license("m", "custom", "ab")
    body = {"accept": [{"licence": "custom", "terms_sha256": "ab"}]}
    assert json.loads(route.calls[-1].request.content) == body

"""Wire-level coverage for the sync projects client mixin."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest import mock

import pytest
import requests

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError, ProjectNotFoundError, ResponseError
from dagnam._types import JsonObject, ensure_json_array

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.typing_helpers import RequestsMocker

API = "https://api.test"
P = f"{API}/v2/projects"


def test_list_projects_sends_its_filters(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(P, json={"items": [], "next_cursor": None})
    assert client.list_projects(search="x", cursor="c1", limit=5)["items"] == []
    assert rmock.last_request.qs == {"search": ["x"], "cursor": ["c1"], "limit": ["5"]}
    assert rmock.last_request.headers["Authorization"] == "Bearer k"


def test_get_project_and_a_missing_one(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{P}/p1", json={"id": "p1"})
    rmock.get(
        f"{P}/gone",
        status_code=404,
        json={"code": "not_found"},
        headers={"Content-Type": "application/problem+json"},
    )
    assert client.get_project("p1") == {"id": "p1"}
    with pytest.raises(ProjectNotFoundError):
        client.get_project("gone")


def test_create_sends_an_idempotency_key(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(P, status_code=201, json={"id": "p1"})
    assert client.create_project({"title": "t"}) == {"id": "p1"}
    assert rmock.last_request.json() == {"title": "t"}
    assert rmock.last_request.headers["Idempotency-Key"]


def test_update_patches_and_delete_deletes(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.patch(f"{P}/p1", json={"id": "p1"})
    rmock.delete(f"{P}/p1", status_code=204, text="")
    client.update_project("p1", {"description": None})
    assert rmock.last_request.method == "PATCH"
    assert rmock.last_request.json() == {"description": None}
    client.delete_project("p1")
    assert rmock.last_request.method == "DELETE"


def test_a_deleted_project_is_listed_and_restored(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{P}/deleted", json={"items": [], "next_cursor": None})
    rmock.post(f"{P}/p1/restore", json={"id": "p1"})
    client.list_deleted_projects(limit=3, cursor="c")
    assert rmock.last_request.qs == {"limit": ["3"], "cursor": ["c"]}
    client.restore_project("p1")
    assert rmock.last_request.text in (None, "")
    client.restore_project("p1", revoke_share_links=False)
    assert rmock.last_request.json() == {"revoke_share_links": False}


def test_duplicate_project_with_and_without_title(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.post(f"{P}/p1/duplicate", status_code=201, json={"id": "p2"})
    client.duplicate_project("p1", title="copy")
    assert rmock.last_request.json() == {"title": "copy"}
    client.duplicate_project("p1")
    assert rmock.last_request.text in (None, "")


def test_save_and_import_dag(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{P}/p1/versions", status_code=201, json={"id": "v1"})
    rmock.post(f"{P}/import-dag", status_code=201, json={"project": {}})
    rmock.post(f"{P}/p1/import-dag", status_code=201, json={"version": {}})
    assert client.save_architecture("p1", {"diagram_state": {}}) == {"id": "v1"}
    assert rmock.last_request.json() == {"diagram_state": {}}
    assert client.import_dag({"ir": {}}) == {"project": {}}
    assert client.import_dag_existing("p1", {"ir": {}}) == {"version": {}}


def test_save_refused_as_architecture_invalid_raises_with_the_errors(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    from dagnam._core.exceptions import ArchitectureValidationError

    rmock.post(
        f"{P}/p1/versions",
        status_code=422,
        json={"code": "architecture_invalid", "errors": [{"message": "bad", "node_id": "c1"}]},
        headers={"Content-Type": "application/problem+json"},
    )
    with pytest.raises(ArchitectureValidationError) as exc:
        client.save_architecture("p1", {})
    assert [e.node_id for e in exc.value.errors] == ["c1"]


def test_bulk_delete_posts_chunks_of_100_and_merges_refusals(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    refusal: JsonObject = {"id": "p100", "code": "not_found"}
    rmock.post(
        f"{P}/bulk-delete",
        [
            {"json": {"deleted": ["p0"], "refused": []}},
            {"json": {"deleted": [], "refused": [refusal]}},
        ],
    )
    out = client.bulk_delete_projects([f"p{i}" for i in range(101)])
    assert out == {"deleted": ["p0"], "refused": [refusal]}
    sent = [ensure_json_array(r.json()["project_ids"]) for r in rmock.request_history]
    assert [len(ids) for ids in sent] == [100, 1]


def test_linking_datasets(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.post(f"{P}/p1/datasets", status_code=201, json={"role": "training"})
    rmock.get(f"{P}/p1/datasets", json={"training": [], "unavailable": []})
    rmock.delete(f"{P}/p1/datasets/d1", status_code=204, text="")
    client.link_dataset("p1", "d1", "training")
    assert rmock.last_request.json() == {"dataset_id": "d1", "role": "training"}
    assert client.get_project_datasets("p1")["unavailable"] == []
    client.unlink_dataset("p1", "d1")
    assert rmock.last_request.path == "/v2/projects/p1/datasets/d1"


def test_versions_routes(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{P}/p1/versions", json={"items": [], "next_cursor": None})
    rmock.get(f"{P}/p1/versions/v1", json={"id": "v1"})
    rmock.get(f"{P}/p1/versions/latest", json={"id": "v2"})
    rmock.get(f"{P}/p1/versions/compare", json={"version_a": {}, "version_b": {}})
    rmock.post(f"{P}/p1/versions/v1/restore", status_code=201, json={"id": "v3"})
    rmock.delete(f"{P}/p1/versions/v1", status_code=204, text="")
    client.list_project_versions("p1", limit=2)
    assert rmock.last_request.qs == {"limit": ["2"]}
    assert client.get_project_version("p1", "v1")["id"] == "v1"
    assert client.get_latest_project_version("p1")["id"] == "v2"
    client.compare_project_versions("p1", "a", "b")
    assert rmock.last_request.qs == {"version_a": ["a"], "version_b": ["b"]}
    assert client.restore_project_version("p1", "v1")["id"] == "v3"
    client.delete_project_version("p1", "v1")
    assert rmock.last_request.method == "DELETE"


def test_a_non_object_answer_is_a_response_error(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    rmock.get(f"{P}/p1", text="<html>proxy</html>")
    with pytest.raises(ResponseError):
        client.get_project("p1")


def test_a_path_id_is_one_segment(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{P}/a%2Fb", json={"id": "a/b"})
    assert client.get_project("a/b")["id"] == "a/b"
    with pytest.raises(ValueError, match="would change the route"):
        client.get_project("..")


def test_a_connection_failure_is_an_api_error(client: DagnamClient, rmock: RequestsMocker) -> None:
    client._sleep = lambda _s: None
    rmock.get(f"{P}/p1", exc=requests.ConnectionError("down"))
    with pytest.raises(APIError):
        client.get_project("p1")


def test_a_bulk_delete_that_fails_late_names_what_is_gone(client: DagnamClient) -> None:
    answers = [{"deleted": ["p0"], "refused": []}, APIError(500, "boom")]
    with (
        mock.patch.object(client, "_project_request", side_effect=answers),
        pytest.warns(UserWarning, match="p0"),
        pytest.raises(APIError),
    ):
        client.bulk_delete_projects([f"p{i}" for i in range(101)])


@pytest.mark.parametrize(
    ("path", "create"),
    [
        ("/p1/duplicate", lambda c: c.duplicate_project("p1")),
        ("/import-dag", lambda c: c.import_dag({"ir": {}})),
        ("/p1/import-dag", lambda c: c.import_dag_existing("p1", {"ir": {}})),
    ],
    ids=["duplicate", "import new", "import into"],
)
def test_a_retried_copy_or_import_keeps_its_idempotency_key(
    client: DagnamClient,
    rmock: RequestsMocker,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    create: Callable[[DagnamClient], object],
) -> None:
    """The platform deduplicates on the key, so a transient failure cannot make a second one."""
    monkeypatch.setattr(client, "_sleep", lambda _d: None)
    rmock.post(
        f"{P}{path}",
        [{"status_code": 502, "json": {}}, {"status_code": 201, "json": {"id": "p2"}}],
    )
    assert create(client) == {"id": "p2"}
    keys = [r.headers["Idempotency-Key"] for r in rmock.request_history]
    assert len(keys) == 2
    assert keys[0] == keys[1]


def test_share_links_are_listed_and_revoked(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.get(f"{P}/p1/shares", json={"items": [{"id": "s1"}], "next_cursor": None})
    rmock.delete(f"{P}/p1/shares/s%2F1", status_code=204)

    assert client.list_project_shares("p1")["items"] == [{"id": "s1"}]
    client.revoke_project_share("p1", "s/1")
    assert [request.method for request in rmock.request_history] == ["GET", "DELETE"]


def test_share_links_of_an_unknown_project_and_a_dead_link(
    client: DagnamClient, rmock: RequestsMocker
) -> None:
    problem = {"Content-Type": "application/problem+json"}
    body = {"code": "not_found", "status": 404}
    rmock.get(f"{P}/p1/shares", status_code=404, headers=problem, json=body)
    rmock.delete(f"{P}/p1/shares/s1", status_code=404, headers=problem, json=body)

    with pytest.raises(ProjectNotFoundError):
        client.list_project_shares("p1")
    with pytest.raises(APIError) as gone:  # an already revoked link is not a missing project
        client.revoke_project_share("p1", "s1")
    assert gone.value.status_code == 404


def test_a_lost_revoke_is_not_sent_again(client: DagnamClient, rmock: RequestsMocker) -> None:
    rmock.delete(f"{P}/p1/shares/s1", exc=requests.ConnectionError("lost"))
    with pytest.raises(APIError):
        client.revoke_project_share("p1", "s1")
    assert rmock.call_count == 1

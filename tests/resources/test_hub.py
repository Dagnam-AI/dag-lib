"""``dagnam.hub``: each function calls its client method with what it was given."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from dagnam import hub
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import HubModelNotFoundError

_CALLS: list[tuple[str, tuple[Any, ...], dict[str, Any], str, tuple[Any, ...], dict[str, Any]]] = [
    ("categories", (), {}, "list_hub_categories", (), {}),
    ("featured", (), {"cursor": "c"}, "get_hub_featured", (), {"cursor": "c", "limit": None}),
    ("trending", (), {"days": 30}, "get_hub_trending", (), {"days": 30}),
    ("drafts", (), {"limit": 5}, "list_hub_drafts", (), {"cursor": None, "limit": 5}),
    ("get", ("m1",), {}, "get_hub_model", ("m1",), {}),
    (
        "recorded_license_terms",
        (),
        {"version_id": "v1"},
        "recorded_license_terms",
        (),
        {"catalog_entry_id": None, "version_id": "v1"},
    ),
    (
        "accept_recorded_license",
        ("gemma",),
        {"catalog_entry_id": "c1", "terms_sha256": "ab"},
        "accept_recorded_license",
        ("gemma",),
        {"catalog_entry_id": "c1", "version_id": None, "terms_sha256": "ab"},
    ),
    ("delete", ("m1",), {}, "delete_hub_model", ("m1",), {"draft_only": False}),
    ("delete", ("m1",), {"draft_only": True}, "delete_hub_model", ("m1",), {"draft_only": True}),
    ("update", ("m1",), {"description": "d"}, "update_hub_model", ("m1", {"description": "d"}), {}),
    ("list_files", ("m1",), {}, "list_hub_model_files", ("m1",), {}),
    ("upload_file", ("m1", "w.onnx"), {}, "upload_model_file", ("m1", "w.onnx", None), {}),
    ("list_versions", ("m1",), {}, "list_hub_model_versions", ("m1",), {}),
    (
        "create_version",
        ("m1", "1.0.0"),
        {"changelog": "c"},
        "create_hub_model_version",
        ("m1", {"version": "1.0.0", "changelog": "c"}),
        {},
    ),
    ("star", ("m1",), {}, "star_hub_model", ("m1",), {}),
    ("unstar", ("m1",), {}, "unstar_hub_model", ("m1",), {}),
    (
        "starred",
        (),
        {"cursor": "c"},
        "list_hub_starred",
        (),
        {"sort_by": "date_starred", "cursor": "c", "limit": 20},
    ),
    (
        "list_reviews",
        ("m1",),
        {"sort_by": "rating"},
        "list_hub_model_reviews",
        ("m1",),
        {"cursor": None, "limit": 20, "sort_by": "rating"},
    ),
    ("add_review", ("m1", 4), {}, "add_hub_model_review", ("m1", {"rating": 4}), {}),
    (
        "add_review",
        ("m1", 5),
        {"review_text": "t"},
        "add_hub_model_review",
        ("m1", {"rating": 5, "review_text": "t"}),
        {},
    ),
    (
        "report",
        ("m1", "spam"),
        {"details": "d", "good_faith": True},
        "report_hub_model",
        ("m1", "spam"),
        {"details": "d", "good_faith": True},
    ),
    ("use_in_studio", ("m1",), {}, "use_hub_model_in_studio", ("m1", None), {}),
    ("licenses", (), {}, "list_hub_licenses", (), {}),
    ("accept_license", ("m1", "gemma"), {}, "accept_hub_license", ("m1", "gemma", ""), {}),
    (
        "add_file_from_training",
        ("m1", "j1"),
        {"checkpoint_id": "c1"},
        "add_file_from_training",
        ("m1", "j1"),
        {"artifact": None, "checkpoint_id": "c1", "version_id": None},
    ),
]


@pytest.mark.parametrize(
    ("name", "args", "kwargs", "method", "sent_args", "sent_kwargs"),
    _CALLS,
    ids=[f"{index}-{call[0]}" for index, call in enumerate(_CALLS)],
)
def test_a_function_calls_its_client_method(
    name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    method: str,
    sent_args: tuple[Any, ...],
    sent_kwargs: dict[str, Any],
) -> None:
    client = MagicMock(spec=DagnamClient)
    getattr(hub, name)(*args, client=client, **kwargs)
    getattr(client, method).assert_called_once_with(*sent_args, **sent_kwargs)


def test_search_sends_every_filter_with_normalized_stages() -> None:
    client = MagicMock(spec=DagnamClient)
    hub.search(search="q", tags=["nlp"], stage=["fine-tuned"], cursor="c", client=client)
    client.list_hub_models.assert_called_once_with(
        search="q",
        task_type=None,
        framework=None,
        license=None,
        tags=["nlp"],
        is_official=None,
        is_verified=None,
        sort_by="popular",
        cursor="c",
        limit=20,
        stage=["finetuned"],
    )


def test_create_sends_the_payload_without_absent_members() -> None:
    client = MagicMock(spec=DagnamClient)
    hub.create(name="n", description="d", task_type="t", framework="f", client=client)
    client.create_hub_model.assert_called_once_with(
        {
            "name": "n",
            "description": "d",
            "task_type": "t",
            "framework": "f",
            "license": "mit",
            "visibility": "public",
        }
    )


def test_update_refuses_a_value_that_is_not_json() -> None:
    client = MagicMock(spec=DagnamClient)
    with pytest.raises(TypeError, match="JSON-compatible"):
        hub.update("m1", bad=object(), client=client)
    client.update_hub_model.assert_not_called()


def test_a_missing_model_propagates() -> None:
    client = MagicMock(spec=DagnamClient)
    client.get_hub_model.side_effect = HubModelNotFoundError("m1")
    with pytest.raises(HubModelNotFoundError):
        hub.get("m1", client=client)


def test_fork_is_gone() -> None:
    assert not hasattr(hub, "fork")

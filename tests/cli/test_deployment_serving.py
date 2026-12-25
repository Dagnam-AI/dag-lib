"""CLI serving choices: ``--kv-cache``, ``create-revision`` and ``deployments pool``."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, StrCapture


def test_create_revision_sends_what_was_asked(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(create_revision=mock.Mock(return_value={"id": "rev-1"}))
    with mock.patch("dagnam.deployments", fake):
        run_cli(
            [
                "deployments",
                "create-revision",
                "d1",
                "mv",
                "--gpu",
                "gpu-a",
                "--context-window",
                "4096",
                "--kv-cache",
                "fp8",
                "--idle-window-seconds",
                "600",
                "--idempotency-key",
                "k",
            ]
        )
    fake.create_revision.assert_called_once_with(
        "d1",
        model_version_id="mv",
        gpu="gpu-a",
        context_window=4096,
        kv_cache="fp8",
        idle_window_seconds=600,
        idempotency_key="k",
    )
    assert json.loads(capsys.readouterr().out) == {"id": "rev-1"}


def test_pool_commands(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(
        list_pools=mock.Mock(return_value={"items": [], "next_cursor": None}),
        attach_pool=mock.Mock(return_value={"id": "pool-1", "status": "starting"}),
        detach_pool=mock.Mock(return_value=None),
        delete_pool=mock.Mock(return_value=None),
    )
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "pool", "list"])
        assert json.loads(capsys.readouterr().out)["items"] == []
        run_cli(["deployments", "pool", "attach", "d1"])
        assert json.loads(capsys.readouterr().out)["id"] == "pool-1"
        run_cli(["deployments", "pool", "detach", "d1"])
        assert "d1" in capsys.readouterr().out
        run_cli(["deployments", "pool", "delete", "pool-1"])
        assert "pool-1" in capsys.readouterr().out
    fake.attach_pool.assert_called_once_with("d1")
    fake.detach_pool.assert_called_once_with("d1")
    fake.delete_pool.assert_called_once_with("pool-1")


def test_options_and_deploy_version_take_the_kv_cache(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    fake = SimpleNamespace(
        compute_options=mock.Mock(return_value={"options": []}),
        deploy_model_version=mock.Mock(return_value={"id": "dep-1", "api_key": "dk"}),
    )
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "options", "mv", "--kv-cache", "fp8", "--json"])
        run_cli(
            [
                *["deployments", "deploy-version", "mv", "--name", "n", "--project-id", "p"],
                *["--kv-cache", "fp8", "--json"],
            ]
        )
    assert fake.compute_options.call_args.kwargs["kv_cache"] == "fp8"
    assert fake.deploy_model_version.call_args.kwargs["kv_cache"] == "fp8"

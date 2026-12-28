"""CLI serving choices: ``--kv-cache``, ``create-revision`` and ``deployments pool``."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock

import pytest

from dagnam._core.exceptions import APIError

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
        replaces=None,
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
    fake.attach_pool.assert_called_once_with("d1", rate_id=None)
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


_TERMS = ["--accept", "shared-isolation-1", "--offer", "demo-pool"]
_PRICES = ["--tokens-in", "11", "--tokens-out", "22", "--wake-fee-max", "3"]


def test_shared_sends_the_typed_terms_and_off_switches_back(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    fake = SimpleNamespace(share=mock.Mock(), unshare=mock.Mock())
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "shared", "d1", *_TERMS, *_PRICES])
        on = capsys.readouterr().out
        assert "d1" in on
        assert "and is billed, until the pool does" in on
        run_cli(["deployments", "shared", "d1", "--off"])
        off = capsys.readouterr().out
        assert "d1" in off
        assert "billed by GPU time" in off
    fake.share.assert_called_once_with(
        "d1",
        accept="shared-isolation-1",
        offer="demo-pool",
        tokens_in=11,
        tokens_out=22,
        wake_fee_credits_max=3,
    )
    fake.unshare.assert_called_once_with("d1")


@pytest.mark.parametrize(
    "flags",
    [[], _TERMS, _PRICES, ["--off", "--accept", "shared-isolation-1"], ["--off", *_PRICES]],
    ids=["nothing", "no-prices", "no-acceptance", "off-and-accept", "off-and-prices"],
)
def test_shared_needs_every_term_or_only_off(
    run_cli: CliRunner, capsys: StrCapture, flags: list[str]
) -> None:
    fake = SimpleNamespace(share=mock.Mock(), unshare=mock.Mock())
    with mock.patch("dagnam.deployments", fake), pytest.raises(SystemExit) as stopped:
        run_cli(["deployments", "shared", "d1", *flags])
    assert stopped.value.code == 1
    assert "--off" in capsys.readouterr().err
    fake.share.assert_not_called()
    fake.unshare.assert_not_called()


def test_options_print_the_shared_line_under_its_row(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    row = {
        "class": "gpu-a",
        "gpu_count": 1,
        "selectable": True,
        "credits_per_hour": 100,
        "context_window": 4096,
        "shared": {
            "offer": "demo-pool",
            "tokens_in": 11,
            "tokens_out": 22,
            "wake_fee_credits_max": 3,
            "idle_window_seconds": 300,
            "sentence_version": "shared-isolation-1",
        },
    }
    fake = SimpleNamespace(compute_options=mock.Mock(return_value={"options": [row]}))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "options", "mv"])
    first, rest = capsys.readouterr().out.split("\n", 1)
    assert first == "gpu-a:1 100 credits/hour, 4096 token window"
    assert "--offer demo-pool" in rest


def test_a_switch_with_no_answer_tells_the_cli_user_it_may_have_been_made(
    run_cli: CliRunner, capsys: StrCapture
) -> None:
    lost = APIError(0, "Request failed: lost")
    lost.add_note("The switch may have been made.")
    fake = SimpleNamespace(unshare=mock.Mock(side_effect=lost))
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "shared", "d1", "--off"])
    assert "The switch may have been made." in capsys.readouterr().err


def test_rollback_and_the_new_flags(run_cli: CliRunner, capsys: StrCapture) -> None:
    fake = SimpleNamespace(
        rollback=mock.Mock(return_value={"id": "rev-2"}),
        create_revision=mock.Mock(return_value={"id": "rev-3"}),
        attach_pool=mock.Mock(return_value={"id": "pool-1"}),
    )
    with mock.patch("dagnam.deployments", fake):
        run_cli(["deployments", "rollback", "d1", "--idempotency-key", "k"])
        assert json.loads(capsys.readouterr().out) == {"id": "rev-2"}
        run_cli(["deployments", "create-revision", "d1", "mv", "--replaces", "rev-1"])
        run_cli(["deployments", "pool", "attach", "d1", "--rate-id", "r1"])
    fake.rollback.assert_called_once_with("d1", idempotency_key="k")
    assert fake.create_revision.call_args.kwargs["replaces"] == "rev-1"
    fake.attach_pool.assert_called_once_with("d1", rate_id="r1")


def test_a_revision_refusing_its_key_says_it_exists(run_cli: CliRunner, capsys: StrCapture) -> None:
    refused = APIError(409, "Key used with another request.", code="idempotency_mismatch")
    fake = SimpleNamespace(create_revision=mock.Mock(side_effect=refused))
    with mock.patch("dagnam.deployments", fake):
        assert run_cli(["deployments", "create-revision", "d1", "v1", "--gpu", "gpu-a"]) == 1
    assert "deployments revisions d1" in capsys.readouterr().err

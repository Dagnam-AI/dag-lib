"""CLI usage subcommand."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import mock
from unittest.mock import patch

import pytest

from dagnam.cli import account as account_mod
from dagnam.cli.common import format_local

if TYPE_CHECKING:
    from tests.typing_helpers import CliRunner, StrCapture


# ---------------------------------------------------------------- usage


def test_usage_format_helpers_cover_units_and_edge_cases() -> None:
    assert account_mod._format_usage_value("storage.bytes", 1024**2) == "1.0 MB"
    assert account_mod._format_usage_value("storage.bytes", 2 * 1024**4) == "2.0 TB"
    assert account_mod._format_usage_value("jobs", 1_200) == "1.2K"
    assert account_mod._format_usage_value("records", 2_500_000) == "2.5M"
    assert account_mod._format_usage_value(123, 5) == "5"
    assert account_mod._format_usage_value("bad", "unknown") == "-"
    # Known non-byte metrics carry a short unit suffix; unknown keys stay bare.
    assert account_mod._format_usage_value("projects.count", 37) == "37 projects"
    assert account_mod._format_usage_value("training.concurrent_jobs", 3) == "3 jobs"
    assert account_mod._format_usage_value("models.max_parameters", 1_000_000_000) == "1B params"
    assert account_mod._limit_unit("deployments.count") == "deploys"
    assert account_mod._limit_unit("deployments.warm_count") == "warm"
    assert account_mod._format_usage_value("deployments.warm_count", 2) == "2 warm"
    assert account_mod._limit_unit("unknown.key") == ""
    assert account_mod._limit_unit(123) == ""
    assert account_mod._limit_label("training.concurrent_jobs") == "concurrent training jobs"
    assert account_mod._limit_label("deployments.warm_count") == "always-on deployments"
    assert account_mod._limit_label("custom.quota_name") == "custom quota name"
    assert account_mod._limit_label(None) == "-"
    assert account_mod._remaining_bar(5, 0) == "----------"
    assert account_mod._remaining_percent(5, 0) == "0%"
    assert account_mod._remaining_bar("n/a", 10) == "-"
    assert account_mod._remaining_percent("n/a", 10) == "-"


def test_usage_shows_included_purchased_and_held(run_cli: CliRunner, capsys: StrCapture) -> None:
    snapshot = {
        "plan": {"code": "pro", "display_name": "Pro"},
        "read_only_grace": False,
        "limits": [
            {"key": "storage.bytes", "current": 385, "limit": 107374182400},
            {"key": "storage.max_upload_bytes", "current": 0, "limit": 10737418240},
            {"key": "models.max_parameters", "current": 0, "limit": 1_000_000_000},
            {"key": "projects.version_retention", "current": 13, "limit": 50},
            {"key": "training_minutes", "current": 10, "limit": None},
        ],
    }
    fake = SimpleNamespace(
        credits=mock.Mock(return_value={"held": 2, "included": 5, "purchased": 4}),
        entitlements=mock.Mock(return_value=snapshot),
    )
    with mock.patch("dagnam.account", fake):
        run_cli(["usage"])
    out = capsys.readouterr().out
    assert "Included: 5" in out
    assert "Purchased: 4" in out
    assert "Held: 2" in out
    assert "Plan: Pro" in out
    assert "Limit type" in out
    assert "Meter" in out
    assert "Available %" in out
    assert "Available  Available %" not in out
    assert "storage" in out
    assert "385 B" in out
    assert "100.0 GB" in out
    assert "max upload size" in out
    assert "10.0 GB" in out
    assert "max model parameters" in out
    assert "1B" in out
    assert "1B params" in out
    assert "project versions retained" in out
    assert "37" in out
    assert "37 versions" in out
    assert "training minutes" in out
    assert "Remaining" in out
    assert "##########" in out
    assert "#######---" in out
    assert "74%" in out
    assert "storage.bytes" not in out
    assert "storage.max_upload_bytes" not in out
    assert "models.max_parameters" not in out
    assert "projects.version_retention" not in out
    assert "107374182400" not in out
    assert "1000000000" not in out


def test_usage_json(run_cli: CliRunner, capsys: StrCapture) -> None:
    snapshot = {"plan": {"code": "free"}, "limits": []}
    fake = SimpleNamespace(
        credits=mock.Mock(return_value={"held": 2, "included": 5, "purchased": 4}),
        entitlements=mock.Mock(return_value=snapshot),
    )
    with mock.patch("dagnam.account", fake):
        run_cli(["usage", "--json"])
    assert json.loads(capsys.readouterr().out) == {
        **snapshot,
        "credits": {"held": 2, "included": 5, "purchased": 4},
    }


def test_usage_apierror_exits(run_cli: CliRunner, capsys: StrCapture) -> None:
    from dagnam._core.exceptions import APIError

    fake = SimpleNamespace(
        credits=mock.Mock(return_value={"held": 2, "included": 5, "purchased": 4}),
        entitlements=mock.Mock(side_effect=APIError(500, "boom")),
    )
    with mock.patch("dagnam.account", fake):
        assert run_cli(["usage"]) == 1
    err = capsys.readouterr().err
    assert "Error: the Dagnam API had an internal error (HTTP 500)" in err
    assert "boom" in err


def test_usage_read_only_grace_and_pending_plan(run_cli: CliRunner, capsys: StrCapture) -> None:
    snapshot = {
        "plan": {"display_name": "Pro"},
        "read_only_grace": True,
        "pending_plan": "enterprise",
        "limits": [{"key": "jobs", "current": 2, "limit": 5}],
    }
    fake = SimpleNamespace(
        credits=mock.Mock(return_value={"held": 2, "included": 5, "purchased": 4}),
        entitlements=mock.Mock(return_value=snapshot),
    )
    with mock.patch("dagnam.account", fake):
        run_cli(["usage"])
    out = capsys.readouterr().out
    assert "READ-ONLY GRACE" in out
    assert "Pending plan: enterprise" in out
    assert "Remaining" in out


def test_usage_no_limits_returns_message(run_cli: CliRunner, capsys: StrCapture) -> None:
    snapshot = {"plan": {"code": "free"}, "limits": []}
    fake = SimpleNamespace(
        credits=mock.Mock(return_value={"held": 2, "included": 5, "purchased": 4}),
        entitlements=mock.Mock(return_value=snapshot),
    )
    with mock.patch("dagnam.account", fake):
        run_cli(["usage"])
    assert "No limit information returned." in capsys.readouterr().out


def test_history_reads_every_page(run_cli: CliRunner, capsys: StrCapture) -> None:
    pages = [{"items": [{"id": "e1"}], "next_cursor": "n"}, {"items": [{"id": "e2"}]}]
    with patch("dagnam.account.credit_history", side_effect=pages) as history:
        assert run_cli(["usage", "--history", "--all", "--json"]) == 0
    assert [i["id"] for i in json.loads(capsys.readouterr().out)["items"]] == ["e1", "e2"]
    assert history.call_args.kwargs["cursor"] == "n"


def _usage_out(run_cli: CliRunner, capsys: StrCapture, credits: dict[str, object]) -> str:
    fake = SimpleNamespace(
        credits=mock.Mock(return_value=credits),
        entitlements=mock.Mock(return_value={"plan": {"code": "free"}}),
    )
    with mock.patch("dagnam.account", fake):
        run_cli(["usage"])
    return capsys.readouterr().out


@pytest.mark.parametrize(("balance", "noun"), [(12, "credits"), (1, "credit"), (0, "credits")])
def test_usage_shows_promotional_credits_and_when_they_expire(
    run_cli: CliRunner, capsys: StrCapture, balance: int, noun: str
) -> None:
    expires = "2031-03-15T12:00:00Z"
    out = _usage_out(
        run_cli,
        capsys,
        {"promo": {"balance": balance, "expires_at": expires}, "promo_denial": "budget_spent"},
    )
    day = format_local(expires)
    assert (
        f"{balance} promotional {noun}, for training and evaluation runs on a CPU only. Expires {day}."
        in out
    )
    assert "No promotional credits" not in out


@pytest.mark.parametrize(
    ("denial", "sentence"),
    [
        (
            "already_granted",
            "No promotional credits were added: this inbox has already had them.",
        ),
        (
            "budget_spent",
            "No promotional credits were added: all of them have been given out.",
        ),
    ],
)
def test_usage_says_why_no_promotional_credits_were_added(
    run_cli: CliRunner, capsys: StrCapture, denial: str, sentence: str
) -> None:
    out = _usage_out(run_cli, capsys, {"promo": None, "promo_denial": denial})
    assert sentence in out


@pytest.mark.parametrize(
    "credits", [{}, {"promo": None, "promo_denial": None}, {"promo_denial": "another_word"}]
)
def test_usage_says_nothing_about_promotion_otherwise(
    run_cli: CliRunner, capsys: StrCapture, credits: dict[str, object]
) -> None:
    assert "promotional" not in _usage_out(run_cli, capsys, credits)


@pytest.mark.parametrize(
    ("credits", "line"),
    [
        ({"held": 48, "promo": None}, "Held: 48 (including any promotional credits)"),
        ({"held": 0, "promo": None}, "Held: 0"),
        ({"held": 48}, "Held: 48"),
    ],
    ids=["a run holds some", "nothing held", "a platform without promotional credits"],
)
def test_usage_says_the_held_figure_may_hold_promotional_credits(
    run_cli: CliRunner, capsys: StrCapture, credits: dict[str, object], line: str
) -> None:
    assert line in _usage_out(run_cli, capsys, credits).splitlines()

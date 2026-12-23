"""Settings files for a coding tool."""

from __future__ import annotations

import json
import subprocess
import tomllib
from unittest import mock

import pytest

from dagnam._core.exceptions import DeploymentValidationError
from dagnam._types import JsonObject
from dagnam.resources import harness
from dagnam.resources.inference import openai_base_url

CAPS: JsonObject = {"tools": True, "context_window": 32768, "max_output_tokens": 8192}
API = "https://api.test"
TEMPLATE: JsonObject = {"slug": "gpt-5.5", "display_name": "GPT", "context_window": 1}


def test_the_base_url_is_the_api_origin_plus_v1() -> None:
    assert openai_base_url(f"{API}/") == f"{API}/v1"


def test_codex_files_name_the_deployment_and_its_window() -> None:
    files = harness.config("dep-1", "codex", capabilities=CAPS, api_url=API, catalog_entry=TEMPLATE)
    config = tomllib.loads(files["config.toml"])
    assert config["model"] == "dep-1"
    assert config["model_context_window"] == 32768
    provider = config["model_providers"]["dagnam"]
    assert provider["base_url"] == f"{API}/v1"
    assert provider["env_key"] == harness.KEY_VARIABLE
    assert provider["wire_api"] == "responses"
    [entry] = json.loads(files["model_catalog.json"])["models"]
    assert entry == {
        "slug": "dep-1",
        "display_name": "GPT",
        "context_window": 32768,
        "max_context_window": 32768,
    }


def test_claude_code_lines_name_the_key_variable_not_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(harness.KEY_VARIABLE, "dk-planted")
    text = harness.config("dep-1", "claude-code", capabilities=CAPS, api_url=API)["claude-code.env"]
    assert f"export ANTHROPIC_BASE_URL={API}\n" in text
    assert f'"${harness.KEY_VARIABLE}"' in text
    assert "CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192" in text
    assert "dk-planted" not in text


def test_a_model_without_tools_is_refused_with_the_reason() -> None:
    with pytest.raises(DeploymentValidationError, match="tool calling"):
        harness.config("dep-1", "codex", capabilities={"tools": False})


def test_an_unknown_tool_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown tool"):
        harness.config("dep-1", "vim", capabilities=CAPS)


def test_the_template_is_read_from_the_installed_codex() -> None:
    done = subprocess.CompletedProcess([], 0, stdout=json.dumps({"models": [TEMPLATE]}).encode())
    with mock.patch("dagnam.resources.harness.subprocess.run", return_value=done) as run:
        assert harness.bundled_codex_entry() == TEMPLATE
    assert run.call_args.args[0] == ["codex", "debug", "models", "--bundled"]


def test_a_codex_that_cannot_run_is_a_clear_refusal() -> None:
    with (
        mock.patch("dagnam.resources.harness.subprocess.run", side_effect=FileNotFoundError),
        pytest.raises(DeploymentValidationError),
    ):
        harness.bundled_codex_entry()


def test_a_codex_without_the_template_is_a_clear_refusal() -> None:
    done = subprocess.CompletedProcess([], 0, stdout=b'{"models": []}')
    with (
        mock.patch("dagnam.resources.harness.subprocess.run", return_value=done),
        pytest.raises(DeploymentValidationError),
    ):
        harness.bundled_codex_entry()


def test_a_path_outside_the_basic_plane_is_still_toml() -> None:
    path = "/home/\U0001d53b/model_catalog.json"
    files = harness.config(
        "dep-1", "codex", capabilities=CAPS, catalog_path=path, catalog_entry=TEMPLATE, api_url=API
    )
    assert tomllib.loads(files["config.toml"])["model_catalog_json"] == path


def test_no_window_is_written_for_a_deployment_that_names_none() -> None:
    files = harness.config(
        "dep-1", "codex", capabilities={"tools": True}, api_url=API, catalog_entry=TEMPLATE
    )
    assert "model_context_window" not in tomllib.loads(files["config.toml"])
    [entry] = json.loads(files[harness.CATALOG_FILE])["models"]
    assert entry == {**TEMPLATE, "slug": "dep-1"}

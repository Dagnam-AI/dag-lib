"""Settings that point a coding tool at a deployed model.

Nothing here sends a request to the model, and the files name the environment
variable that holds the deployment key; the key itself is never written.

Codex offers its file-editing tool only for a model it knows from a catalog, so
the catalog written for it is one entry copied from the catalog the installed
Codex ships, renamed to the deployment.
"""

from __future__ import annotations

import json
import shlex
import subprocess

from dagnam._core.exceptions import DeploymentValidationError
from dagnam._types import JsonObject, ensure_json_array, ensure_json_object
from dagnam.resources.inference import openai_base_url

KEY_VARIABLE = "DAGNAM_DEPLOYMENT_KEY"
TOOLS = ("claude-code", "codex")
CODEX_TEMPLATE = "gpt-5.5"
"""The bundled Codex entry the catalog copies: it offers the editing tool and no code-only mode."""
CATALOG_FILE = "model_catalog.json"
_CODEX_TIMEOUT = 30
_NO_TOOLS = (
    "This deployment's model has no tool calling (`capabilities.tools` is false). "
    "A coding harness needs a tool-capable model."
)


def bundled_codex_entry() -> JsonObject:
    """The template entry of the catalog the installed Codex ships (a local read)."""
    try:
        done = subprocess.run(
            ["codex", "debug", "models", "--bundled"],  # noqa: S607 - the user's own Codex on PATH
            capture_output=True,
            check=True,
            stdin=subprocess.DEVNULL,
            timeout=_CODEX_TIMEOUT,
        )
        for item in ensure_json_array(ensure_json_object(json.loads(done.stdout))["models"]):
            entry = ensure_json_object(item)
            if entry.get("slug") == CODEX_TEMPLATE:
                return entry
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError) as exc:
        raise DeploymentValidationError(
            "Could not read Codex's model catalog. Install Codex so that "
            "`codex debug models --bundled` runs, then try again."
        ) from exc
    raise DeploymentValidationError(
        f"This Codex's bundled catalog has no {CODEX_TEMPLATE!r} entry to copy."
    )


def _claude_code(deployment_id: str, capabilities: JsonObject, base_url: str) -> dict[str, str]:
    lines = [
        # Claude Code adds /v1/messages itself, so it takes the origin.
        f"export ANTHROPIC_BASE_URL={shlex.quote(base_url.removesuffix('/v1'))}",
        f'export ANTHROPIC_AUTH_TOKEN="${KEY_VARIABLE}"',
        f"export ANTHROPIC_MODEL={shlex.quote(deployment_id)}",
    ]
    ceiling = capabilities.get("max_output_tokens")
    if isinstance(ceiling, int):
        # Its own default asks for more than the platform's ceiling, and is refused.
        lines.append(f"export CLAUDE_CODE_MAX_OUTPUT_TOKENS={ceiling}")
    return {"claude-code.env": "\n".join(lines) + "\n"}


def _codex(
    deployment_id: str,
    capabilities: JsonObject,
    base_url: str,
    template: JsonObject,
    catalog_path: str,
) -> dict[str, str]:
    window = capabilities.get("context_window")
    top = [f"model = {json.dumps(deployment_id, ensure_ascii=False)}", 'model_provider = "dagnam"']
    entry: JsonObject = {**template, "slug": deployment_id}
    if isinstance(window, int):
        top.append(f"model_context_window = {window}")
        entry["context_window"] = entry["max_context_window"] = window
    top.append(f"model_catalog_json = {json.dumps(catalog_path, ensure_ascii=False)}")
    provider = [
        "",
        "[model_providers.dagnam]",
        'name = "Dagnam"',
        f"base_url = {json.dumps(base_url, ensure_ascii=False)}",
        f'env_key = "{KEY_VARIABLE}"',
        'wire_api = "responses"',
    ]
    return {
        "config.toml": "\n".join(top + provider) + "\n",
        CATALOG_FILE: json.dumps({"models": [entry]}, indent=2) + "\n",
    }


def config(
    deployment_id: str,
    tool: str,
    *,
    capabilities: JsonObject,
    api_url: str | None = None,
    catalog_entry: JsonObject | None = None,
    catalog_path: str = CATALOG_FILE,
) -> dict[str, str]:
    """File name to text for ``tool`` (``claude-code`` or ``codex``).

    ``capabilities`` is what the deployment's revision says it serves. For Codex,
    ``catalog_entry`` is the entry to copy (read from the installed Codex when
    left out) and ``catalog_path`` is where ``config.toml`` says the catalog is.

    >>> page = dagnam.deployments.revisions("dep_1", limit=1)
    >>> files = harness.config("dep_1", "codex", capabilities=page["items"][0]["capabilities"])
    """
    if tool not in TOOLS:
        raise ValueError(f"Unknown tool {tool!r}: choose one of {', '.join(TOOLS)}.")
    if capabilities.get("tools") is not True:
        raise DeploymentValidationError(_NO_TOOLS)
    base_url = openai_base_url(api_url)
    if tool == "claude-code":
        return _claude_code(deployment_id, capabilities, base_url)
    template = bundled_codex_entry() if catalog_entry is None else catalog_entry
    return _codex(deployment_id, capabilities, base_url, template, catalog_path)

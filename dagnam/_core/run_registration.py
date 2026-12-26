"""Which run an online training script uploads to.

Stdlib only, and it never imports the client: ``dagnam.training`` passes the
class in, so that module loads no network code until a run actually goes online.
"""

from __future__ import annotations

from collections.abc import Callable
import os
import sys
from typing import Any, NamedTuple


def sdk_version() -> str:
    """The installed SDK's version, for the source a batch of events names."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("dagnam")
        except PackageNotFoundError:
            return "0+unknown"
    except Exception:
        return "0+unknown"


class UploadTarget(NamedTuple):
    """The run, the token its uploader sends, and how to get a fresh one."""

    run_id: str
    token: str
    source_kind: str
    refresh_client: Callable[[], Any] | None


def upload_target(
    client_class: Any,
    api_url: str,
    api_key: str,
    *,
    project_id: str,
    framework: str,
    name: str,
) -> UploadTarget | None:
    """Attach to the platform job, or register a local run; ``None`` when that failed.

    With ``DAGNAM_JOB_ID`` set the script runs inside a platform worker: the
    job already exists and the API key is a short-lived run token scoped to
    it. That token can neither register a run nor mint another token, and its
    holder cannot refresh it, so the uploader attaches with the key as-is and
    an expired token surfaces through the terminal-error path.
    """
    attached_job_id = os.environ.get("DAGNAM_JOB_ID")
    if attached_job_id:
        # "local_attach" is the kind the platform's ingest already accepts for
        # an attached run; an unknown kind is refused with a 422.
        return UploadTarget(attached_job_id, api_key, "local_attach", None)

    machine_client = client_class(api_url, api_key)
    # Only what the script knows: the platform never trains a local run.
    config = {"epochs": int(os.environ.get("DAGNAM_TOTAL_EPOCHS", "1") or 1), "run_name": name}
    try:
        run = machine_client.register_local_run(
            project_id=project_id,
            framework=framework,
            config=config,
        )
        run_id = str(run["id"])
        token = str(machine_client.mint_run_token(run_id)["token"])
    except Exception as exc:
        sys.stderr.write(
            f"Dagnam: could not register local run ({exc}); "
            "streaming disabled, metrics still saved locally.\n"
        )
        return None

    def _refresh_upload_client() -> Any:
        refreshed_token = str(machine_client.mint_run_token(run_id)["token"])
        refreshed = client_class(api_url, refreshed_token)
        refreshed.bind_run_token(run_id, refreshed_token)
        return refreshed

    return UploadTarget(run_id, token, "local_stream", _refresh_upload_client)

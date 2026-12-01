"""Which run an online training script uploads to.

Stdlib only, and it never imports the client: ``dagnam.training`` passes the
class in, so that module loads no network code until a run actually goes online.
"""

from __future__ import annotations

from collections.abc import Callable
import os
import sys
from typing import Any, NamedTuple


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
    # The producer doesn't know the real hyperparameters — generated train.py
    # only emits metrics. These are schema-satisfying placeholders for the
    # backend's TrainingConfig (learning_rate must be >0, batch_size >=1); the
    # platform never trains a local run, so they have no compute effect.
    config = {
        "epochs": int(os.environ.get("DAGNAM_TOTAL_EPOCHS", "1") or 1),
        "batch_size": 1,
        "learning_rate": 0.001,
        "optimizer": "adam",
        "loss_function": "unknown",
        "dataset_config": {
            "training_dataset_id": os.environ.get(
                "DAGNAM_DATASET_ID",
                "00000000-0000-0000-0000-000000000000",
            ),
            "train_split": 0.8,
            "val_split": 0.1,
            "test_split": 0.1,
        },
        "run_name": name,
    }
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
        return client_class(api_url, refreshed_token)

    return UploadTarget(run_id, token, "local_stream", _refresh_upload_client)

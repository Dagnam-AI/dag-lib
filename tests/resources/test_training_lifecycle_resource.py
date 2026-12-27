"""Delegation coverage for the training-lifecycle resource functions.

Covers ``restart``, ``resume``, ``restore_checkpoint``, ``estimate_resources``,
``allowed_strategies``, ``download_code``, and ``download_dag`` - each thin
wrapper's delegation to the resolved client - plus the shared
``build_training_config`` helper that ``create_training_job`` and
``estimate_resources`` both use.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from unittest.mock import MagicMock
import zipfile

import pytest

from dagnam._core.client import DagnamClient
from dagnam.resources.training import (
    allowed_strategies,
    build_training_config,
    compute_options,
    create_training_job,
    download_code,
    download_dag,
    estimate_resources,
    restart,
    restore_checkpoint,
    resume,
    save_model,
)


def test_restart_delegates() -> None:
    c = MagicMock(spec=DagnamClient, restart_training_job=MagicMock(return_value={"id": "j2"}))
    assert restart("j1", client=c) == {"id": "j2"}
    c.restart_training_job.assert_called_once_with("j1", idempotency_key=None)


def test_resume_delegates() -> None:
    c = MagicMock(spec=DagnamClient, resume_training_job=MagicMock(return_value={"id": "j1"}))
    assert resume("j1", client=c) == {"id": "j1"}
    c.resume_training_job.assert_called_once_with("j1", idempotency_key=None)


def test_restore_checkpoint_delegates() -> None:
    c = MagicMock(spec=DagnamClient, restore_from_checkpoint=MagicMock(return_value={"id": "j2"}))
    assert restore_checkpoint("j1", "c1", client=c) == {"id": "j2"}
    c.restore_from_checkpoint.assert_called_once_with("j1", "c1", idempotency_key=None)


def test_resume_and_restore_send_the_optimizer_state() -> None:
    c = MagicMock(spec=DagnamClient)
    resume("j1", optimizer_state="weights_only", client=c)
    c.resume_training_job.assert_called_once_with(
        "j1", idempotency_key=None, optimizer_state="weights_only"
    )
    restore_checkpoint("j1", "c1", optimizer_state="required", client=c)
    c.restore_from_checkpoint.assert_called_once_with(
        "j1", "c1", idempotency_key=None, optimizer_state="required"
    )


def test_allowed_strategies_delegates() -> None:
    c = MagicMock(spec=DagnamClient, get_allowed_strategies=MagicMock(return_value={"cpu": True}))
    assert allowed_strategies(client=c) == {"cpu": True}
    c.get_allowed_strategies.assert_called_once_with()


def test_estimate_resources_builds_config_and_delegates() -> None:
    c = MagicMock(
        spec=DagnamClient,
        estimate_training_resources=MagicMock(return_value={"estimated_memory_mb": 512}),
    )
    out = estimate_resources(
        "proj_1",
        epochs=3,
        batch_size=16,
        learning_rate=0.01,
        optimizer="sgd",
        loss_function="mse",
        training_dataset_id="ds_1",
        validation_dataset_id="ds_val",
        config_overrides={"logging_config": {"log_frequency": 5}},
        client=c,
    )
    assert out == {"estimated_memory_mb": 512}
    config = c.estimate_training_resources.call_args.args[0]["config"]
    assert config["epochs"] == 3
    assert config["optimizer"] == "sgd"
    assert config["logging_config"] == {"log_frequency": 5}
    assert config["data"]["sources"] == [
        {"dataset_id": "ds_1", "roles": ["training"]},
        {"dataset_id": "ds_val", "roles": ["validation"]},
    ]


def test_estimate_shares_build_config_with_create() -> None:
    """estimate_resources and create_training_job must produce the same inner config."""
    est_client = MagicMock(
        spec=DagnamClient, estimate_training_resources=MagicMock(return_value={})
    )
    create_client = MagicMock(
        spec=DagnamClient, create_training_job=MagicMock(return_value={"id": "j1"})
    )
    kwargs = {
        "epochs": 2,
        "batch_size": 32,
        "learning_rate": 1e-3,
        "optimizer": "adam",
        "loss_function": "cross_entropy",
        "training_dataset_id": "ds_1",
    }
    estimate_resources("proj_1", client=est_client, **kwargs)  # type: ignore[arg-type]
    create_training_job("proj_1", client=create_client, **kwargs)  # type: ignore[arg-type]

    est_config = est_client.estimate_training_resources.call_args.args[0]["config"]
    created_config = create_client.create_training_job.call_args.args[0]["config"]
    assert est_config == created_config
    # And both equal a direct call to the shared helper.
    assert est_config == build_training_config(
        epochs=2,
        batch_size=32,
        learning_rate=1e-3,
        optimizer="adam",
        loss_function="cross_entropy",
        training_dataset_id="ds_1",
        validation_dataset_id=None,
        test_dataset_id=None,
        train_split=None,
        val_split=None,
        test_split=None,
        config_overrides=None,
    )


PACKAGE = {"files": [{"name": "train.py", "content": "x = 1\n"}], "ir": {"nodes": []}}


def _code_client() -> MagicMock:
    return MagicMock(spec=DagnamClient, get_training_code=MagicMock(return_value=PACKAGE))


def test_download_code_writes_a_zip_of_the_files_and_the_ir(tmp_path: Path) -> None:
    client = _code_client()
    out = download_code("j1", out=tmp_path, client=client)
    assert out == tmp_path / "j1-code.zip"
    with zipfile.ZipFile(out) as archive:
        assert archive.namelist() == ["train.py", "dag.json"]
    client.get_training_code.assert_called_once_with("j1")


def test_download_dag_writes_the_ir(tmp_path: Path) -> None:
    out = download_dag("j1", out=tmp_path, client=_code_client())
    assert out == tmp_path / "j1-dag.json"
    assert json.loads(out.read_text()) == {"nodes": []}


def test_download_code_defaults_to_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert download_code("j1", client=_code_client()) == Path("j1-code.zip")
    assert download_dag("j1", client=_code_client()) == Path("j1-dag.json")


def test_save_model_delegates_with_the_wait_settings() -> None:
    c = MagicMock(spec=DagnamClient, save_model=MagicMock(return_value={"status": "ready"}))
    assert save_model("j1", wait=False, timeout=5, client=c) == {"status": "ready"}
    c.save_model.assert_called_once_with("j1", wait=False, timeout=5)


def test_create_training_job_sends_the_version_to_start_from() -> None:
    c = MagicMock(spec=DagnamClient, create_training_job=MagicMock(return_value={"id": "j1"}))
    create_training_job("p1", init_from_version_id="v1", client=c)
    assert c.create_training_job.call_args.args[0]["init_from_version_id"] == "v1"
    create_training_job("p1", client=c)
    assert "init_from_version_id" not in c.create_training_job.call_args.args[0]


def test_final_evaluation_off_reaches_the_config_of_create_estimate_and_price() -> None:
    c = MagicMock(
        spec=DagnamClient,
        create_training_job=MagicMock(return_value={}),
        estimate_training_resources=MagicMock(return_value={}),
        training_compute_options=MagicMock(return_value={}),
    )
    create_training_job("p1", final_evaluation=False, client=c)
    estimate_resources("p1", final_evaluation=False, client=c)
    compute_options("p1", final_evaluation=False, client=c)
    for method in (
        c.create_training_job,
        c.estimate_training_resources,
        c.training_compute_options,
    ):
        assert method.call_args.args[0]["config"]["final_evaluation"] is False


@pytest.mark.parametrize("call", [restart, resume])
def test_a_continued_run_sends_a_credit_limit_only_when_told(
    call: Callable[..., object],
) -> None:
    c = MagicMock(spec=DagnamClient)
    method = c.restart_training_job if call is restart else c.resume_training_job
    call("j1", max_credits=9, client=c)
    method.assert_called_with("j1", idempotency_key=None, max_credits=9)
    call("j1", clear_max_credits=True, client=c)
    method.assert_called_with("j1", idempotency_key=None, max_credits=None)
    with pytest.raises(ValueError, match="not both"):
        call("j1", max_credits=9, clear_max_credits=True, client=c)

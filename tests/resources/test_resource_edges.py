"""Optional arguments and rare answers of the resource functions."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from dagnam import deployments
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import APIError, DagnamError, TrainingStateError
from dagnam.resources import harness, hub, hub_publish, model_artifacts, training

ROW = {"class": "gpu-a", "gpu_count": 1, "selectable": True, "rate_id": "r1"}


def _client() -> mock.MagicMock:
    client = mock.MagicMock(spec=DagnamClient)
    client.serving_compute_options.return_value = {"options": [ROW], "default": None}
    return client


def test_compute_options_and_a_revision_send_everything_given() -> None:
    client = _client()
    deployments.compute_options("mv", context_window=8, weight_form="4bit", client=client)
    client.serving_compute_options.assert_called_once_with(
        {"model_version_id": "mv", "context_window": 8, "weight_form": "4bit"}
    )
    deployments.create_revision(
        "d",
        model_version_id="mv",
        capacity_policy={"min": 1},
        region="eu",
        engine_override="vllm",
        context_window=8,
        gpu="gpu-a",
        client=client,
    )
    assert client.create_deployment_revision.call_args.args[1] == {
        "model_version_id": "mv",
        "capacity_mode": "serverless",
        "capacity_policy": {"min": 1},
        "region": "eu",
        "engine_override": "vllm",
        "context_window": 8,
        "compute": {"class": "gpu-a", "gpu_count": 1},
        "rate_id": "r1",
    }


def test_options_asked_without_extras_send_none() -> None:
    client = _client()
    deployments.compute_options("mv", client=client)
    client.serving_compute_options.assert_called_once_with({"model_version_id": "mv"})
    training.compute_options("p", client=client)
    client.training_compute_options.assert_called_once_with(
        {"project_id": "p", "framework": "pytorch"}
    )


def test_a_revision_without_a_choice_or_rate_names_neither() -> None:
    client = _client()
    deployments.create_revision("d", model_version_id="mv", client=client)
    client.serving_compute_options.return_value = {
        "options": [{key: value for key, value in ROW.items() if key != "rate_id"}]
    }
    deployments.create_revision("d", model_version_id="mv", gpu="gpu-a", client=client)
    plain, chosen = (call.args[1] for call in client.create_deployment_revision.call_args_list)
    assert "compute" not in plain
    assert "rate_id" not in chosen


def test_a_deploy_prices_the_choice_at_the_given_window() -> None:
    client = _client()
    deployments.deploy_model_version(
        "mv", name="n", project_id="p", gpu="gpu-a", context_window=8, client=client
    )
    client.serving_compute_options.assert_called_once_with(
        {"model_version_id": "mv", "context_window": 8}
    )


def test_update_and_the_stream_alias_delegate() -> None:
    client = _client()
    deployments.update("d", name="n", client=client)
    client.update_deployment.assert_called_once_with("d", {"name": "n"})
    with mock.patch("dagnam.resources.deployments.inference_stream", return_value=iter(())) as run:
        assert list(deployments.predict_stream("d", {"x": 1}, client=client)) == []
    run.assert_called_once()


def test_the_codex_template_is_found_wherever_it_is_listed() -> None:
    models = [{"slug": "other"}, {"slug": harness.CODEX_TEMPLATE}]
    done = mock.Mock(stdout=json.dumps({"models": models}).encode())
    with mock.patch("subprocess.run", return_value=done):
        assert harness.bundled_codex_entry() == models[1]


def test_a_draft_version_without_a_changelog_sends_none() -> None:
    client = _client()
    hub.create_version("m", "1.0", client=client)
    client.create_hub_model_version.assert_called_once_with("m", {"version": "1.0"})


def test_a_lost_finalize_stays_the_error_when_the_page_cannot_be_read() -> None:
    client = _client()
    client.get_hub_model.side_effect = DagnamError("offline too")
    lost = APIError(0, "Connection failed")
    with (
        mock.patch.object(hub_publish, "finalize", side_effect=lost),
        pytest.raises(APIError) as caught,
    ):
        hub_publish._finalize_or_read(client, "m")
    assert caught.value is lost


def test_an_artifact_refused_for_the_runs_state_stops_the_publication(tmp_path: Path) -> None:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"x")
    client = _client()
    client.api_key = "k"
    client.upload_run_artifact.side_effect = TrainingStateError("ended", reason="job_ended")
    with pytest.raises(TrainingStateError, match="ended"):
        model_artifacts.push_run_artifacts(job_id="j", files=[str(weights)], client=client)
    client.finalize_run_artifacts.assert_not_called()


def test_run_options_estimate_and_pause() -> None:
    client = _client()
    training.compute_options("p", config={"a": 1}, max_duration_seconds=60, client=client)
    client.training_compute_options.assert_called_once_with(
        {"project_id": "p", "framework": "pytorch", "config": {"a": 1}, "max_duration_seconds": 60}
    )
    training.estimate_resources("p", client=client)
    client.estimate_training_resources.assert_called_once_with(
        {"project_id": "p", "framework": "pytorch"}
    )
    training.pause_training_job("j", client=client)
    client.pause_training_job.assert_called_once_with("j")

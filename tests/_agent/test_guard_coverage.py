"""Every CLI command and SDK call is classified for the agent guard.

The lists come from the parser and the modules, so a new command or method fails here
until it is named: guarded (charges credits, starts paid compute, destroys, acts in the
user's name or makes something public) or free.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import pkgutil
from typing import TYPE_CHECKING

import pytest

import dagnam
from dagnam import audit, resources
from dagnam._agent import guardhook
from dagnam.cli.main import build_parser

if TYPE_CHECKING:
    from collections.abc import Iterator

# CLI command -> what it takes to be costly ("" when the bare command already is).
GUARDED_CLI = {
    "agent uninstall": "",
    "audit cancel": "",
    "audit delete": "",
    "audit run": "",
    "checkpoint export": "",
    "dataset cancel-operation": "",
    "dataset delete": "",
    "dataset delete-version": "",
    "deployments create-revision": "",
    "deployments delete": "",
    "deployments deploy-version": "",
    "deployments pool attach": "",
    "deployments pool delete": "",
    "deployments pool detach": "",
    "deployments resume": "",
    "deployments rollback": "",
    "deployments rotate-key": "",
    "deployments shared": "",
    "deployments warm": "--on",
    "evaluate": "--scorer accuracy@1",
    "hub accept-license": "",
    "hub delete": "",
    "hub delete-file": "",
    "hub link-design": "",
    "hub publish": "",
    "hub report": "",
    "hub review": "",
    "hub version create": "",
    "inference batch": "",
    "inference stream": "",
    "playground delete": "",
    "projects bulk-delete": "",
    "projects delete": "",
    "projects shares revoke": "",
    "projects undelete": "--keep-share-links",
    "projects versions delete": "",
    "training cancel": "",
    "training create": "",
    "training delete": "",
    "training restart": "",
    "training restore": "",
    "training resume": "",
}
# Free as written. A guarded command above with a flag is free without it.
FREE_CLI = """
    agent install; audit key; audit scan; audit status; cache clear; cache list;
    checkpoint download; checkpoint list; codegen download; codegen generate; codegen preview;
    codegen validate; config get; config list; config set; config unset; convert-to-safetensors;
    dataset deleted; dataset download; dataset import-url; dataset info; dataset list; dataset preview;
    dataset reports; dataset restore; dataset roles; dataset runs; dataset scan-pii; dataset split-by-ratio;
    dataset split-explicit; dataset update; dataset upload; dataset versions; deployments get;
    deployments harness-config; deployments list; deployments logs; deployments metrics;
    deployments options; deployments pause; deployments pool list; deployments revisions; deployments update;
    evaluations predictions; evaluations show; hub add-from-training; hub derivatives; hub download; hub drafts;
    hub featured; hub files; hub get; hub search; hub star; hub starred; hub trending;
    hub unstar; hub update; hub upload-file; hub use-in-studio; hub versions; inference health;
    inference rates; inference schema; login; logout; models artifacts; models download; models get;
    models lineage; models list; models push; models task-contract; plans; playground get;
    playground list; profile show;
    profile username; projects architecture; projects create; projects deleted;
    projects duplicate; projects get; projects link-dataset; projects list; projects shares list;
    projects thumbnail;
    projects unlink-dataset; projects update; projects versions compare; projects versions get;
    projects versions latest; projects versions list; projects versions restore; register;
    inference run; stream; training allowed-strategies; training archive; training archive-download; training archive-status; training attach; training dag; training download-code;
    training estimate; training get; training list; training logs; training metrics;
    training metrics-summary; training options; training pause; training save-model; usage; version; whoami;
    workspace list
"""

# Reading is free, whatever the surface.
READ_PREFIXES = ("get_", "list_", "download_")
GUARDED_SDK = """
    client.update_deployment deployments.update
    client.accept_hub_license client.accept_recorded_license client.add_hub_model_review
    client.bulk_delete_projects client.bulk_delete_training_jobs client.cancel_audit
    client.cancel_training_job client.create_deployment_revision client.create_evaluation
    client.create_foundation_run client.create_hub_model client.create_training_job
    client.delete_audit client.delete_dataset client.delete_deployment client.delete_hub_model
    client.delete_hub_model_file client.delete_hub_model_version client.delete_model_entry
    client.delete_project client.delete_project_version client.deploy_model_version
    client.revoke_project_share client.delete_playground_session
    client.finalize_hub_model client.finalize_hub_model_version client.halt_audit
    client.link_hub_model_design client.open_inference_stream client.predict_batch
    client.attach_deployment_pool client.delete_serving_pool client.detach_deployment_pool
    client.purge_model_version client.report_hub_model client.restart_training_job
    client.restore_from_checkpoint client.resume_deployment client.resume_training_job
    client.rotate_deployment_key client.set_deployment_warm client.stream_predict
    client.set_deployment_shared client.unset_deployment_shared
    client.cancel_dataset_operation client.delete_dataset_version client.export_checkpoint
    client.rollback_deployment

    dagnam.cancel_training_job dagnam.create_training_job dagnam.delete_dataset
    dagnam.delete_training_jobs dagnam.inference_batch dagnam.inference_stream
    dagnam.restart dagnam.restore_checkpoint dagnam.resume dagnam.set_warm
    dagnam.export_checkpoint

    audit.delete_audit audit.replay_holdout audit.run_audit

    datasets.cancel_operation datasets.delete_dataset datasets.delete_version
    deployments.rollback deployment_revisions.rollback training_exports.export_checkpoint
    deployments.create_revision deployments.delete deployments.deploy_model_version
    deployments.predict_stream deployments.resume deployments.rotate_key deployments.set_warm
    deployments.attach_pool deployments.delete_pool deployments.detach_pool
    deployments.share deployments.unshare
    deployment_pools.attach_pool deployment_pools.delete_pool deployment_pools.detach_pool
    deployment_pools.share deployment_pools.unshare
    foundation.evaluate foundation.submit
    hub.accept_license hub.accept_recorded_license hub.add_review hub.create hub.create_version
    hub.delete hub.delete_file hub.delete_version hub.finalize hub.finalize_version
    hub.link_design hub.publish hub.publish_version hub.report
    inference.inference_batch inference.inference_stream
    projects.bulk_delete projects.delete projects.delete_version projects.revoke_share
    training.cancel_training_job training.create_training_job training.delete_training_jobs
    training.restart training.restore_checkpoint training.resume
    training_continue.restart training_continue.restore_checkpoint training_continue.resume

    evaluations.evaluate
    hub_files.await_clean_files hub_files.delete_file hub_files.link_design
    hub_files.replace_refused_copy
    hub_lineage.delete_version hub_lineage.finalize_version
    hub_publish.finalize hub_publish.publish hub_publish.publish_version
    project_versions.delete_version
    playground.delete_session
"""
FREE_SDK = """
    client.add_file_from_training client.bind_run_token client.claim_audit_resources
    client.compare_project_versions client.complete_audit_scan client.complete_run_artifact
    client.create_playground_session client.update_playground_session
    client.create_audit client.create_audit_candidate client.create_explicit_splits
    client.create_hub_model_version client.create_model_entry client.create_model_version
    client.create_project client.deployment_health client.duplicate_project client.end_run
    client.estimate_training_resources client.finalize_model_version
    client.finalize_run_artifacts client.generate_code client.import_dag
    client.import_dag_existing client.inference_rate client.initiate_run_artifacts
    client.keep_audit_candidate client.link_dataset client.mint_run_token
    client.open_training_stream client.patch_audit_candidate client.pause_deployment
    client.pause_training_job client.post_evaluation_results client.predict client.preview_code
    client.preview_dataset client.push_checkpoint client.recorded_license_terms client.register
    client.register_local_run client.restore_project client.restore_project_version
    client.resume_audit client.run_headers client.save_architecture client.save_model client.scan_pii
    client.request_run_archive client.restore_dataset
    client.schema client.serving_compute_options client.split_by_ratio client.star_hub_model
    client.start_dataset_operation client.stream_training_events client.training_compute_options
    client.unlink_dataset client.unstar_hub_model client.update_dataset
    client.update_dataset_roles client.update_hub_model
    client.update_model_entry client.update_project client.upload_audit_scan
    client.upload_dataset client.upload_dataset_from_url client.upload_model_artifact
    client.upload_model_file client.upload_project_thumbnail client.upload_run_artifact
    client.upload_training_events client.use_hub_model_in_studio client.validate_architecture
    client.validate_code

    dagnam.allowed_strategies dagnam.compute_file_checksum dagnam.configure
    dagnam.continue_quote dagnam.request_run_archive
    dagnam.encode_text dagnam.picture_part
    dagnam.inference dagnam.deployment_health dagnam.enable_debug_logging dagnam.estimate_resources
    dagnam.evict_lru dagnam.inference_schema dagnam.init dagnam.is_cached dagnam.iter_items
    dagnam.load_dataset dagnam.load_metadata dagnam.load_sources dagnam.preview_dataset
    dagnam.report_error dagnam.report_log dagnam.report_metric dagnam.report_progress
    dagnam.report_system dagnam.save_checksum dagnam.save_metadata dagnam.save_model dagnam.stream_training
    dagnam.touch_cache dagnam.training_logs dagnam.training_metrics
    dagnam.training_metrics_summary dagnam.update_dataset dagnam.update_dataset_roles
    dagnam.upload_project_thumbnail dagnam.write_training_state

    audit.build_audit_report audit.build_dataset audit.build_scan_report audit.classify_outputs
    audit.dedup_rows audit.derive_rows audit.discover_workloads audit.frontier audit.load_state
    audit.normalize_label audit.normalize_template audit.read_traces audit.redact_rows
    audit.render_switch_snippet audit.replaceability audit.save_state audit.scan_export
    audit.score_json audit.score_labels audit.split_boundary audit.template_hash
    audit.time_split audit.write_audit_report audit.write_scan_report audit.write_workload

    account.api_key_usage account.credit_history account.credits account.entitlements
    account.identity account.plans account.register account.storage_quota account.usage
    account.workspaces
    chat_parts.picture_part
    checkpoints.pick_best checkpoints.pick_latest
    codegen.download codegen.generate codegen.preview codegen.validate codegen.write_package
    convert.convert_checkpoint convert.convert_to_safetensors
    datasets.create_explicit_splits datasets.get datasets.list datasets.preview_dataset
    datasets.restore deployment_revisions.revisions training_exports.continue_quote training_exports.request_run_archive
    datasets.runs datasets.scan_pii
    datasets.split_by_ratio datasets.update_dataset datasets.update_dataset_roles
    datasets.upload datasets.upload_from_url
    deployments.compute_options deployments.get deployments.health deployments.list deployments.logs
    deployments.metrics
    deployments.pause deployments.platforms deployments.revisions
    foundation.compute_options foundation.evaluation_compute_options
    hub.add_file_from_training hub.categories hub.derivatives hub.download hub.drafts
    hub.featured hub.get hub.licenses hub.search hub.star hub.starred hub.trending hub.unstar
    hub.update hub.upload_file hub.use_in_studio hub.wait_for_inspection
    inference.deployment_health inference.inference_schema inference.openai_base_url
    inference.rate inference.inference inference.token_rates
    models.continue_push models.download models.push models.push_run_artifacts models.resolve
    projects.compare_versions projects.create projects.duplicate projects.get
    projects.import_dag projects.list
    projects.import_dag_existing projects.latest_version projects.link_dataset
    projects.restore projects.restore_version projects.save_architecture
    projects.unlink_dataset projects.update projects.upload_project_thumbnail
    studio.build_diagram_state
    training.allowed_strategies training.estimate_resources training.save_model
    training.stream_training
    training.training_logs training.training_metrics training.training_metrics_summary

    evaluations.evaluation_compute_options
    hub_files.add_file_from_training hub_files.stored_name
    hub_files.wait_for_inspection
    hub_lineage.derivatives hub_lineage.download hub_lineage.use_in_studio
    hub_publish.base_fields hub_publish.create_payload hub_publish.normalize_stage
    hub_publish.split_architecture hub_publish.stored_name
    project_versions.compare_versions project_versions.latest_version
    project_versions.restore_version

    compute.format_option compute.pick
    deployment_operations.accepted
    harness.bundled_codex_entry harness.config
    playground.contract playground.create_session playground.update_session
    model_artifacts.continue_push model_artifacts.push model_artifacts.push_run_artifacts
    training_config.build_training_config
    training_follow.follow_training
"""


def _leaves(
    parser: argparse.ArgumentParser, path: str = ""
) -> Iterator[tuple[str, argparse.ArgumentParser]]:
    groups = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not groups:
        yield path, parser
    for group in groups:
        for name, child in group.choices.items():
            yield from _leaves(child, f"{path} {name}".strip())


def _public_functions(module: object) -> list[str]:
    names = getattr(module, "__all__", None) or [
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and getattr(value, "__module__", None) == getattr(module, "__name__", None)
    ]
    values = {name: getattr(module, name) for name in names}
    return [n for n, v in values.items() if callable(v) and not inspect.isclass(v)]


def _sdk_surface() -> set[str]:
    surfaces: list[tuple[str, list[str]]] = [
        (
            "client",
            [
                name
                for cls in (dagnam.DagnamClient, dagnam.AsyncDagnamClient)
                for name in dir(cls)
                if not name.startswith("_") and callable(getattr(cls, name))
            ],
        ),
        ("dagnam", _public_functions(dagnam)),
        ("audit", _public_functions(audit)),
    ]
    # Every public module on disk, not only ``resources.__all__``: each is importable on its own.
    for info in pkgutil.iter_modules(resources.__path__):
        if not info.name.startswith("_"):
            module = importlib.import_module(f"dagnam.resources.{info.name}")
            surfaces.append((info.name, _public_functions(module)))
    return {
        f"{prefix}.{name}"
        for prefix, names in surfaces
        for name in names
        if not name.startswith(READ_PREFIXES)
    }


def _denied(command: str) -> bool:
    return guardhook._blocked(command)


def _call(qualified: str) -> str:
    prefix, name = qualified.split(".")
    target = {"client": f"client.{name}", "dagnam": f"dagnam.{name}"}.get(
        prefix, f"dagnam.{prefix}.{name}"
    )
    return f'python -c "import dagnam; {target}(x)"'


def test_every_cli_command_is_classified() -> None:
    commands = {path for path, _ in _leaves(build_parser())}
    free = {" ".join(item.split()) for item in FREE_CLI.split(";")}
    assert not free & GUARDED_CLI.keys()
    assert commands == free | GUARDED_CLI.keys()


@pytest.mark.parametrize("path", sorted(GUARDED_CLI))
def test_a_costly_command_is_denied(path: str) -> None:
    flags = GUARDED_CLI[path]
    assert _denied(f"dagnam {path} x {flags}")
    assert not _denied(f"DAGNAM_CONFIRM=1 dagnam {path} x {flags}")  # one action, not two
    assert _denied("dagnam " + " \\\n  ".join(path.split()) + f" x {flags}")
    if flags:
        assert not _denied(f"dagnam {path} x")


@pytest.mark.parametrize("path", sorted(" ".join(item.split()) for item in FREE_CLI.split(";")))
def test_a_free_command_is_allowed(path: str) -> None:
    assert not _denied(f"dagnam {path} x")


def _commands_with_visibility() -> list[str]:
    return sorted(
        path
        for path, parser in _leaves(build_parser())
        if "--visibility" in parser._option_string_actions
    )


@pytest.mark.parametrize("path", _commands_with_visibility())
def test_making_something_public_is_denied_however_it_is_written(path: str) -> None:
    for written in (
        "--visibility public",
        "--visibility=public",
        '--visibility "public"',
        "--visibility \\\n  public",
        "--visibility unlisted",
    ):
        assert _denied(f"dagnam {path} x {written}"), written
    if path not in GUARDED_CLI:
        assert not _denied(f"dagnam {path} x --visibility private")


@pytest.mark.parametrize(
    "command",
    [
        "python -c \"import dagnam; dagnam.hub.update(m, visibility='unlisted')\"",
        'python -c "import dagnam; c.update_project(p, {\\"visibility\\": \\"public\\"})"',
        'python -c "import dagnam; dagnam.projects.restore(p, revoke_share_links=False)"',
        'python -c "import dagnam; c.restore_project(p, False)  # --keep-share-links"',
        "dagnam deployments warm --on d1",
    ],
)
def test_publishing_and_warming_by_argument_are_denied(command: str) -> None:
    assert _denied(command)


@pytest.mark.parametrize(
    "command",
    [
        "dagnam deployments shared d1 --off",  # a container of its own is billed
        "dagnam deployments shared d1 --accept shared-isolation-1 --offer o",
        'python -c "from dagnam.resources.deployment_pools import share as s; s(d)"',
        'python -c "from dagnam.resources.deployments import unshare; unshare(d)"',
        'python -c "from dagnam import deployments as d; d.share(x)"',
        'python -c "from dagnam import deployments as d; d.unshare(x)"',
    ],
)
def test_switching_shared_serving_is_denied(command: str) -> None:
    assert _denied(command)


def test_releasing_a_warm_container_is_free() -> None:
    assert not _denied("dagnam deployments warm d1 --off")


def test_every_sdk_call_is_classified() -> None:
    guarded, free = set(GUARDED_SDK.split()), set(FREE_SDK.split())
    assert not guarded & free
    assert _sdk_surface() == guarded | free


@pytest.mark.parametrize("qualified", GUARDED_SDK.split())
def test_a_costly_call_is_denied(qualified: str) -> None:
    assert _denied(_call(qualified))
    assert not _denied(f"DAGNAM_CONFIRM=1 {_call(qualified)}")  # one action, not two
    passed_on = _call(qualified).replace("(x)", "").replace("dagnam; ", "dagnam; map(") + "  # ids"
    assert _denied(passed_on), passed_on


@pytest.mark.parametrize("qualified", FREE_SDK.split())
def test_a_free_call_is_allowed(qualified: str) -> None:
    assert not _denied(_call(qualified))

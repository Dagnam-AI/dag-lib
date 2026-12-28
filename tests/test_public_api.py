"""Golden guard for the dagnam public API.

This is the contract that every refactor phase must keep green: the set of
exported names, the importability of every documented ``dagnam.*`` path, and the
resolution of the lazy exports. A change that fails this test is a public-API
break and must be a deliberate, CHANGELOG'd decision coordinated with downstream
consumers, not an accident of a hygiene refactor.
"""

from __future__ import annotations

import importlib

import dagnam
from dagnam._core import exceptions as _core_exceptions, exceptions_platform as _platform_exceptions
from dagnam._core.pagination import aiter_items, iter_items

# Every user-catchable exception, re-exported at the top level so callers can
# write ``except dagnam.APIError`` without reaching into the private
# ``dagnam._core.exceptions`` path.
EXCEPTION_EXPORTS = [
    "AccountLockedError",
    "AccountPendingDeletionError",
    "AccountSuspendedError",
    "APIError",
    "ArchitectureValidationError",
    "ArchitectureVersionNotFoundError",
    "AuthError",
    "CheckpointError",
    "CheckpointNotFoundError",
    "ChecksumError",
    "ClientTooOldError",
    "CodegenError",
    "CodegenValidationError",
    "ComputeNotSelectableError",
    "DagnamError",
    "DataPlanError",
    "DatasetNotFoundError",
    "DeploymentNotFoundError",
    "DeploymentStateError",
    "DeploymentValidationError",
    "EmailNotVerifiedError",
    "EndpointsServingError",
    "FoundationRunNotFoundError",
    "HubError",
    "HubModelNotFoundError",
    "HubRuleError",
    "InspectionTimeoutError",
    "InsufficientCreditsError",
    "InvalidURLError",
    "LicenseAcceptanceRequiredError",
    "LROFailedError",
    "LROTimeoutError",
    "ModelError",
    "ModelNotFoundError",
    "PayloadTooLargeError",
    "PermissionDeniedError",
    "PlatformTooOldError",
    "PriceChangedError",
    "ProjectNotFoundError",
    "QuotaExceededError",
    "ResponseError",
    "RolesChangedError",
    "RunFailedError",
    "StreamError",
    "TrainingJobNotFoundError",
    "TrainingStateError",
    "UploadError",
]

# The exported public surface (mirrors ``dagnam.__all__``). Kept sorted so a
# diff to this list is an obvious, reviewable change to the public contract.
EXPECTED_ALL = sorted(
    [
        *EXCEPTION_EXPORTS,
        "AsyncDagnamClient",
        "DagnamClient",
        "DagnamDataset",
        "LongRunningOperation",
        "TrainingEvent",
        "__version__",
        "account",
        "allowed_strategies",
        "cancel_training_job",
        "codegen",
        "compute_file_checksum",
        "configure",
        "continue_quote",
        "create_training_job",
        "datasets",
        "delete_dataset",
        "delete_training_jobs",
        "download_run_archive",
        "deployment_health",
        "deployments",
        "download_checkpoint",
        "download_code",
        "download_dag",
        "download_project_thumbnail",
        "enable_debug_logging",
        "estimate_resources",
        "foundation",
        "evict_lru",
        "export_checkpoint",
        "get_run_archive",
        "get_api_key",
        "get_api_url",
        "get_cache_dir",
        "get_config_value",
        "get_training_job",
        "hub",
        "inference",
        "inference_batch",
        "inference_schema",
        "inference_stream",
        "init",
        "is_cached",
        "iter_items",
        "list_training_jobs",
        "load_dataset",
        "load_metadata",
        "load_sources",
        "encode_text",
        "models",
        "picture_part",
        "playground",
        "preview_dataset",
        "projects",
        "report_error",
        "report_log",
        "report_metric",
        "report_progress",
        "report_system",
        "request_run_archive",
        "restart",
        "restore_checkpoint",
        "resume",
        "save_checksum",
        "save_metadata",
        "save_model",
        "set_warm",
        "stream_training",
        "studio",
        "touch_cache",
        "training_logs",
        "training_metrics",
        "training_metrics_summary",
        "update_dataset",
        "update_dataset_roles",
        "upload_project_thumbnail",
        "write_training_state",
    ]
)

# Documented, importable submodule paths that callers (and generated code) rely
# on. These are part of the contract even though they are not in ``__all__``.
DOCUMENTED_PATHS = [
    "dagnam.resources.datasets",
    "dagnam.resources.training",
    "dagnam.resources.hub",
    "dagnam.resources.models",
    "dagnam.resources.foundation",
    "dagnam.resources.deployments",
    "dagnam.resources.playground",
    "dagnam.resources.projects",
    "dagnam.resources.studio",
    "dagnam.resources.inference",
    "dagnam.resources.codegen",
    "dagnam.resources.checkpoints",
    "dagnam.resources.account",
    "dagnam.training",
    "dagnam.data.cache",
    "dagnam.data.dataset",
    "dagnam._core.auth",
    "dagnam._core.client",
    "dagnam._core.config",
    "dagnam._core.exceptions",
    "dagnam.exceptions",
    "dagnam._core.lro",
    "dagnam.data.load",
]


def test_public_all_is_stable() -> None:
    assert sorted(dagnam.__all__) == EXPECTED_ALL


def test_every_public_name_resolves() -> None:
    for name in dagnam.__all__:
        assert getattr(dagnam, name) is not None


def test_documented_submodule_paths_import() -> None:
    for path in DOCUMENTED_PATHS:
        assert importlib.import_module(path) is not None


def test_lazy_exports_resolve() -> None:
    from dagnam import DagnamDataset, load_dataset

    assert DagnamDataset is not None
    assert load_dataset is not None


def _canonical(name: str) -> object:
    """The class a public exception name is defined as, in whichever private module holds it."""
    return getattr(_platform_exceptions, name, None) or getattr(_core_exceptions, name)


def test_exception_hierarchy_is_exported_at_top_level() -> None:
    # Every catchable exception is reachable as ``dagnam.<Name>`` and is the
    # SAME object as the canonical one in the private module.
    for name in EXCEPTION_EXPORTS:
        exported = getattr(dagnam, name)
        assert exported is _canonical(name)
        assert issubclass(exported, dagnam.DagnamError)


def test_exceptions_submodule_reexports_full_hierarchy() -> None:
    exceptions_module = importlib.import_module("dagnam.exceptions")
    for name in EXCEPTION_EXPORTS:
        assert getattr(exceptions_module, name) is _canonical(name)
    assert sorted(exceptions_module.__all__) == sorted(EXCEPTION_EXPORTS)


def test_the_page_walkers_are_public() -> None:
    assert dagnam.iter_items is iter_items
    assert importlib.import_module("dagnam.aio").aiter_items is aiter_items

"""dagnam - Python client library for Dagnam.AI datasets."""

from __future__ import annotations

import logging as _logging

# Attach a NullHandler before any subpackage import so a DEBUG log emitted while
# dagnam.* wires itself up never falls through to logging.lastResort (the
# idiomatic PyPI-library logging contract — the app configures logging, not us).
# This one non-import statement must precede all imports below, so E402 is
# ignored file-wide in pyproject.toml with a documented reason.
_logging.getLogger("dagnam").addHandler(_logging.NullHandler())

from typing import TYPE_CHECKING, Any

from dagnam._core._logging import enable_debug_logging
from dagnam._core.auth import configure, get_api_key, get_api_url
from dagnam._core.client import DagnamClient
from dagnam._core.config import get_config_value
from dagnam._core.lro import LongRunningOperation
from dagnam._core.pagination import iter_items
from dagnam.data.cache import (
    compute_file_checksum,
    evict_lru,
    get_cache_dir,
    is_cached,
    load_metadata,
    save_checksum,
    save_metadata,
    touch_cache,
)
from dagnam.exceptions import (
    AccountLockedError,
    AccountPendingDeletionError,
    AccountSuspendedError,
    APIError,
    ArchitectureValidationError,
    ArchitectureVersionNotFoundError,
    AuthError,
    CheckpointError,
    CheckpointNotFoundError,
    ChecksumError,
    ClientTooOldError,
    CodegenError,
    CodegenValidationError,
    ComputeNotSelectableError,
    DagnamError,
    DataPlanError,
    DatasetNotFoundError,
    DeploymentNotFoundError,
    DeploymentStateError,
    DeploymentValidationError,
    EmailNotVerifiedError,
    EndpointsServingError,
    FoundationRunNotFoundError,
    HubError,
    HubModelNotFoundError,
    HubRuleError,
    InspectionTimeoutError,
    InsufficientCreditsError,
    InvalidURLError,
    LicenseAcceptanceRequiredError,
    LROFailedError,
    LROTimeoutError,
    ModelError,
    ModelNotFoundError,
    PayloadTooLargeError,
    PermissionDeniedError,
    PlatformTooOldError,
    PriceChangedError,
    ProjectNotFoundError,
    QuotaExceededError,
    ResponseError,
    RolesChangedError,
    RunFailedError,
    StreamError,
    TrainingJobNotFoundError,
    TrainingStateError,
    UploadError,
)
from dagnam.resources import (
    account,
    codegen,
    datasets,
    deployments,
    foundation,
    hub,
    models,
    playground,
    projects,
    studio,
)
from dagnam.resources.chat_parts import picture_part
from dagnam.resources.checkpoints import download_checkpoint
from dagnam.resources.datasets import (
    delete_dataset,
    preview_dataset,
    update_dataset,
    update_dataset_roles,
)
from dagnam.resources.deployments import set_warm
from dagnam.resources.inference import (
    deployment_health,
    inference,
    inference_batch,
    inference_schema,
    inference_stream,
)
from dagnam.resources.projects import (
    download_project_thumbnail,
    upload_project_thumbnail,
)
from dagnam.resources.training import (
    TrainingEvent,
    allowed_strategies,
    cancel_training_job,
    create_training_job,
    delete_training_jobs,
    download_code,
    download_dag,
    estimate_resources,
    get_training_job,
    list_training_jobs,
    restart,
    restore_checkpoint,
    resume,
    save_model,
    stream_training,
    training_logs,
    training_metrics,
    training_metrics_summary,
)
from dagnam.resources.training_exports import (
    continue_quote,
    download_run_archive,
    export_checkpoint,
    get_run_archive,
    request_run_archive,
)
from dagnam.training import (
    init,
    report_error,
    report_log,
    report_metric,
    report_progress,
    report_system,
    write_training_state,
)

__version__ = "0.27.0rc1"

if TYPE_CHECKING:
    # Declared for type checkers and ``__all__``; loaded lazily at runtime via
    # ``__getattr__`` (see ``_LAZY_EXPORTS``) to keep import time low.
    from dagnam._core.aio import AsyncDagnamClient
    from dagnam.data._polars_utils import encode_text
    from dagnam.data.dataset import DagnamDataset
    from dagnam.data.load import load_dataset
    from dagnam.data.sources import load_sources

_LAZY_EXPORTS = {
    "AsyncDagnamClient": ("dagnam._core.aio", "AsyncDagnamClient"),
    "DagnamDataset": ("dagnam.data.dataset", "DagnamDataset"),
    "load_dataset": ("dagnam.data.load", "load_dataset"),
    "load_sources": ("dagnam.data.sources", "load_sources"),
    "encode_text": ("dagnam.data._polars_utils", "encode_text"),
}

__all__ = [
    "APIError",
    "AccountLockedError",
    "AccountPendingDeletionError",
    "AccountSuspendedError",
    "ArchitectureValidationError",
    "ArchitectureVersionNotFoundError",
    "AsyncDagnamClient",
    "AuthError",
    "CheckpointError",
    "CheckpointNotFoundError",
    "ChecksumError",
    "ClientTooOldError",
    "CodegenError",
    "CodegenValidationError",
    "ComputeNotSelectableError",
    "DagnamClient",
    "DagnamDataset",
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
    "LROFailedError",
    "LROTimeoutError",
    "LicenseAcceptanceRequiredError",
    "LongRunningOperation",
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
    "TrainingEvent",
    "TrainingJobNotFoundError",
    "TrainingStateError",
    "UploadError",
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
    "deployment_health",
    "deployments",
    "download_checkpoint",
    "download_code",
    "download_dag",
    "download_project_thumbnail",
    "download_run_archive",
    "enable_debug_logging",
    "encode_text",
    "estimate_resources",
    "evict_lru",
    "export_checkpoint",
    "foundation",
    "get_api_key",
    "get_api_url",
    "get_cache_dir",
    "get_config_value",
    "get_run_archive",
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


def __getattr__(name: str) -> Any:
    """Load optional/heavy public exports only when callers request them."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    module_name, attr_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value

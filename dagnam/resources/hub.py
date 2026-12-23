"""Model Hub — sync SDK surface.

Browsing, publishing and managing models in the Dagnam Model Hub on top of
:class:`dagnam.client.DagnamClient`. A list is one page, ``{items, next_cursor}``:
pass ``next_cursor`` back as ``cursor``, or walk every page with ``dagnam.iter_items``.

The module exposes plain functions (``dagnam.hub.search(...)``) to match
the Phase 3 style (``dagnam.inference``, ``dagnam.deployments``).
"""

from __future__ import annotations

from typing import Optional
from uuid import UUID

from dagnam._core.client import DagnamClient
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject, JsonValue, is_json_value
from dagnam.resources.hub_files import (
    add_file_from_training,
    delete_file,
    link_design,
    wait_for_inspection,
)
from dagnam.resources.hub_lineage import (
    delete_version,
    derivatives,
    download,
    finalize_version,
    get_architecture,
    use_in_studio,
)
from dagnam.resources.hub_publish import (
    create_payload,
    finalize,
    normalize_stage,
    publish,
    publish_version,
)


def _json_payload_value(name: str, value: object) -> JsonValue:
    if is_json_value(value):
        return value
    raise TypeError(f"Hub field {name!r} must be JSON-compatible")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def search(
    *,
    search: Optional[str] = None,
    task_type: Optional[str] = None,
    framework: Optional[str] = None,
    license: Optional[str] = None,
    tags: Optional[list[str]] = None,
    is_official: Optional[bool] = None,
    is_verified: Optional[bool] = None,
    stage: Optional[list[str]] = None,
    sort_by: str = "popular",
    cursor: Optional[str] = None,
    limit: int = 20,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Search the model hub with optional filters (``stage`` keeps only those stages).

    >>> dagnam.hub.search(task_type="generation", sort_by="popular")["items"]
    """
    resolved = resolve_client(client, api_key, api_url)
    stages = {"stage": [normalize_stage(item) for item in stage]} if stage else {}
    return resolved.list_hub_models(
        search=search,
        task_type=task_type,
        framework=framework,
        license=license,
        tags=tags,
        is_official=is_official,
        is_verified=is_verified,
        sort_by=sort_by,
        cursor=cursor,
        limit=limit,
        **stages,
    )


def categories(
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """The task types of the listed models and how many each has."""
    return resolve_client(client, api_key, api_url).list_hub_categories()


def featured(
    *,
    cursor: Optional[str] = None,
    limit: Optional[int] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Return featured models."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_hub_featured(cursor=cursor, limit=limit)


def trending(
    *,
    days: int = 7,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Return trending models over the given number of days."""
    return resolve_client(client, api_key, api_url).get_hub_trending(days=days)


def drafts(
    *,
    cursor: Optional[str] = None,
    limit: Optional[int] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """The draft models you manage."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_hub_drafts(cursor=cursor, limit=limit)


# ---------------------------------------------------------------------------
# Model CRUD
# ---------------------------------------------------------------------------


def get(
    model_id: str | UUID,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Fetch a single model record."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.get_hub_model(str(model_id))


def create(
    *,
    name: str,
    description: str,
    task_type: str,
    framework: str,
    license: str = "mit",
    visibility: str = "public",
    tags: Optional[list[str]] = None,
    metadata: Optional[JsonObject] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Create a new model in the hub.

    A public (the default) or unlisted page: Class names from your data may be downloadable with this model.

    >>> dagnam.hub.create(
    ...     name="my-model", description="...", task_type="classification", framework="pytorch"
    ... )
    """
    resolved = resolve_client(client, api_key, api_url)
    payload = create_payload(
        name=name,
        description=description,
        task_type=task_type,
        framework=framework,
        license=license,
        visibility=visibility,
        tags=tags,
        metadata=metadata,
    )
    return resolved.create_hub_model(payload)


def update(
    model_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
    **kwargs: object,
) -> JsonObject:
    """Update mutable model fields.

    With ``visibility`` public or unlisted: Class names from your data may be downloadable with this model.
    """
    resolved = resolve_client(client, api_key, api_url)
    payload: JsonObject = {key: _json_payload_value(key, value) for key, value in kwargs.items()}
    return resolved.update_hub_model(str(model_id), payload)


def delete(
    model_id: str,
    *,
    draft_only: bool = False,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Delete a model from the hub; with ``draft_only`` only one that was never published."""
    resolved = resolve_client(client, api_key, api_url)
    resolved.delete_hub_model(str(model_id), draft_only=draft_only)


# ---------------------------------------------------------------------------
# Files & versions
# ---------------------------------------------------------------------------


def list_files(
    model_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """List files belonging to a model."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_hub_model_files(str(model_id))


def upload_file(
    model_id: str,
    file_path: str,
    *,
    version_id: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Upload a file to a hub model you own (into the draft ``version_id`` when given).

    Only ``.safetensors``, ``.onnx`` and ``.gguf`` weights and the sidecars (``config.json``,
    ``tokenizer.json``, ...) are taken; anything else raises ``ValueError`` before any request.
    The bytes go straight to storage, in parts when the file is large.

    >>> dagnam.hub.upload_file("model_abc", "./model.safetensors")["scan_status"]
    'pending'
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.upload_model_file(str(model_id), file_path, version_id)


def list_versions(
    model_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """List the versions of a model."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_hub_model_versions(str(model_id))


def create_version(
    model_id: str,
    version: str,
    *,
    changelog: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Start a DRAFT version of a model.

    Add files with ``upload_file(..., version_id=...)`` and publish it with
    ``finalize_version``, or use ``publish_version`` to do all three in one call.
    """
    resolved = resolve_client(client, api_key, api_url)
    payload: JsonObject = {"version": version}
    if changelog is not None:
        payload["changelog"] = changelog
    return resolved.create_hub_model_version(str(model_id), payload)


def licenses(
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """What each license of the catalogue asks, with its ``terms_url``."""
    return resolve_client(client, api_key, api_url).list_hub_licenses()


def accept_license(
    model_id: str,
    license: str,
    *,
    terms_sha256: str = "",
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Record that you accept a model's license, before downloading or using the model.

    Call it only after reading the terms: it is your agreement to them. ``license`` and
    ``terms_sha256`` are what ``LicenseAcceptanceRequiredError`` named.
    """
    resolved = resolve_client(client, api_key, api_url)
    resolved.accept_hub_license(str(model_id), license, terms_sha256)


def recorded_license_terms(
    *,
    catalog_entry_id: str | None = None,
    version_id: str | None = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """The license terms a catalogue base model or a registry version asks you to accept.

    Each item has ``licence``, ``terms_url``, ``terms_text``, ``terms_sha256`` and ``accepted``;
    none are listed when nothing has to be accepted. Pass exactly one of the two ids.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.recorded_license_terms(catalog_entry_id=catalog_entry_id, version_id=version_id)


def accept_recorded_license(
    license: str,
    *,
    catalog_entry_id: str | None = None,
    version_id: str | None = None,
    terms_sha256: str = "",
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Record that you accept the license of a catalogue base model or a registry version.

    For a refusal that names no Hub page. Call it only after reading the terms: it is your
    agreement to them. Pass exactly one of the two ids, with the ``license`` and
    ``terms_sha256`` that ``LicenseAcceptanceRequiredError`` named.
    """
    resolve_client(client, api_key, api_url).accept_recorded_license(
        license,
        catalog_entry_id=catalog_entry_id,
        version_id=version_id,
        terms_sha256=terms_sha256,
    )


# ---------------------------------------------------------------------------
# Social / community
# ---------------------------------------------------------------------------


def star(
    model_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Star a model."""
    resolve_client(client, api_key, api_url).star_hub_model(str(model_id))


def unstar(
    model_id: str,
    *,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> None:
    """Remove a star from a model."""
    resolve_client(client, api_key, api_url).unstar_hub_model(str(model_id))


def starred(
    *,
    sort_by: str = "date_starred",
    cursor: Optional[str] = None,
    limit: int = 20,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """List models starred by the current user."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_hub_starred(sort_by=sort_by, cursor=cursor, limit=limit)


def list_reviews(
    model_id: str,
    *,
    cursor: Optional[str] = None,
    limit: int = 20,
    sort_by: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """List reviews for a model (``sort_by``: ``recent`` or ``rating``)."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.list_hub_model_reviews(
        str(model_id), cursor=cursor, limit=limit, sort_by=sort_by
    )


def report(
    model_id: str,
    reason: str,
    *,
    details: str,
    good_faith: bool,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Report a model to staff.

    ``reason`` is ``malicious``, ``licence``, ``impersonation``, ``illegal``, ``spam``,
    ``intimate_image`` or ``other``; ``details`` says what is wrong (required, at most 2,000
    characters). ``good_faith=True`` is the reporter's own confirmation of a good-faith belief
    that the report is accurate and complete; the platform refuses a report without it. The
    platform takes a report from a signed-in session, not an API key.
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.report_hub_model(str(model_id), reason, details=details, good_faith=good_faith)


def add_review(
    model_id: str,
    rating: int,
    *,
    review_text: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Add a review to a model."""
    resolved = resolve_client(client, api_key, api_url)
    payload: JsonObject = {"rating": rating}
    if review_text is not None:
        payload["review_text"] = review_text
    return resolved.add_hub_model_review(str(model_id), payload)


__all__ = [
    "accept_license",
    "accept_recorded_license",
    "add_file_from_training",
    "add_review",
    "categories",
    "create",
    "create_version",
    "delete",
    "delete_file",
    "delete_version",
    "derivatives",
    "download",
    "drafts",
    "featured",
    "finalize",
    "finalize_version",
    "get",
    "get_architecture",
    "licenses",
    "link_design",
    "list_files",
    "list_reviews",
    "list_versions",
    "publish",
    "publish_version",
    "report",
    "search",
    "star",
    "starred",
    "trending",
    "unstar",
    "update",
    "upload_file",
    "use_in_studio",
    "wait_for_inspection",
]

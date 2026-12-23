"""Hub file command handlers: upload, add from training, list, delete, link a design, download."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import sys
from typing import TYPE_CHECKING

from dagnam._core.client.common_raise import safe_https_url
from dagnam._core.exceptions import HubModelNotFoundError
from dagnam._core.text import sanitize_terminal_text
from dagnam.cli.common import confirm_destructive, error, print_json
from dagnam.cli.hub_publish import (
    FILE_KINDS_HELP,
    add_design_args,
    design_from_args,
    sdk_usage_errors,
)
from dagnam.cli.refusal_reports import license_file_hint

if TYPE_CHECKING:
    from dagnam.cli.common import SubParsersAction


def cmd_hub_upload_file(args: argparse.Namespace) -> None:
    import dagnam

    with sdk_usage_errors():
        result = dagnam.hub.upload_file(args.model_id, args.file_path, version_id=args.version_id)
    print_json(result)


def _file_line(entry: Mapping[str, object]) -> str:
    parts = [
        str(entry.get("id")),
        str(entry.get("file_name")),
        str(entry.get("scan_status") or "clean"),
    ]
    if entry.get("parameter_count") is not None:
        parts.append(f"{entry['parameter_count']} parameters")
    rejection = entry.get("rejection")
    if isinstance(rejection, dict):
        parts.append(f"{rejection.get('code')}: {rejection.get('message')}")
    return "  ".join(parts)


def cmd_hub_files(args: argparse.Namespace) -> None:
    import dagnam

    result = dagnam.hub.list_files(args.model_id)
    if args.json:
        print_json(result)
        return
    entries = result.get("items")
    files = (
        [entry for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []
    )
    print("\n".join(_file_line(entry) for entry in files) if files else "No files.")


def cmd_hub_delete_file(args: argparse.Namespace) -> None:
    import dagnam

    try:
        dagnam.hub.delete_file(args.model_id, args.file_id)
    except HubModelNotFoundError:
        error(
            f"File or model not found: {args.file_id} in {args.model_id}.",
            hint=f"dagnam hub files {args.model_id}",
        )


def cmd_hub_link_design(args: argparse.Namespace) -> None:
    import dagnam

    with sdk_usage_errors():
        result = dagnam.hub.link_design(
            args.model_id,
            args.version_id,
            project_id=args.project_id,
            architecture_version_id=args.architecture_version_id,
            architecture=design_from_args(args),
        )
    print_json(result)


def cmd_hub_download(args: argparse.Namespace) -> None:
    import dagnam

    for path in dagnam.hub.download(args.model_id, args.out, file_id=args.file_id):
        print(path)


def _terms_link(model_id: str, license: str) -> str | None:
    """Where the license's terms are: the catalogue's link, else the one the model's page gives."""
    import dagnam

    items = dagnam.hub.licenses().get("items")
    for item in items if isinstance(items, list) else []:
        if (
            isinstance(item, dict)
            and item.get("licence") == license
            and (url := safe_https_url(item, "terms_url"))
        ):
            return url
    page = dagnam.hub.get(model_id)
    return safe_https_url(page, "license_url") if page.get("license") == license else None


def _confirm_license(args: argparse.Namespace) -> None:
    if not args.yes and not sys.stdin.isatty():
        error("Not accepted: read the terms, then run this in a terminal or add --yes.")
    confirm_destructive(
        args.license,
        yes=args.yes,
        prompt=(f"Accepting is your agreement to these terms.\nType '{args.license}' to accept: "),
    )


def _accept_recorded(args: argparse.Namespace) -> None:
    """A license with no Hub page: show what the platform has recorded, then accept exactly that."""
    import dagnam

    on = {"catalog_entry_id": args.catalog_entry_id, "version_id": args.version_id}
    items = dagnam.hub.recorded_license_terms(**on).get("items")
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("licence") == args.license:
            break
    else:
        error(f"Nothing to accept: this model asks for no '{args.license}' license.")
        return
    recorded = item.get("terms_sha256")
    digest = recorded if isinstance(recorded, str) else ""
    if args.terms_sha256 and args.terms_sha256 != digest:
        error(
            "Not accepted: --terms-sha256 does not name the terms on record. "
            "Run again without it to read them."
        )
    print(f"License: {args.license}")
    print(f"Terms: {safe_https_url(item, 'terms_url') or 'no link'}")
    if text := item.get("terms_text"):
        print(sanitize_terminal_text(text))
    _confirm_license(args)
    dagnam.hub.accept_recorded_license(args.license, terms_sha256=digest, **on)
    print(f"Accepted the {args.license} license.")


def cmd_hub_accept_license(args: argparse.Namespace) -> None:
    import dagnam

    if sum(x is not None for x in (args.model_id, args.catalog_entry_id, args.version_id)) != 1:
        error("Name exactly one of: a model ID, --catalog-entry-id or --version-id.")
    if args.model_id is None:
        _accept_recorded(args)
        return
    terms = _terms_link(args.model_id, args.license)
    print(f"License: {args.license}")
    print(f"Terms: {terms or license_file_hint(args.model_id)}")
    _confirm_license(args)
    dagnam.hub.accept_license(args.model_id, args.license, terms_sha256=args.terms_sha256)
    print(f"Accepted the {args.license} license of {args.model_id}.")


def cmd_hub_from_training(args: argparse.Namespace) -> None:
    import dagnam

    with sdk_usage_errors():
        result = dagnam.hub.add_file_from_training(
            args.model_id,
            args.job_id,
            artifact=args.artifact,
            checkpoint_id=args.checkpoint_id,
            version_id=args.version_id,
        )
    print_json(result)


def register_hub_files(hub_sub: SubParsersAction) -> None:
    """Add the file commands to the hub command group."""
    hub_from_training = hub_sub.add_parser(
        "add-from-training",
        help="Add a training checkpoint to a draft.",
        description="Attach a checkpoint of your own training run to a draft, with no upload.",
    )
    hub_from_training.add_argument("model_id", help="ID of the hub model.")
    hub_from_training.add_argument("job_id", help="ID of the training job.")
    hub_from_training.add_argument(
        "--artifact",
        choices=("final", "best_checkpoint", "checkpoint"),
        help="Which checkpoint (default: final, or checkpoint with --checkpoint-id).",
    )
    hub_from_training.add_argument("--checkpoint-id", dest="checkpoint_id")
    hub_from_training.add_argument(
        "--version-id", dest="version_id", help="The draft version (default: the page's draft)."
    )
    hub_from_training.set_defaults(func=cmd_hub_from_training)
    hub_upload = hub_sub.add_parser(
        "upload-file",
        help="Upload a file to a hub model.",
        description="Upload a file to a hub model you own.",
    )
    hub_upload.add_argument("model_id", help="ID of the hub model.")
    hub_upload.add_argument(
        "file_path",
        help=f"Path to the file to upload: {FILE_KINDS_HELP}",
    )
    hub_upload.add_argument(
        "--version-id",
        dest="version_id",
        help="The draft version to add the file to; a published version refuses new files.",
    )
    hub_upload.set_defaults(func=cmd_hub_upload_file)
    hub_files = hub_sub.add_parser(
        "files",
        help="List a model's files and their inspection state.",
        description=(
            "List the files of a hub model: pending (still being inspected), clean, or rejected "
            "with the reason. The default list is the latest published version, or your draft."
        ),
    )
    hub_files.add_argument("model_id", help="ID of the hub model.")
    hub_files.add_argument("--json", action="store_true", help="Print the full JSON listing.")
    hub_files.set_defaults(func=cmd_hub_files)
    hub_delete_file = hub_sub.add_parser(
        "delete-file",
        help="Remove a file from a hub model.",
        description="Remove a refused file, or any file of a draft version, from a hub model you manage.",
    )
    hub_delete_file.add_argument("model_id", help="ID of the hub model.")
    hub_delete_file.add_argument("file_id", help="ID of the file (see hub files).")
    hub_delete_file.set_defaults(func=cmd_hub_delete_file)
    hub_link = hub_sub.add_parser(
        "link-design",
        help="Give a weights-only version its design.",
        description=(
            "Link a design to a version that has weights and none: from one of your projects "
            "(--project) or a Studio design file (--architecture @file). The design must need "
            "between half of and all the floating point values the weights hold."
        ),
    )
    hub_link.add_argument("model_id", help="ID of the hub model.")
    hub_link.add_argument(
        "--version-id", dest="version_id", required=True, help="The version to link."
    )
    add_design_args(hub_link)
    hub_link.set_defaults(func=cmd_hub_link_design)
    hub_accept = hub_sub.add_parser(
        "accept-license",
        help="Accept a model's license.",
        description=(
            "Record that you accept a model's license terms. It shows where the terms are and "
            "asks you to confirm. A refused download names the license and the command."
        ),
    )
    hub_accept.add_argument("model_id", nargs="?", help="ID of the hub model.")
    hub_accept.add_argument(
        "--catalog-entry-id",
        dest="catalog_entry_id",
        help="A catalogue base model, when the refusal names no hub model.",
    )
    hub_accept.add_argument(
        "--version-id",
        dest="version_id",
        help="A registry model version, when the refusal names no hub model.",
    )
    hub_accept.add_argument("--license", required=True, help="The license you accept.")
    hub_accept.add_argument(
        "--terms-sha256",
        dest="terms_sha256",
        default="",
        help="The digest of the terms you read, when the refusal named one.",
    )
    hub_accept.add_argument(
        "--yes", action="store_true", help="Accept without the typed confirmation."
    )
    hub_accept.set_defaults(func=cmd_hub_accept_license)
    hub_download = hub_sub.add_parser(
        "download",
        help="Download a model's files.",
        description="Save a hub model's files (or one file with --file-id) into a directory.",
    )
    hub_download.add_argument("model_id", help="ID of the hub model.")
    hub_download.add_argument("--file-id", dest="file_id", help="Download only this file.")
    hub_download.add_argument(
        "--out", default=".", help="Directory to save into (default: current directory)."
    )
    hub_download.set_defaults(func=cmd_hub_download)

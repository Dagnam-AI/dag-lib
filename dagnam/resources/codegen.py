"""Code generation — sync SDK surface.

The platform answers one synchronous read, ``GET /v2/projects/{id}/code``, with
``{files, metadata, ir}``. The package directory, the ZIP and ``dag.json`` are
written on this machine, by :func:`write_package`. The names in the answer are
server-supplied, so every one is checked before anything is written.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Optional, Union
import zipfile

from dagnam._core.client import DagnamClient
from dagnam._core.client.base import safe_download_basename
from dagnam._core.client.hub import safe_dest
from dagnam._core.exceptions import ResponseError
from dagnam._core.files import write_bytes
from dagnam._core.resolver import resolve_client
from dagnam._types import JsonObject

IR_FILENAME = "dag.json"


def _plain_name(name: str) -> bool:
    """Whether ``name`` is one file's name on every system.

    No folder, drive, ``..``, NUL or Windows device name, and no trailing dot or space (Windows
    drops it).
    """
    return (
        bool(name)
        and "\x00" not in name
        and name == name.rstrip(" .")
        and safe_download_basename(name, default="") == name
    )


def _members(package: JsonObject) -> list[tuple[str, bytes]]:
    """Every file of ``package`` plus ``dag.json``, checked as a whole before any is written."""
    files, ir = package.get("files"), package.get("ir")
    if not isinstance(files, list) or ir is None:
        raise ResponseError(200, "malformed code package: no files or no ir")
    members: dict[str, bytes] = {}
    entries: list[tuple[object, object]] = [
        (entry.get("name"), entry.get("content")) if isinstance(entry, dict) else (None, None)
        for entry in files
    ]
    entries.append((IR_FILENAME, json.dumps(ir, indent=2) + "\n"))
    for name, content in entries:
        if not isinstance(name, str) or not isinstance(content, str):
            raise ResponseError(200, "malformed code package: a file without a name or content")
        if not _plain_name(name):
            raise ResponseError(200, f"code package refused: {name!r} is not a plain file name")
        if name.casefold() in {taken.casefold() for taken in members}:  # one file on macOS
            raise ResponseError(200, f"code package refused: {name!r} appears twice")
        try:
            members[name] = content.encode("utf-8")
        except UnicodeEncodeError:
            raise ResponseError(200, f"code package refused: {name!r} is not valid text") from None
    return list(members.items())


def _zip_bytes(members: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            archive.writestr(name, data)
    return buffer.getvalue()


def write_package(package: JsonObject, dest: Union[str, Path], *, as_zip: bool) -> Path:
    """Write a generated package to ``dest``: a ZIP file, or a directory of files.

    The members are the package's files and ``dag.json`` (its IR). A name that would
    land outside ``dest`` (a separator, ``..``, or a link already in the directory)
    is a ``ResponseError`` and nothing is written.
    """
    members = _members(package)
    target = Path(dest)
    if as_zip:
        target.parent.mkdir(parents=True, exist_ok=True)
        write_bytes(target, _zip_bytes(members))
        return target
    target.mkdir(parents=True, exist_ok=True)
    paths = [(safe_dest(target, name), data) for name, data in members]
    for path, data in paths:
        write_bytes(path, data)
    return target


def write_job_zip(package: JsonObject, out: Union[str, Path], stem: str) -> Path:
    """Write a training run's ``{files, ir}`` as ``<out>/<stem>-code.zip``."""
    return write_package(package, Path(out) / f"{stem}-code.zip", as_zip=True)


def write_job_dag(package: JsonObject, out: Union[str, Path], stem: str) -> Path:
    """Write the IR of a training run's ``{files, ir}`` as ``<out>/<stem>-dag.json``."""
    data = dict(_members(package))[IR_FILENAME]
    target = Path(out) / f"{stem}-dag.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_bytes(target, data)
    return target


def generate(
    project_id: str,
    *,
    framework: str = "pytorch",
    version_id: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Generate code for a project: ``{files, metadata, ir}``.

    >>> package = dagnam.codegen.generate("proj_abc")
    >>> [f["name"] for f in package["files"]]
    """
    resolved = resolve_client(client, api_key, api_url)
    return resolved.generate_code(project_id, framework=framework, version_id=version_id)


def preview(
    project_id: str,
    *,
    framework: str = "pytorch",
    version_id: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Preview generated code. The same read as :func:`generate`: nothing is stored."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.preview_code(project_id, framework=framework, version_id=version_id)


def validate(
    project_id: str,
    *,
    version_id: Optional[str] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> JsonObject:
    """Validate a project's code generation readiness."""
    resolved = resolve_client(client, api_key, api_url)
    return resolved.validate_code(project_id, version_id=version_id)


def download(
    project_id: str,
    *,
    framework: str = "pytorch",
    version_id: Optional[str] = None,
    dest: Optional[Union[str, Path]] = None,
    client: Optional[DagnamClient] = None,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> Union[Path, bytes]:
    """Generate code and save it.

    An existing directory as *dest* gets the files and ``dag.json`` and is returned.
    Any other *dest* becomes a ZIP of the same members and is returned. Without
    *dest* the ZIP bytes are returned.
    """
    package = generate(
        project_id,
        framework=framework,
        version_id=version_id,
        client=client,
        api_key=api_key,
        api_url=api_url,
    )
    if dest is None:
        return _zip_bytes(_members(package))
    return write_package(package, dest, as_zip=not Path(dest).is_dir())


__all__ = [
    "download",
    "generate",
    "preview",
    "validate",
    "write_package",
]

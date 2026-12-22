"""Unit tests for dagnam.codegen module."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock
import zipfile

import pytest

from dagnam import codegen
from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import CodegenError, CodegenValidationError, ResponseError
from dagnam._types import JsonObject, JsonValue

PACKAGE: JsonObject = {
    "files": [
        {"name": "model.py", "content": "import torch\n", "language": "python"},
        {"name": "launch.sh", "content": "python train.py\n", "language": "bash"},
    ],
    "metadata": {"framework": "pytorch"},
    "ir": {"layers": []},
}
MEMBERS = ["dag.json", "launch.sh", "model.py"]


def _client(**overrides: object) -> MagicMock:
    client = MagicMock(spec=DagnamClient)
    client.configure_mock(**overrides)
    return client


def _with_file(name: JsonValue) -> JsonObject:
    return {"files": [{"name": "ok.py", "content": "x"}, {"name": name, "content": "y"}], "ir": {}}


class TestReads:
    def test_generate_passes_framework_and_version(self) -> None:
        c = _client(generate_code=MagicMock(return_value=PACKAGE))
        assert codegen.generate("p1", framework="flax", version_id="v2", client=c) == PACKAGE
        c.generate_code.assert_called_once_with("p1", framework="flax", version_id="v2")

    def test_preview_delegates(self) -> None:
        c = _client(preview_code=MagicMock(return_value=PACKAGE))
        assert codegen.preview("p1", client=c) == PACKAGE
        c.preview_code.assert_called_once_with("p1", framework="pytorch", version_id=None)

    def test_validate_delegates(self) -> None:
        c = _client(validate_code=MagicMock(return_value={"is_valid": True}))
        assert codegen.validate("p1", version_id="v1", client=c) == {"is_valid": True}
        c.validate_code.assert_called_once_with("p1", version_id="v1")

    def test_errors_propagate(self) -> None:
        c = _client(generate_code=MagicMock(side_effect=CodegenError("boom")))
        c.validate_code.side_effect = CodegenValidationError("invalid arch")
        with pytest.raises(CodegenError):
            codegen.generate("p1", client=c)
        with pytest.raises(CodegenValidationError):
            codegen.validate("p1", client=c)


class TestDownload:
    def test_download_writes_the_files_and_dag_json(self, tmp_path: Path) -> None:
        c = _client(generate_code=MagicMock(return_value=PACKAGE))
        assert codegen.download("p1", dest=tmp_path, client=c) == tmp_path
        assert sorted(p.name for p in tmp_path.iterdir()) == MEMBERS
        assert (tmp_path / "model.py").read_text(encoding="utf-8") == "import torch\n"
        assert json.loads((tmp_path / "dag.json").read_text(encoding="utf-8")) == {"layers": []}

    def test_download_zip_has_the_same_members(self, tmp_path: Path) -> None:
        c = _client(generate_code=MagicMock(return_value=PACKAGE))
        dest = tmp_path / "sub" / "code.zip"
        assert codegen.download("p1", dest=dest, client=c) == dest
        with zipfile.ZipFile(dest) as archive:
            assert sorted(archive.namelist()) == MEMBERS
        data = codegen.download("p1", client=c)
        assert isinstance(data, bytes)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            assert sorted(archive.namelist()) == MEMBERS


class TestWritePackage:
    @pytest.mark.parametrize(
        "name",
        ["../evil.py", "/etc/passwd", "a/b.py", "a\\b.py", "C:evil", "..", ".", "", "x\x00y", 7],
        ids=[
            "parent",
            "absolute",
            "nested",
            "backslash",
            "drive",
            "dotdot",
            "dot",
            "empty",
            "nul",
            "not text",
        ],
    )
    @pytest.mark.parametrize("as_zip", [False, True], ids=["directory", "zip"])
    def test_a_file_path_that_escapes_the_destination_is_refused(
        self, tmp_path: Path, name: JsonValue, as_zip: bool
    ) -> None:
        dest = tmp_path / "out"
        with pytest.raises(ResponseError):
            codegen.write_package(_with_file(name), dest, as_zip=as_zip)
        assert list(tmp_path.iterdir()) == []  # nothing written, not even the good file

    def test_a_link_already_in_the_directory_is_not_written_through(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside.py"
        outside.write_text("mine", encoding="utf-8")
        dest = tmp_path / "out"
        dest.mkdir()
        (dest / "model.py").symlink_to(outside)
        with pytest.raises(ResponseError):
            codegen.write_package(PACKAGE, dest, as_zip=False)
        assert outside.read_text(encoding="utf-8") == "mine"
        assert [p.name for p in dest.iterdir()] == ["model.py"]

    @pytest.mark.parametrize(
        "package",
        [
            {"ir": {}},
            {"files": []},
            {"files": ["x"], "ir": {}},
            {"files": [{"name": "a", "content": 1}], "ir": {}},
            {"files": [{"name": "dag.json", "content": ""}], "ir": {}},
            {"files": [{"name": "a", "content": "\ud800"}], "ir": {}},
        ],
        ids=["no files", "no ir", "not an object", "content not text", "twice", "bad text"],
    )
    def test_a_malformed_package_is_refused(self, tmp_path: Path, package: JsonObject) -> None:
        with pytest.raises(ResponseError):
            codegen.write_package(package, tmp_path / "out", as_zip=False)
        assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("name", ["NUL", "con.py", "a.py.", "a.py "])
def test_a_name_windows_would_change_is_refused(tmp_path: Path, name: str) -> None:
    package: JsonObject = {"files": [{"name": name, "content": "x"}], "ir": {}}
    with pytest.raises(ResponseError):
        codegen.write_package(package, tmp_path, as_zip=False)


def test_two_names_that_differ_in_case_are_refused(tmp_path: Path) -> None:
    files: list[JsonValue] = [{"name": "A.py", "content": "x"}, {"name": "a.py", "content": "y"}]
    with pytest.raises(ResponseError):
        codegen.write_package({"files": files, "ir": {}}, tmp_path, as_zip=False)

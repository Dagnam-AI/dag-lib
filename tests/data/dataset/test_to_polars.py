"""A blank line of a CSV or TSV file is not a row; a line that holds a separator or a space is."""

from pathlib import Path
import zipfile

import polars as pl
import pytest
from tests.typing_helpers import JsonObject

from dagnam.data.dataset import DagnamDataset


def _meta(fmt: str) -> JsonObject:
    return {
        "id": "ds-001",
        "name": "t",
        "format": fmt,
        "dataset_type": "tabular",
        "num_samples": 2,
        "num_classes": 0,
    }


def _read(folder: Path, content: bytes, suffix: str = "csv") -> pl.DataFrame:
    (folder / f"data.{suffix}").write_bytes(content)
    return DagnamDataset(_meta(suffix), folder).to_polars()


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"a,b\n1,x\n\n2,y\n", id="between-rows"),
        pytest.param(b"a,b\n\n1,x\n2,y\n", id="after-the-header"),
        pytest.param(b"a,b\n1,x\n2,y\n\n", id="one-at-the-end"),
        pytest.param(b"a,b\n1,x\n2,y\n\n\n\n", id="several-at-the-end"),
        pytest.param(b"a,b\r\n1,x\r\n\r\n2,y\r\n\r\n", id="crlf"),
        pytest.param(b"a,b\n1,x\n\r\r\n2,y\n\r", id="carriage-returns-only"),
        pytest.param(b"\n\na,b\n1,x\n\n2,y\n", id="before-the-header-too"),
        pytest.param(b'\xef\xbb\xbf"a",b\n1,x\n\n2,y\n', id="byte-order-mark"),
        pytest.param(b'a,b\r\n1,"x"\r\n\r\n2,"y"', id="quoted-cells-crlf-ends-on-a-quote"),
    ],
)
def test_a_blank_line_is_not_a_row(tmp_path: Path, content: bytes) -> None:
    assert _read(tmp_path, content).rows() == [(1, "x"), (2, "y")]


@pytest.mark.parametrize(
    ("content", "rows"),
    [
        pytest.param(b"a,b\n1,x\n,\n2,y\n", [(1, "x"), (None, None), (2, "y")], id="separators"),
        pytest.param(b"a,b\n1,x\n  \n2,y\n", [("1", "x"), ("  ", None), ("2", "y")], id="spaces"),
    ],
)
def test_a_line_of_separators_or_of_spaces_is_a_row(
    tmp_path: Path, content: bytes, rows: list[tuple[object, ...]]
) -> None:
    assert _read(tmp_path, content).rows() == rows


def test_in_a_one_column_table_only_a_quoted_field_is_an_empty_value(tmp_path: Path) -> None:
    assert _read(tmp_path, b'a\nx\n\n""\n\ny\n')["a"].to_list() == ["x", "", "y"]


def test_a_blank_line_inside_quotes_is_part_of_the_value(tmp_path: Path) -> None:
    content = b'a,b\n1,"say ""hi""\n\nbye"\n\n2,"p\r\n\r\nq"\n'
    assert _read(tmp_path, content).rows() == [(1, 'say "hi"\n\nbye'), (2, "p\r\n\r\nq")]


def test_blank_lines_only_inside_quotes_change_nothing(tmp_path: Path) -> None:
    assert _read(tmp_path, b'a,b\n1,"p\n\nq"\n').rows() == [(1, "p\n\nq")]


def test_a_tsv_skips_blank_lines_and_keeps_a_line_of_tabs(tmp_path: Path) -> None:
    frame = _read(tmp_path, b"a\tb\n1\tx\n\n\t\n2\ty\n\n", "tsv")
    assert frame.rows() == [(1, "x"), (None, None), (2, "y")]


def test_the_table_of_a_zip_skips_blank_lines(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "pets.zip", "w") as archive:
        archive.writestr("table.tsv", "a\tb\n1\tx\n\n2\ty\n\n")
    assert DagnamDataset(_meta("tsv"), tmp_path).to_polars().height == 2


def test_blank_lines_and_a_column_that_changes_kind_late(tmp_path: Path) -> None:
    content = "code,price\n" + "1,2\n\n" * 100 + "FR,2.5\n\n"
    frame = _read(tmp_path, content.encode())
    assert frame.height == 101
    assert frame.rows()[-2:] == [("1", 2.0), ("FR", 2.5)]


def test_a_file_with_a_quote_out_of_place_is_read_as_it_is(tmp_path: Path) -> None:
    # The platform refuses such a file, so there is no count of its rows to agree with.
    assert _read(tmp_path, b'a,b\n5" x",1\n\n3,y\n').height == 3


def test_a_file_that_is_not_utf_8_is_refused(tmp_path: Path) -> None:
    with pytest.raises(pl.exceptions.ComputeError):
        _read(tmp_path, b"a\tb\n1\t\xff\n\n2\ty\n", "tsv")
